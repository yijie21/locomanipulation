"""Policies: FakePolicy, the wire format, endpoint rules, server/client batching, deterministic noise."""

import threading

import numpy as np
import pytest

from locomani.locoman import policy as pol

pytest.importorskip("zmq")
pytest.importorskip("msgpack")
TOKEN = np.linspace(-1, 1, 64, dtype=np.float32)


def obs(k=0):
    return {
        "video": {},
        "state": {"left_leg": np.full((1, 1, 6), k, np.float32)},
        "language": {"annotation.human.task_description": [["stand"]]},
        "_raw_ego_rgb": None,
    }


def test_fake_policy_is_deterministic():
    p = pol.FakePolicy(TOKEN, hands=(0.2, 0.9))
    a = p.chunk(obs())
    assert a.shape == (40, 66) and a.dtype == np.float32
    assert np.array_equal(a[:, :64], np.tile(TOKEN, (40, 1)))
    assert np.allclose(a[:, 64:], [0.2, 0.9])
    assert np.array_equal(p.chunk(obs(), np.ones(p.noise_shape)), a)  # noise_scale 0 ignores noise
    assert p.features(obs(), a) is None
    assert isinstance(p, pol.Policy)


def test_fake_policy_noise_and_features():
    p = pol.FakePolicy(TOKEN, noise_scale=0.5, with_features=True)
    rng = np.random.default_rng(0)
    n1, n2 = rng.standard_normal(p.noise_shape), rng.standard_normal(p.noise_shape)
    a1, a2 = p.chunk(obs(), n1), p.chunk(obs(), n2)
    assert not np.array_equal(a1, a2)
    assert np.array_equal(a1, p.chunk(obs(), n1))
    assert ((a1[:, 64:] >= 0) & (a1[:, 64:] <= 1)).all()
    batch = p.chunk_batch([obs(), obs()], [n1, n2])
    assert batch.shape == (2, 40, 66) and np.array_equal(batch[1], a2)
    assert p.features(obs(), a1)["vis_tokens"].shape == pol.VIS_TOKENS_SHAPE


def test_vis_token_shape_matches_the_risk_predictor():
    risk = pytest.importorskip("locomani.locoman.risk")
    assert pol.VIS_TOKENS_SHAPE == (risk.NUM_VIS_TOKENS, risk.VIS_DIM)


def test_wire_round_trip():
    msg = {
        "obs": obs(3),
        "noise": np.arange(6, dtype=np.float64).reshape(1, 2, 3),
        "half": np.ones((2, 2), np.float16),
        "n": np.int64(4),
        "none": None,
    }
    back = pol.unpack(pol.pack(msg))
    assert back["obs"]["state"]["left_leg"].dtype == np.float32
    assert np.array_equal(back["noise"], msg["noise"]) and back["half"].dtype == np.float16
    assert back["n"] == 4 and back["none"] is None
    with pytest.raises(TypeError):
        pol.pack({"bad": np.array([object()])})


@pytest.mark.parametrize("ok", ["ipc:///tmp/x.ipc", "tcp://127.0.0.1:5555", "tcp://localhost:1", "tcp://127.0.0.1:*"])
def test_loopback_endpoints_allowed(ok):
    assert pol.check_endpoint(ok) == ok


@pytest.mark.parametrize("bad", ["tcp://0.0.0.0:5555", "tcp://10.0.0.2:5555", "tcp://*:5555", "inproc://x"])
def test_other_endpoints_refused(bad):
    with pytest.raises(ValueError):
        pol.check_endpoint(bad)


def test_server_batches_two_clients():
    p = pol.FakePolicy(TOKEN, noise_scale=0.1, with_features=True)
    results, errors = {}, []
    with pol.PolicyServer(p, "tcp://127.0.0.1:*", max_batch=4, max_wait_ms=50) as server:
        assert not server.endpoint.endswith("*")
        barrier = threading.Barrier(2)

        def client(k):
            try:
                with pol.PolicyClient(server.endpoint, timeout_s=30) as cl:
                    assert cl.noise_shape == p.noise_shape
                    barrier.wait()
                    out = []
                    for q in range(4):
                        o, n = obs(k), np.random.default_rng([k, q]).standard_normal(cl.noise_shape)
                        c = cl.chunk(o, n)
                        out.append((o, n, c, cl.features(o, c)))
                    results[k] = out
            except Exception as exc:
                errors.append(repr(exc))

        threads = [threading.Thread(target=client, args=(k,)) for k in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
        stats = dict(server.stats)
    assert not errors
    for out in results.values():
        for o, n, c, f in out:
            assert np.array_equal(c, p.chunk(o, n))
            assert f["vis_tokens"].shape == pol.VIS_TOKENS_SHAPE
    assert stats["items"] == 8 and stats["batches"] <= 8
    assert stats["max_batch_seen"] >= 1


def test_server_reports_policy_errors():
    class Broken(pol.FakePolicy):
        def chunk_batch(self, obs_list, noise_list):
            raise RuntimeError("boom")

    with pol.PolicyServer(Broken(TOKEN), "tcp://127.0.0.1:*") as server, pol.PolicyClient(server.endpoint) as cl:
        with pytest.raises(RuntimeError, match="boom"):
            cl.chunk(obs())


def test_det_diffusion_noise_is_a_pure_function():
    pytest.importorskip("torch")
    from locomani.locoman.snapshot import det_diffusion_noise

    a = det_diffusion_noise(11, 3, (1, 40, 132))
    assert a.shape == (1, 40, 132)
    assert (a == det_diffusion_noise(11, 3, (1, 40, 132))).all()
    assert not (a == det_diffusion_noise(11, 4, (1, 40, 132))).all()
    assert not (a == det_diffusion_noise(11, 3, (1, 40, 132), stream="mc_0")).all()


def test_gr00t_policy_refuses_without_a_checkpoint():
    from locomani.locoman.config import LocomanConfig

    with pytest.raises(ValueError, match="checkpoint"):
        pol.Gr00tPolicy(LocomanConfig())


def test_client_reports_the_server_identity():
    p = pol.FakePolicy(TOKEN)
    with pol.PolicyServer(p, "tcp://127.0.0.1:*", identity="gr00t:ckpt-70k") as server:
        with pol.PolicyClient(server.endpoint) as cl:
            assert cl.identity == "gr00t:ckpt-70k"
    with pol.PolicyServer(p, "tcp://127.0.0.1:*") as server, pol.PolicyClient(server.endpoint) as cl:
        assert cl.identity == server.endpoint


class _Seen(pol.FakePolicy):
    """Records, per `chunk_batch` call, which place of the batch holds which observation object."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.batches = []

    def chunk_batch(self, obs_list, noise_list):
        first = {}
        self.batches.append([first.setdefault(id(o), len(first)) for o in obs_list])
        return super().chunk_batch(obs_list, noise_list)


def test_one_observation_asked_several_times_is_sent_once_and_served_as_one_object():
    p = _Seen(TOKEN, noise_scale=0.1, with_features=True)
    a, b = obs(1), obs(2)
    with pol.PolicyServer(p, "tcp://127.0.0.1:*") as server, pol.PolicyClient(server.endpoint) as cl:
        assert cl.shared_obs
        sent = []
        call = cl._call
        cl._call = lambda msg: sent.append(msg) or call(msg)
        noises = [np.random.default_rng(i).standard_normal(cl.noise_shape) for i in range(8)]
        got = cl.chunk_batch([a] * 5 + [b] * 3, noises)
        assert cl.features(b, got[-1])["vis_tokens"].shape == pol.VIS_TOKENS_SHAPE
    assert len(sent[0]["obs"]) == 2 and [item["ref"] for item in sent[0]["items"]] == [0] * 5 + [1] * 3
    assert all("obs" not in item for item in sent[0]["items"])
    assert p.batches == [[0] * 5 + [1] * 3]
    for chunk, noise in zip(got, noises, strict=True):
        assert np.array_equal(chunk, p.chunk(a, noise))


def test_a_client_of_an_older_server_sends_every_item_its_observation():
    p = _Seen(TOKEN, noise_scale=0.1)
    a = obs(1)
    with pol.PolicyServer(p, "tcp://127.0.0.1:*") as server, pol.PolicyClient(server.endpoint) as cl:
        cl.shared_obs = False  # what a server without `shared_obs` in its info reply leaves
        noises = [np.random.default_rng(i).standard_normal(cl.noise_shape) for i in range(3)]
        got = cl.chunk_batch([a] * 3, noises)
    assert p.batches == [[0, 1, 2]]  # three copies: the older form still works, without the saving
    for chunk, noise in zip(got, noises, strict=True):
        assert np.array_equal(chunk, p.chunk(a, noise))


def test_a_request_with_a_bad_ref_gets_an_error_and_the_server_goes_on():
    p = pol.FakePolicy(TOKEN)
    with pol.PolicyServer(p, "tcp://127.0.0.1:*") as server, pol.PolicyClient(server.endpoint) as cl:
        with pytest.raises(RuntimeError, match="bad chunk request"):
            cl._call({"op": "chunk", "obs": [], "items": [{"ref": 3, "noise": None}]})
        assert np.array_equal(cl.chunk(obs()), p.chunk(obs()))


def test_gr00t_policy_runs_the_backbone_once_per_observation_of_a_batch():
    torch = pytest.importorskip("torch")
    g = pol.Gr00tPolicy.__new__(pol.Gr00tPolicy)  # no checkpoint: the two model calls are replaced
    g._torch, g._tokens, encoded = torch, {}, []

    def encode(o):
        encoded.append(o["k"])
        return {"k": o["k"], "vis_tokens": torch.full(pol.VIS_TOKENS_SHAPE, float(o["k"]))}

    g._encode = encode
    g._sample = lambda cond, noise: np.full((pol.CHUNK_LEN, pol.ACTION_DIM), cond["k"] + noise, np.float32)
    a, b = {"k": 1}, {"k": 2}

    out = g.chunk_batch([a] * 8, [0.1 * i for i in range(8)])
    assert encoded == [1] and out.shape == (8, pol.CHUNK_LEN, pol.ACTION_DIM)
    assert np.allclose(out[:, 0, 0], [1 + 0.1 * i for i in range(8)])
    assert float(g.features(a, out[0])["vis_tokens"][0, 0]) == 1.0 and encoded == [1]  # the batch's own pass

    out = g.chunk_batch([a, b, a], [0.0, 0.0, 0.5])
    assert encoded == [1, 1, 2] and np.allclose(out[:, 0, 0], [1.0, 2.0, 1.5])
    assert float(g.features(a, out[0])["vis_tokens"][0, 0]) == 1.0
    assert float(g.features(b, out[1])["vis_tokens"][0, 0]) == 2.0 and encoded == [1, 1, 2]

    assert np.allclose(g.chunk(b, 0.25), 2.25) and encoded == [1, 1, 2, 2]
    assert float(g.features({"k": 3}, None)["vis_tokens"][0, 0]) == 3.0 and encoded == [1, 1, 2, 2, 3]  # not sampled
