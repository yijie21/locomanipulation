"""Third-person videos of the LocoMan correction dataset: the inset, the replay check and the per-episode index."""

import json
import pickle

import numpy as np
import pytest
from test_locoman_student_dataset import R, S, item, write_base

from locomani.locoman import dataset as ds
from locomani.locoman import views


def test_the_inset_sits_bottom_right_at_its_own_aspect_ratio():
    pytest.importorskip("cv2")
    frame = np.zeros((views.HEIGHT, views.WIDTH, 3), np.uint8)
    views.paste_inset(frame, np.full((376, 672, 3), 200, np.uint8))
    h = round(376 * views.INSET_WIDTH / 672)
    x, y = views.WIDTH - views.INSET_WIDTH - views.MARGIN, views.HEIGHT - h - views.MARGIN
    assert frame.shape == (views.HEIGHT, views.WIDTH, 3)
    assert (frame[y + h // 2, x + views.INSET_WIDTH // 2] == 200).all()
    assert (frame[y - 1, x + views.INSET_WIDTH // 2] == 255).all()  # the hairline border
    assert not frame[: y - 2].any() and not frame[:, : x - 2].any()


class FakeEnv:
    """Its state43 is the number of steps taken; `drift` adds an error from that step on."""

    def __init__(self, drift_at=None):
        self.t, self.drift_at, self.actions = 0, drift_at, []

    def get_flat_state43(self):
        off = 1.0 if self.drift_at is not None and self.t >= self.drift_at else 0.0
        return np.full(43, self.t + off)

    def step(self, a, render_obs=True):
        assert render_obs is False
        self.actions.append(np.asarray(a))
        self.t += 1


def frames(n):
    return [dict(state43=np.full(43, float(t)), motion_token=np.full(64, t, np.float32), lhc=0.5, rhc=1.0) for t in
            range(n)]  # fmt: skip


def test_replay_films_the_slice_after_stepping_from_tick_zero():
    env, filmed, follows = FakeEnv(), [], []
    worst = views.replay(env, frames(10), 3, 4, filmed.append, follow=lambda: follows.append(env.t))
    assert worst == 0.0 and filmed == [0, 1, 2, 3]
    assert len(env.actions) == 7 and follows == list(range(1, 8))
    assert env.actions[5].shape == (66,) and env.actions[5][0] == 5 and env.actions[5][64:].tolist() == [0.5, 1.0]


def test_replay_refuses_to_leave_the_recorded_states():
    with pytest.raises(views.Diverged, match="tick 2"):
        views.replay(FakeEnv(drift_at=2), frames(10), 3, 4, lambda k: None)
    with pytest.raises(ValueError, match="outside"):
        views.replay(FakeEnv(), frames(5), 3, 4, lambda k: None)


def build(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    base, harvest = tmp_path / "base", tmp_path / "harvest"
    write_base(base, pa, pq)
    harvest.mkdir()
    # T/b has half T/a's rescues, so the builder writes its one episode twice.
    for name, value in (("a0", item("T/a", 0, [S, S, R, S])), ("a1", item("T/a", 1, [S, R, R])),
                        ("b0", item("T/b", 0, [S, R, S]))):  # fmt: skip
        value.update(mp4_path=str(harvest / f"{name}.mp4"))
        if name == "a1":
            value.update(suite="perturbed")
        (harvest / f"{name}.pkl").write_bytes(pickle.dumps(value))

    def trim(source, dest, start, n):
        dest.write_bytes(b"mp4")

    out = tmp_path / "corr"
    ds.build(base, out, ("T/a", "T/b"), harvest_roots=[harvest], trim_video=trim)
    return out


def test_every_episode_gets_a_preview_or_a_reason(tmp_path):
    corr, filmed, logs = build(tmp_path), [], []

    def film(cfg, item, start, n, ego, dest):
        filmed.append((item["task_id"], item["scene_idx"], start, n, ego.name))
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"src")
        return 0.0

    def preview(src, stem):
        path = stem.with_name(stem.name + ".mp4")
        path.write_bytes(b"preview")
        return [path]

    out = tmp_path / "views"
    rows = views.render_dataset(corr, out, cfg=None, film=film, preview=preview, log=logs.append)
    assert filmed == [("T/a", 0, 2, 2, "episode_000000.mp4"), ("T/b", 0, 1, 2, "episode_000002.mp4")]
    assert [(r["episode_index"], r["status"], r.get("copy_of")) for r in rows] == [
        (0, "rendered", None),
        (1, "skipped", None),
        (2, "rendered", None),
        (3, "rendered", 2),
    ]
    assert "suite 'perturbed'" in rows[1]["reason"] and any(line.startswith("WARN episode_000001_a1") for line in logs)
    assert rows[3]["previews"] == rows[2]["previews"] == ["episode_000002_b0.mp4"]
    assert (out / "source/episode_000000_a0.mp4").read_bytes() == b"src"
    assert [json.loads(line) for line in (out / "index.jsonl").read_text().splitlines()] == rows
    with pytest.raises(FileExistsError):
        views.render_dataset(corr, out, cfg=None, film=film, preview=preview, log=logs.append)


def test_a_failing_render_skips_only_its_episode(tmp_path):
    corr = build(tmp_path)

    def film(cfg, item, start, n, ego, dest):
        if item["task_id"] == "T/a":
            raise RuntimeError("no GL")
        return 0.0

    rows = views.render_dataset(corr, tmp_path / "views", None, film=film, preview=lambda s, t: [], log=lambda m: None)
    assert [r["status"] for r in rows] == ["skipped", "skipped", "rendered", "rendered"]
    assert rows[0]["reason"] == "RuntimeError: no GL"


@pytest.mark.parametrize(
    "extra, message",
    [
        (["--third-person-dir", "V"], "give --harvest-roots and --locoman-config"),
        (["--build-base-subset", "--third-person-dir", "V", "--locoman-config", "C"], "give --harvest-roots"),
    ],
)
def test_the_dataset_cli_films_only_corrections_with_a_config(tmp_path, capsys, extra, message):
    argv = ["--base-dir", "B", "--out-dir", str(tmp_path / "o")]
    if "--build-base-subset" not in extra:
        argv += ["--harvest-roots", "H"]
    with pytest.raises(SystemExit):
        ds.main(argv + [a if a != "V" else str(tmp_path / "v") for a in extra])
    assert message in capsys.readouterr().err
