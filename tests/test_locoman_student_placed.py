"""The PlacedJudge audit of harvested rescues (locomani.locoman.placed) and the harvest's judge setting: the bed's config,
its CLI and the Bed, with fakes (no simulator)."""

import json
import pickle

import numpy as np
import pytest

from locomani.bench.locoman import __main__ as cli
from locomani.bench.locoman import config as bench_config
from locomani.bench.locoman import guard
from locomani.bench.locoman import run as bench_run
from locomani.locoman import placed, views


def frames(n, hands=(0.5, 1.0)):
    return [dict(state43=np.full(43, float(t)), motion_token=np.full(64, t, np.float32), lhc=hands[0], rhc=hands[1])
            for t in range(n)]  # fmt: skip


class FakeEnv:
    """state43 is the number of steps taken."""

    def __init__(self):
        self.t, self.actions, self.closed = 0, [], False
        self.spec = {"max_steps_50hz": 12}

    @property
    def step_50hz(self):
        return self.t

    def get_flat_state43(self):
        return np.full(43, float(self.t))

    def step(self, a, render_obs=True):
        assert render_obs is False
        self.actions.append(np.asarray(a))
        self.t += 1

    def close(self):
        self.closed = True


class FakeJudge:
    """Succeeds once the env has taken `at` steps (never: None)."""

    def __init__(self, env, at):
        self.at, self.stop, self.stop_step, self.official_done, self.checks = at, None, None, True, [{"still": True}]

    def update(self, env):
        if self.stop is None and self.at is not None and env.t >= self.at:
            self.stop, self.stop_step = "success", env.t


@pytest.fixture
def fake_judge(monkeypatch):
    from locomani.locoman import judge

    made = []

    def make(at):
        def make_judge(env, kind="official"):
            assert kind == "placed"
            made.append(FakeJudge(env, at))
            return made[-1]

        monkeypatch.setattr(judge, "make_judge", make_judge)
        return made

    return make


def test_the_release_is_the_last_token_with_open_hands():
    a = placed.release_action(frames(5))
    assert a.shape == (66,) and (a[:64] == 4).all() and a[64:].tolist() == [0.0, 0.0]


@pytest.mark.parametrize("at, verdict, release_ticks", [(12, "placed", 2), (None, "not_placed", 50)])
def test_a_rescue_is_replayed_then_released(fake_judge, at, verdict, release_ticks):
    fake_judge(at)
    env = FakeEnv()
    row = placed.audit_item(None, dict(rec_frames=frames(10)), 50, opener=lambda cfg, item: env)
    assert row["verdict"] == verdict and row["how"] == "released" and row["release_ticks"] == release_ticks
    assert row["recorded_ticks"] == 10 and row["max_state_dev"] == 0.0 and env.closed
    assert row["deadline_ticks"] == 12 and env.spec["max_steps_50hz"] == 60  # the release runs past the deadline
    assert len(env.actions) == 10 + release_ticks
    assert all(a[64:].tolist() == [0.0, 0.0] and (a[:64] == 9).all() for a in env.actions[10:])


def test_a_rescue_harvested_under_placed_passes_and_a_perturbed_one_is_skipped():
    def never(cfg, item):
        raise AssertionError("no env for these")

    assert placed.audit_item(None, dict(judge="placed"), 50, opener=never) == dict(verdict="placed", how="harvested")
    assert placed.audit_item(None, dict(suite="perturbed"), 50, opener=never)["verdict"] == "skipped"


def test_a_diverging_replay_raises(fake_judge):
    fake_judge(None)
    env = FakeEnv()
    bad = frames(10)
    bad[3]["state43"] = bad[3]["state43"] + 1.0
    with pytest.raises(views.Diverged, match="tick 3"):
        placed.audit_item(None, dict(rec_frames=bad), 50, opener=lambda cfg, item: env)
    assert env.closed


def write_harvest(root):
    for task, names in (("bc1", ("a", "b")), ("bc3", ("c", "d"))):
        (root / task / "rescues").mkdir(parents=True)
        for n in names:
            item = dict(task_id=f"Bimanual-Coordination/{task}", name=n)
            (root / task / "rescues" / f"{n}.pkl").write_bytes(pickle.dumps(item))
    (root / "bc1" / "shards").mkdir()
    (root / "bc1" / "shards" / "x.pkl").write_bytes(b"not a rescue")


def test_audit_links_the_placed_rescues_and_writes_a_row_each(tmp_path):
    root, out = tmp_path / "harvest", tmp_path / "harvest_placed"
    write_harvest(root)
    verdicts = dict(a="placed", b="not_placed", d="placed")

    def judge_item(cfg, item, settle_ticks):
        assert settle_ticks == 100
        if item["name"] == "c":
            raise views.Diverged("tick 7: off")
        if item["name"] == "d":
            raise RuntimeError("boom")
        return dict(verdict=verdicts[item["name"]])

    counts = placed.audit(root, out, None, settle_s=2.0, judge_item=judge_item, log=lambda s: None)
    assert counts == {"Bimanual-Coordination/bc1": {"placed": 1, "not_placed": 1},
                      "Bimanual-Coordination/bc3": {"diverged": 1, "error": 1}}  # fmt: skip
    links = sorted(p.relative_to(out).as_posix() for p in out.rglob("*.pkl"))
    assert links == ["bc1/rescues/a.pkl"]
    assert (out / "bc1/rescues/a.pkl").is_symlink() and (out / "bc1/rescues/a.pkl").resolve() == (
        root / "bc1/rescues/a.pkl"
    ).resolve()
    rows = [json.loads(line) for line in (out / "audit.jsonl").read_text().splitlines()]
    assert [r["verdict"] for r in rows] == ["placed", "not_placed", "diverged", "error"]
    assert rows[2]["reason"] == "tick 7: off" and "boom" in rows[3]["reason"]
    assert not (tmp_path / "harvest_placed.partial").exists()
    with pytest.raises(FileExistsError, match="move it away"):
        placed.audit(root, out, None, judge_item=judge_item, log=lambda s: None)


def test_audit_refuses_a_partial_one_and_an_empty_harvest(tmp_path):
    root = tmp_path / "harvest"
    write_harvest(root)
    (tmp_path / "p.partial").mkdir()
    with pytest.raises(FileExistsError, match="p.partial"):
        placed.audit(root, tmp_path / "p", None, judge_item=None, log=lambda s: None)
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no rescues"):
        placed.audit(tmp_path / "empty", tmp_path / "q", None, judge_item=None, log=lambda s: None)
    assert not (tmp_path / "q").exists() and not (tmp_path / "q.partial").exists()


def test_the_cli_refuses_an_existing_out_dir(tmp_path, capsys, monkeypatch):
    from locomani.locoman import config as locoman_config

    root = tmp_path / "harvest"
    write_harvest(root)
    (tmp_path / "out").mkdir()
    monkeypatch.setattr(locoman_config.LocomanConfig, "load", classmethod(lambda cls, path: None))
    argv = ["--harvest-root", str(root), "--out-dir", str(tmp_path / "out"), "--locoman-config", "x.json"]
    assert placed.main(argv) == 2
    assert "move it away" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        placed.main([*argv, "--settle-s", "0"])


def test_the_bench_judge_setting():
    cfg = bench_config.LocomanBenchConfig()
    assert cfg.judge == "official"
    assert cfg.with_overrides(["judge=placed"]).judge == "placed"
    with pytest.raises(ValueError, match="not in"):
        cfg.with_overrides(["judge=lenient"])
    with pytest.raises(ValueError, match="stub tasks place nothing"):
        cfg.with_overrides(["judge=placed", "stub=true"]).validate_scope()
    assert "PlacedJudge" in guard.FORBIDDEN_ANY


def test_the_judge_kinds_agree():
    judge = pytest.importorskip("locomani.locoman.judge")
    assert bench_config.JUDGES == judge.JUDGES


def test_a_run_needs_the_judge_its_pool_was_built_under(tmp_path, capsys):
    from locomani.bench.locoman import pools

    c = bench_config.LocomanBenchConfig(pool_dir=str(tmp_path), judge="placed")
    store = pools.PoolStore(c, "bc1", "P")
    store.dir.mkdir(parents=True)
    entry = dict(key="bc1", letter="P", n=0, task=bench_config.TASKS["bc1"], split="train_raw", judge="placed",
                 student=c.student_label())  # fmt: skip
    store.entries_path.write_text(json.dumps(entry) + "\n")
    run = ["run", "bc1", "--ids", "bc1/P/0", "--out", str(tmp_path / "rows.jsonl"), "--set", f"pool_dir={tmp_path}"]
    assert cli.main(run) == cli.EXIT_ARGS  # the default judge is the official one
    assert "built under judge=placed" in capsys.readouterr().err
    assert cli.main(["check", "--ids", "bc1/P/0", "--set", "judge=placed"]) == cli.EXIT_OK


def test_the_bed_builds_the_configured_judge(monkeypatch):
    from locomani.locoman import judge

    calls = []
    monkeypatch.setattr(judge, "make_judge", lambda env, kind="official": calls.append((env, kind)) or "j")
    bed = bench_run.Bed(bench_config.LocomanBenchConfig().with_overrides(["judge=placed"]), None)
    assert bed.judge("env") == "j" and calls == [("env", "placed")]
