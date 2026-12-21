"""The LocoMan bed's ids and the refusal of LocoMan's official evaluation scenes in every layer (no simulator)."""

import dataclasses
import io
from contextlib import redirect_stderr, redirect_stdout

import pytest

from locomani.bench.locoman import __main__ as cli
from locomani.bench.locoman import episodes as EP
from locomani.bench.locoman import pools, run
from locomani.bench.locoman.config import POOLS, TASKS, LocomanBenchConfig, pool_size


@dataclasses.dataclass
class Root:
    task: str
    scene_idx: int
    split: str
    ep_seed: int
    tick: int = 120
    snapshot: object = None
    student_outcome: str = "timeout"
    student_steps: int = 900


def cfg(tmp_path, **kw):
    return LocomanBenchConfig(pool_dir=str(tmp_path / "pools"), **kw)


def test_ids_parse_and_keys_have_no_slash():
    assert EP.parse_id("bc1/P/7") == ("bc1", "P", 7)
    assert all("/" not in k for k in TASKS)
    for bad in ("bc1/P", "bc1/P/x", "Bimanual-Coordination/task1/P/0", "bc1/P/-1", "bc1/P/١"):
        with pytest.raises(EP.EpisodeRefused):
            EP.parse_id(bad)


def test_check_id_accepts_the_runs_pools_only(tmp_path):
    c = cfg(tmp_path)
    assert EP.check_id(c, "bc1/P/0") == ("bc1", "P", 0)
    assert EP.check_id(c, "bc6/P/59") == ("bc6", "P", 59)
    refused = {
        "bc1/E/0": "eval_official",
        "bc1/A/100": "opens pool",
        "bc1/P/60": "holds the indices",
        "bc9/P/0": "task key",
        "stub_lift/P/0": "stub task",
        "bc1/Q/0": "eval_official",
    }
    for eid, why in refused.items():
        with pytest.raises(EP.EpisodeRefused, match=why):
            EP.check_id(c, eid)
    gate = cfg(tmp_path, pools="PAS")
    assert EP.check_id(gate, "bc3/A/159")[2] == 159 and EP.check_id(gate, "bc3/S/100")[2] == 100
    for eid in ("bc3/A/99", "bc3/S/160", "bc3/E/100", "bc2/A/100"):
        with pytest.raises(EP.EpisodeRefused):
            EP.check_id(gate, eid)
    assert EP.check_id(cfg(tmp_path, stub=True), "stub_lift/P/3")[0] == "stub_lift"


def test_pool_sizes_leave_room_for_a_hidden_block():
    assert POOLS["P"] == (0, 60) and pool_size("P") == 60
    assert pool_size("A") == pool_size("S") == 160 and POOLS["A"][0] >= 100  # bench_pools.OFFSET_FLOOR


def test_the_config_never_opens_the_evaluation_scenes(tmp_path):
    for kw in (dict(pools="E"), dict(pools="PE"), dict(pools="")):
        with pytest.raises(ValueError):
            cfg(tmp_path, **kw).validate_scope()
    with pytest.raises(ValueError, match="below outputs"):
        LocomanBenchConfig(pool_dir="src/pools").validate_scope()
    LocomanBenchConfig(pool_dir="outputs/x").validate_scope()
    with pytest.raises(ValueError, match="render"):
        cfg(tmp_path, policy="tcp://127.0.0.1:5555", student="70k").validate_scope()
    with pytest.raises(ValueError, match="student"):
        cfg(tmp_path, policy="tcp://127.0.0.1:5555", render=True).validate_scope()
    with pytest.raises(EP.EpisodeRefused):
        EP.refuse_split("eval_official")
    assert EP.refuse_split("train_raw") == "train_raw" and EP.refuse_split("stub") == "stub"


def test_overrides_route_the_teachers_fields(tmp_path):
    c = cfg(tmp_path).with_overrides(["pools=PA", "teacher.n_samples=4", "teacher.motor.walk_speed=0.3", "mode=screen"])
    assert c.pools == "PA" and c.mode == "screen" and c.teacher == ("n_samples=4", "motor.walk_speed=0.3")
    with pytest.raises(ValueError):
        cfg(tmp_path).with_overrides(["mode=fast"])


def test_ids_of_ranges_and_files(tmp_path):
    assert EP.ids_of("bc1/P/0-2,bc6/P/5") == ["bc1/P/0", "bc1/P/1", "bc1/P/2", "bc6/P/5"]
    f = tmp_path / "ids.txt"
    f.write_text("bc1/P/3\n\nbc1/P/4\n")
    assert EP.ids_of(str(f)) == ["bc1/P/3", "bc1/P/4"]


def _store_entry(c, key="bc1", letter="P", root=None):
    split = c.split()
    root = root or Root(TASKS[key], 3, split, 4242)
    return pools.PoolStore(c, key, letter).add(root, dict(cand=0, rep=0), 1)


def test_resolve_checks_the_stored_entry(tmp_path):
    c = cfg(tmp_path)
    with pytest.raises(EP.EpisodeRefused, match="no entry"):
        EP.resolve(c, "bc1/P/0")
    e = _store_entry(c)
    assert EP.resolve(c, "bc1/P/0") == e and e["split"] == "train_raw" and e["student"] == c.student_label()
    with pytest.raises(EP.EpisodeRefused, match="student"):
        EP.resolve(dataclasses.replace(c, fake_noise=0.05), "bc1/P/0")
    # an entry edited to name the evaluation split is refused, and so is a root whose own split is the evaluation one
    store = pools.PoolStore(c, "bc1", "P")
    text = store.entries_path.read_text().replace('"split": "train_raw"', '"split": "eval_official"')
    store.entries_path.write_text(text)
    with pytest.raises(EP.EpisodeRefused, match="official evaluation"):
        EP.resolve(c, "bc1/P/0")


def test_a_root_of_the_evaluation_split_is_never_stored_nor_loaded(tmp_path):
    c = cfg(tmp_path)
    with pytest.raises(EP.EpisodeRefused):
        _store_entry(c, root=Root(TASKS["bc1"], 3, "eval_official", 1))
    e = _store_entry(c)
    store = pools.PoolStore(c, "bc1", "P")
    import hashlib
    import pickle

    bad = pickle.dumps(Root(TASKS["bc1"], 3, "eval_official", 4242))
    store.root_path(e).write_bytes(bad)
    with pytest.raises(EP.EpisodeRefused, match="does not match"):
        store.load_root(e)
    with pytest.raises(EP.EpisodeRefused, match="official evaluation"):
        store.load_root(dict(e, sha=hashlib.sha256(bad).hexdigest()))


def test_make_env_refuses_the_evaluation_split_before_building(tmp_path):
    c = cfg(tmp_path)
    with pytest.raises(EP.EpisodeRefused):
        run.make_env(c, TASKS["bc1"], "eval_official", 0)
    with pytest.raises(EP.EpisodeRefused):
        run.make_env(c, "Stub/lift_box", "stub", 0)  # not this run's split


def _cli(argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = cli.main(argv)
    return code, out.getvalue() + err.getvalue()


def test_cli_check_refuses_without_a_simulator(tmp_path):
    pd = f"pool_dir={tmp_path / 'pools'}"
    assert _cli(["check", "--ids", "bc1/P/0-3", "--set", pd])[0] == cli.EXIT_OK
    for ids, extra in (("bc1/E/0", []), ("bc1/A/100", []), ("bc1/P/0", ["--set", "pools=E"]), ("stub_lift/P/0", [])):
        code, text = _cli(["check", "--ids", ids, "--set", pd, *extra])
        assert code == cli.EXIT_ARGS and "error" in text, ids
    assert _cli(["check", "--ids", "bc1/A/100", "--set", pd, "--set", "pools=PA"])[0] == cli.EXIT_OK
    code, text = _cli(["check", "--ids", "bc1/P/0", "--set", pd, "--bench-set", "target=perception"])
    assert code == cli.EXIT_ARGS


def test_cli_run_refuses_ids_without_pool_entries_before_any_simulator(tmp_path):
    code, text = _cli(["run", "bc1", "--ids", "bc1/P/0", "--out", str(tmp_path / "rows.jsonl"),
                       "--set", f"pool_dir={tmp_path / 'pools'}"])  # fmt: skip
    assert code == cli.EXIT_ARGS and "no entry" in text and not (tmp_path / "rows.jsonl").exists()
    code, text = _cli(["run", "bc6", "--ids", "bc1/P/0", "--out", str(tmp_path / "r.jsonl"),
                       "--set", f"pool_dir={tmp_path / 'pools'}"])  # fmt: skip
    assert code == cli.EXIT_ARGS and "another task" in text
