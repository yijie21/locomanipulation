"""The LocoMan failure pools: disjoint scenes and seed streams per pool, failures only (and only those the student does not
get out of alone), the judge they were built under, resumable builds (no simulator)."""

import dataclasses
import json

import pytest

from locomani.bench.locoman import episodes as EP
from locomani.bench.locoman import pools
from locomani.bench.locoman.config import KINDS, POOLS, TASKS, LocomanBenchConfig
from locomani.locoman import manifest


@dataclasses.dataclass
class Root:
    task: str
    scene_idx: int
    split: str
    ep_seed: int
    tick: int
    snapshot: object
    student_outcome: str
    student_steps: int


class Env:
    def __init__(self, task, split, scene_idx):
        self.task_id, self.split, self.scene_idx, self.resets = task, split, scene_idx, 0
        self.stances = []  # the stance offset of every reset (None: the scene's recorded stance)

    def reset(self, stance_offset_xy_yaw=None):
        self.resets += 1
        self.stances.append(stance_offset_xy_yaw)


def fake_finder(fail_every=2):
    """A student that fails on every candidate whose seed is even modulo `fail_every` (deterministic)."""
    calls = []

    def find_root(env, judge, policy, *, task, scene_idx, split, ep_seed, risk=None, cfg=None):
        calls.append((task, scene_idx, split, ep_seed))
        assert env.resets >= 1 and judge == ("judge", env.scene_idx) and policy == "student" and risk is None
        if ep_seed % fail_every:
            return None
        return Root(task, scene_idx, split, ep_seed, 100 + scene_idx, {"state": ep_seed}, "timeout", 1200)

    find_root.calls = calls
    return find_root


def build(c, key, letter, count, finder, envs=None, rerun=None, **kw):
    """`rerun(env, judge, policy, root, i)`: the student alone from the root; by default it never succeeds."""
    envs = {} if envs is None else envs

    def open_env(task, split, scene_idx):
        return envs.setdefault((task, split, scene_idx), Env(task, split, scene_idx))

    return pools.build(c, key, letter, count, finder=finder, open_env=open_env, student=lambda env: "student",
                       make_judge=lambda env: ("judge", env.scene_idx), rerun=rerun or (lambda *a: False),
                       log=lambda s: None, **kw)  # fmt: skip


@pytest.mark.parametrize("key", ["bc1", "bc3", "bc6"])
def test_train_raw_scenes_are_dealt_to_disjoint_pools(key):
    part = pools.scene_partition(key, "train_raw")
    allsc = manifest.scenes(TASKS[key], "train_raw")
    assert sorted(s for p in part.values() for s in p) == sorted(allsc)
    for a in KINDS:
        for b in KINDS:
            if a < b:
                assert not set(part[a]) & set(part[b]), (key, a, b)
        assert len(part[a]) >= len(allsc) // 3
    assert pools.scene_partition(key, "train_raw") == part  # deterministic


@pytest.mark.parametrize("key,split", [("bc1", "train_raw"), ("bc6", "train_raw"), ("stub_lift", "stub")])
def test_candidate_seeds_are_disjoint_between_pools(key, split):
    seen = {}
    for letter in KINDS:
        c = [pools.candidate(key, letter, split, i) for i in range(300)]
        pairs = {(x["scene_idx"], x["ep_seed"]) for x in c}
        assert len(pairs) == 300, (key, letter)  # no candidate repeats inside a pool
        seen[letter] = pairs
    assert not seen["P"] & seen["A"] and not seen["P"] & seen["S"] and not seen["A"] & seen["S"]
    assert not {s for _, s in seen["P"]} & {s for _, s in seen["A"] | seen["S"]}
    assert pools.candidate(key, "P", split, 7) == pools.candidate(key, "P", split, 7)


def test_the_evaluation_split_is_refused_by_the_pool_code(tmp_path):
    for split in ("eval_official", "nope"):
        with pytest.raises(EP.EpisodeRefused):
            pools.scene_partition("bc1", split)
    c = LocomanBenchConfig(pool_dir=str(tmp_path))
    with pytest.raises(EP.EpisodeRefused):
        build(c, "bc1", "E", 3, fake_finder())
    with pytest.raises(EP.EpisodeRefused):
        build(c, "stub_lift", "P", 3, fake_finder())  # a stub key on a train_raw run
    with pytest.raises(ValueError):
        build(dataclasses.replace(c, pools="E"), "bc1", "P", 3, fake_finder())


def test_build_keeps_failures_only_and_resumes(tmp_path):
    c = LocomanBenchConfig(pool_dir=str(tmp_path / "pools"))
    f = fake_finder()
    out = build(c, "bc1", "P", 3, f)
    assert out["added"] == [0, 1, 2] and out["walked"] == len(f.calls) >= 3
    store = pools.PoolStore(c, "bc1", "P")
    ents = store.entries()
    assert [e["n"] for e in ents] == [0, 1, 2]
    assert all(e["ep_seed"] % 2 == 0 and e["split"] == "train_raw" and e["task"] == TASKS["bc1"] for e in ents)
    part = set(pools.scene_partition("bc1", "train_raw")["P"])
    assert all(e["scene_idx"] in part for e in ents)
    r = store.load_root(ents[1])
    assert isinstance(r, Root) and r.ep_seed == ents[1]["ep_seed"] and r.snapshot == {"state": r.ep_seed}
    assert str(tmp_path / "pools" / "train_raw" / "bc1" / "P") == out["dir"]
    walked = store.meta()["next_candidate"]
    out2 = build(c, "bc1", "P", 2, f)  # continues after the last candidate walked
    assert out2["added"] == [3, 4]
    cands = [e["cand"] for e in store.entries()]
    assert cands == sorted(cands) and len(set(cands)) == 5 and min(cands[3:]) >= walked
    # the acceptance pool starts at its first index and walks its own candidates
    a = build(c, "bc1", "A", 2, fake_finder())
    assert a["added"] == [POOLS["A"][0], POOLS["A"][0] + 1]
    seeds_p = {e["ep_seed"] for e in store.entries()}
    assert not seeds_p & {e["ep_seed"] for e in pools.PoolStore(c, "bc1", "A").entries()}


def test_build_stops_at_the_budget_and_the_pool_size(tmp_path):
    c = LocomanBenchConfig(pool_dir=str(tmp_path), max_candidates=4)
    out = build(c, "bc3", "P", 3, fake_finder(fail_every=10**9))  # nobody fails (seed % huge != 0 almost always)
    assert out["walked"] == 4 and len(out["added"]) <= 1
    dry = build(LocomanBenchConfig(pool_dir=str(tmp_path / "d")), "bc3", "P", 3, None, dry_run=True)
    assert [x["cand"] for x in dry["candidates"]] == [0, 1, 2] and not (tmp_path / "d").exists()
    with pytest.raises(EP.EpisodeRefused, match="student"):
        build(dataclasses.replace(c, fake_noise=0.5), "bc3", "P", 1, fake_finder())


def test_a_pool_is_refused_at_another_student_cadence(tmp_path):
    from locomani.locoman.config import LocomanConfig

    c = LocomanBenchConfig(pool_dir=str(tmp_path / "pools"))
    build(c, "bc1", "P", 1, fake_finder())
    store = pools.PoolStore(c, "bc1", "P")
    assert store.meta()["exec_steps"] == 10 and store.cadence_problem() is None
    LocomanConfig(exec_steps=30).dump(tmp_path / "exec30.json")
    c30 = dataclasses.replace(c, locoman_config=str(tmp_path / "exec30.json"))
    with pytest.raises(EP.EpisodeRefused, match="built at exec_steps 10; this run's LocomanConfig has 30"):
        build(c30, "bc1", "P", 1, fake_finder())
    with pytest.raises(EP.EpisodeRefused, match="exec_steps 10"):
        pools.PoolStore(c30, "bc1", "P").load_root(store.entries()[0])
    assert build(c30, "bc1", "A", 1, fake_finder())["added"]  # a new pool takes the run's cadence
    assert pools.PoolStore(c30, "bc1", "A").meta()["exec_steps"] == 30


def test_bc6_candidates_start_at_a_perturbed_stance(tmp_path, monkeypatch):
    for i in range(40):
        c = pools.candidate("bc6", "A", "train_raw", i)
        assert c["stance_offset"] == list(manifest.stance_perturbation(c["scene_idx"], pert_seed=c["rep"] + 1))
    assert pools.candidate("bc1", "A", "train_raw", 0)["stance_offset"] is None
    assert pools.candidate("stub_lift", "P", "stub", 3)["stance_offset"] is None
    part = pools.scene_partition("bc6", "train_raw")["P"]
    first, again = pools.candidate("bc6", "P", "train_raw", 0), pools.candidate("bc6", "P", "train_raw", len(part))
    assert first["scene_idx"] == again["scene_idx"] and first["stance_offset"] != again["stance_offset"]  # rep 0 vs 1

    c = LocomanBenchConfig(pool_dir=str(tmp_path / "pools"))
    envs = {}
    build(c, "bc6", "P", 2, fake_finder(), envs=envs)
    store = pools.PoolStore(c, "bc6", "P")
    assert store.meta()["start"] == "perturbed"
    ents = store.entries()
    walked = [pools.candidate("bc6", "P", "train_raw", i) for i in range(store.meta()["next_candidate"])]
    assert sorted(tuple(x) for e in envs.values() for x in e.stances) == sorted(
        tuple(w["stance_offset"]) for w in walked
    )
    for e in ents:
        assert e["start"] == "perturbed" and e["stance_offset"] == walked[e["cand"]]["stance_offset"]
    envs = {}
    build(c, "bc1", "P", 1, fake_finder(), envs=envs)
    assert pools.PoolStore(c, "bc1", "P").meta()["start"] == "nominal"
    assert {x for e in envs.values() for x in e.stances} == {None}
    assert pools.PoolStore(c, "bc1", "P").entries()[0]["stance_offset"] is None

    # a pool is refused once its task's start changes (a meta without `start` started nominal)
    monkeypatch.setattr(pools, "PERTURBED_START", ("bc1",))
    with pytest.raises(
        EP.EpisodeRefused, match="built with nominal starts; config.PERTURBED_START gives bc1 perturbed"
    ):
        build(c, "bc1", "P", 1, fake_finder())
    with pytest.raises(EP.EpisodeRefused, match="built with perturbed starts"):
        pools.PoolStore(c, "bc6", "P").load_root(ents[0])


def test_stub_pools_share_the_one_scene_but_not_the_seeds(tmp_path):
    c = LocomanBenchConfig(pool_dir=str(tmp_path), stub=True)
    assert pools.scene_partition("stub_lift", "stub") == {k: [0] for k in KINDS}
    p = build(c, "stub_lift", "P", 2, fake_finder())
    s = build(c, "stub_lift", "S", 2, fake_finder())
    assert p["added"] == [0, 1] and s["added"] == [100, 101]
    ps = {e["ep_seed"] for e in pools.PoolStore(c, "stub_lift", "P").entries()}
    assert not ps & {e["ep_seed"] for e in pools.PoolStore(c, "stub_lift", "S").entries()}


def test_a_root_the_student_gets_out_of_alone_is_dropped(tmp_path):
    c = LocomanBenchConfig(pool_dir=str(tmp_path / "pools"))
    assert c.root_reruns == 2
    calls, logs = [], []

    def rerun(env, judge, policy, root, i):
        assert judge == ("judge", env.scene_idx) and policy == "student"
        calls.append((root.ep_seed, i))
        return root.ep_seed % 4 == 0 and i == 1  # the student succeeds on the second rerun of every other failure

    out = build(c, "bc1", "P", 3, fake_finder(), rerun=rerun)
    store = pools.PoolStore(c, "bc1", "P")
    ents = store.entries()
    assert len(ents) == 3 and all(e["ep_seed"] % 4 == 2 and e["reruns"] == 2 and e["judge"] == "official" for e in ents)
    seeds = [s for s, _ in calls]
    assert all(seeds.count(s) == 2 for s in set(seeds))  # both reruns ran: the first fails for every root
    flaky = {s for s in seeds if s % 4 == 0}
    assert out["flaky"] == len(flaky) >= 1 and store.meta()["flaky"] == out["flaky"]
    assert store.meta()["root_reruns"] == 2 and store.meta()["next_candidate"] == out["walked"]
    # a flaky root uses up its candidate: the next build does not walk it again
    more = build(c, "bc1", "P", 1, fake_finder(), rerun=rerun)
    assert more["added"] == [3] and store.meta()["flaky"] == out["flaky"] + more["flaky"]

    off = dataclasses.replace(c, pool_dir=str(tmp_path / "off"), root_reruns=0)
    build(off, "bc1", "P", 2, fake_finder(), rerun=lambda *a: logs.append(a) or True)
    assert not logs and [e["reruns"] for e in pools.PoolStore(off, "bc1", "P").entries()] == [0, 0]
    with pytest.raises(EP.EpisodeRefused, match="built with 2 student reruns per root; this run has root_reruns=0"):
        build(dataclasses.replace(c, root_reruns=0), "bc1", "P", 1, fake_finder())
    with pytest.raises(ValueError, match="root_reruns"):
        dataclasses.replace(c, root_reruns=-1).validate_scope()


def test_a_pool_keeps_the_judge_it_was_built_under(tmp_path):
    c = LocomanBenchConfig(pool_dir=str(tmp_path / "pools"), judge="placed")
    build(c, "bc1", "P", 1, fake_finder())
    store = pools.PoolStore(c, "bc1", "P")
    entry = store.entries()[0]
    assert store.meta()["judge"] == "placed" and entry["judge"] == "placed" and store.judge_problem() is None
    assert EP.resolve(c, "bc1/P/0")["n"] == 0 and store.load_root(entry).ep_seed == entry["ep_seed"]
    official = dataclasses.replace(c, judge="official")
    with pytest.raises(EP.EpisodeRefused, match="built under judge=placed .* this run has judge=official"):
        build(official, "bc1", "P", 1, fake_finder())
    with pytest.raises(EP.EpisodeRefused, match="judge=placed"):
        pools.PoolStore(official, "bc1", "P").load_root(entry)
    with pytest.raises(EP.EpisodeRefused, match="built under judge=placed"):
        EP.resolve(official, "bc1/P/0")
    # a pool from before the setting was built under the official judge, its roots not rerun
    meta = {k: v for k, v in store.meta().items() if k not in ("judge", "root_reruns", "flaky")}
    store.meta_path.write_text(json.dumps(meta))
    store.entries_path.write_text(json.dumps({k: v for k, v in entry.items() if k not in ("judge", "reruns")}) + "\n")
    assert "judge=official" in store.judge_problem() and pools.PoolStore(official, "bc1", "P").judge_problem() is None
    assert EP.resolve(official, "bc1/P/0")["n"] == 0
    with pytest.raises(EP.EpisodeRefused, match="built with 0 student reruns per root"):
        build(official, "bc1", "P", 1, fake_finder())
    assert build(dataclasses.replace(official, root_reruns=0), "bc1", "P", 1, fake_finder())["added"] == [1]


def test_a_student_rerun_hands_back_at_once_under_a_seed_of_its_own():
    seen = []

    class Teacher:
        @staticmethod
        def run_takeover(env, judge, policy, run_package, root, cfg, *, mode):
            class Facade:
                def handback(self, reason):
                    seen.append((root.ep_seed, root.tick, root.snapshot, reason, mode, cfg))
                    raise KeyboardInterrupt  # what the teacher's Handback does to a package: it unwinds it

            with pytest.raises(KeyboardInterrupt):
                run_package(Facade())
            return dataclasses.make_dataclass("Res", ["success", "error"])(root.ep_seed % 2 == 0, env)

    root = Root("Bimanual-Coordination/task1", 3, "train_raw", 77, 160, {"state": 1}, "timeout", 1000)
    wins = [pools.student_rerun(Teacher, None, "judge", "student", root, "tcfg", i) for i in range(4)]
    seeds = [s[0] for s in seen]
    assert len(set(seeds)) == 4 and 77 not in seeds and root.ep_seed == 77  # one stream per rerun, the root untouched
    assert seeds == [manifest.seed(77, pools.RERUN_TAG, i) for i in range(4)]
    assert all(s[1:] == (160, {"state": 1}, "student rerun", "full", "tcfg") for s in seen)
    assert wins == [s % 2 == 0 for s in seeds]
    with pytest.raises(RuntimeError, match="student rerun 0 of scene 3"):
        pools.student_rerun(Teacher, "boom", "judge", "student", root, "tcfg", 0)
