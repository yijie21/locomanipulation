"""The LocoMan failure pools: disjoint scenes and seed streams per pool, failures only, resumable builds (no simulator)."""

import dataclasses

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

    def reset(self):
        self.resets += 1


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


def build(c, key, letter, count, finder, **kw):
    envs = {}

    def open_env(task, split, scene_idx):
        return envs.setdefault((task, split, scene_idx), Env(task, split, scene_idx))

    return pools.build(c, key, letter, count, finder=finder, open_env=open_env, student=lambda env: "student",
                       make_judge=lambda env: ("judge", env.scene_idx), log=lambda s: None, **kw)  # fmt: skip


@pytest.mark.parametrize("key", ["bc1", "bc2", "bc6"])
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
    out = build(c, "bc2", "P", 3, fake_finder(fail_every=10**9))  # nobody fails (seed % huge != 0 almost always)
    assert out["walked"] == 4 and len(out["added"]) <= 1
    dry = build(LocomanBenchConfig(pool_dir=str(tmp_path / "d")), "bc2", "P", 3, None, dry_run=True)
    assert [x["cand"] for x in dry["candidates"]] == [0, 1, 2] and not (tmp_path / "d").exists()
    with pytest.raises(EP.EpisodeRefused, match="student"):
        build(dataclasses.replace(c, fake_noise=0.5), "bc2", "P", 1, fake_finder())


def test_stub_pools_share_the_one_scene_but_not_the_seeds(tmp_path):
    c = LocomanBenchConfig(pool_dir=str(tmp_path), stub=True)
    assert pools.scene_partition("stub_lift", "stub") == {k: [0] for k in KINDS}
    p = build(c, "stub_lift", "P", 2, fake_finder())
    s = build(c, "stub_lift", "S", 2, fake_finder())
    assert p["added"] == [0, 1] and s["added"] == [100, 101]
    ps = {e["ep_seed"] for e in pools.PoolStore(c, "stub_lift", "P").entries()}
    assert not ps & {e["ep_seed"] for e in pools.PoolStore(c, "stub_lift", "S").entries()}
