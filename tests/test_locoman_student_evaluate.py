"""LocoMan student evaluation: the Q20 / Q21 criteria report and the sharded runner, with doubles.

`LOCOMAN_CLUSTER_EVAL_DIR` may name a folder holding the cluster's two 1,080-episode files
(locoman_70k_eval_official_1080.jsonl, locoman_70k_step4c_clean_eval_1080.jsonl); the regression test on them
is skipped otherwise. Those files are not part of the repository.
"""

import dataclasses
import json
import os
from pathlib import Path

import pytest

from locomani.locoman import evaluate as ev
from locomani.locoman import manifest

BC1, BC2, BC6 = "Bimanual-Coordination/task1", "Bimanual-Coordination/task2", "Bimanual-Coordination/task6"
BC3 = "Bimanual-Coordination/task3"
LB1 = "Lower-Body-Control/task1"
# The first pilot's rules (2026-12-15: BC1 + BC6 pooled, BC2 a stratum of its own, BC3 a retention task).
FIRST_PILOT = ev.Criteria(
    pooled_tasks=(BC1, BC6),
    hard_tasks=(BC2,),
    retention_tasks=(BC3, *manifest.RETENTION_CHECK_TASKS),
)


def rows(task, successes, n=30, rep=0):
    """n episodes of a task in the eval layout (20 nominal, then 10 perturbed); the first `successes` succeed."""
    out = {}
    for i in range(n):
        suite, scene = ("nominal", i) if i < 20 else ("perturbed", i - 20)
        row = dict(task_id=task, scene_idx=scene, suite=suite, rep=rep, official_success=i < successes)
        out[ev.pair_key(row)] = row
    return out


def merge(*parts):
    out = {}
    for part in parts:
        out.update(part)
    return out


def test_short_names_and_pair_keys():
    assert [ev.short_name(t) for t in (BC1, LB1, "Upper-Body-Manipulation/task3")] == ["BC1", "LB1", "UB3"]
    assert ev.pair_key(dict(task_id=BC1, scene_idx=3, suite="perturbed")) == (BC1, 3, "perturbed", 0)
    assert ev.pair_key(dict(task_id=BC1, scene_idx="3", suite="nominal", rep=1)) == (BC1, 3, "nominal", 1)


def test_fisher_exact_matches_known_values():
    assert ev.fisher_exact_two_sided(8, 2, 1, 5) == pytest.approx(0.034965, abs=1e-6)
    assert ev.fisher_exact_two_sided(0, 30, 0, 30) == 1.0
    assert ev.fisher_exact_two_sided(6, 24, 0, 30) == pytest.approx(0.0237207, abs=1e-6)
    stats = pytest.importorskip("scipy.stats")
    for table in ((3, 7, 9, 1), (12, 18, 5, 25), (1, 0, 0, 1)):
        expected = stats.fisher_exact([[table[0], table[1]], [table[2], table[3]]], alternative="two-sided")[1]
        assert ev.fisher_exact_two_sided(*table) == pytest.approx(expected, rel=1e-9)


def test_paired_bootstrap():
    assert ev.paired_bootstrap([]) is None
    assert ev.paired_bootstrap([0] * 10) == [0.0, 0.0]
    assert ev.paired_bootstrap([1] * 10) == [100.0, 100.0]
    lo, hi = ev.paired_bootstrap([1] * 6 + [0] * 54)
    assert 0 < lo < 10 < hi
    assert ev.paired_bootstrap([1, 0, -1], seed=1) == ev.paired_bootstrap([1, 0, -1], seed=1)
    with pytest.raises(ValueError):
        ev.paired_bootstrap([2])


def test_default_criteria_follow_the_manifest():
    c = ev.Criteria()
    assert c.pooled_tasks == manifest.PILOT_TASKS == (BC1, BC3, BC6)
    assert c.retention_tasks == manifest.RETENTION_CHECK_TASKS and c.hard_tasks == ()


def test_report_passes_a_clear_improvement_and_warns_on_retention():
    baseline = merge(rows(BC1, 5), rows(BC3, 10), rows(BC6, 10), rows(LB1, 30))
    # Candidate: +8 on BC1, BC3 and BC6, and LB1 loses its 10 perturbed episodes (-100 pp OOD).
    candidate = merge(rows(BC1, 13), rows(BC3, 18), rows(BC6, 18), rows(LB1, 20))
    result = ev.criteria_report(baseline, candidate)
    pooled, hard, retention = result["pooled"], result["hard"], result["retention"]
    assert (pooled["n"], pooled["baseline_successes"], pooled["candidate_successes"]) == (90, 25, 49)
    assert pooled["delta_pp"] == pytest.approx(26.67) and pooled["ci_pp"][0] > 0 and pooled["pass"]
    assert pooled["tasks"] == ["BC1", "BC3", "BC6"]
    assert (hard["n"], hard["tasks"], hard["pass"]) == (0, [], True)  # no stratum: the rule does not apply
    assert result["student_pass"]
    assert retention["tasks"] == ["LB1"] and retention["splits"]["OOD"]["delta_pp"] == -100.0
    assert retention["splits"]["ID"]["delta_pp"] == 0.0
    assert retention["warning"].startswith("Retention OOD dropped 100.00 pp")
    assert set(retention["missing_tasks"]) == {"BC4", "BC5", "PA4", "UB3"}
    assert set(result["per_task"]) == {BC1, BC3, BC6, LB1}
    md = ev.report_markdown(result, "70k", "R1")
    assert "**Student PASSES** (pooled BC1+BC3+BC6: pass)" in md and "**Warning:** Retention OOD" in md
    assert "Fisher" not in md
    flat = ev.criteria_report(baseline, merge(rows(BC1, 5), rows(BC3, 10), rows(BC6, 10), rows(LB1, 30)))
    assert not flat["pooled"]["pass"] and not flat["student_pass"]
    assert "**Student FAILS**" in ev.report_markdown(flat)


def test_report_fails_on_a_hard_stratum_and_on_a_flat_pool():
    baseline = merge(rows(BC1, 5), rows(BC6, 10), rows(BC2, 0))
    candidate = merge(rows(BC1, 13), rows(BC6, 18), rows(BC2, 5))
    result = ev.criteria_report(baseline, candidate, FIRST_PILOT)
    assert result["pooled"]["pass"] and not result["hard"]["pass"] and not result["student_pass"]
    flat = ev.criteria_report(baseline, merge(rows(BC1, 5), rows(BC6, 10), rows(BC2, 9)), FIRST_PILOT)
    assert not flat["pooled"]["pass"] and flat["hard"]["pass"] and not flat["student_pass"]
    assert flat["retention"]["warning"] is None and flat["retention"]["splits"] == {}
    assert "**Student FAILS**" in ev.report_markdown(flat)
    passing = ev.criteria_report(baseline, merge(rows(BC1, 13), rows(BC6, 18), rows(BC2, 6)), FIRST_PILOT)
    assert passing["student_pass"] and passing["hard"]["fisher_p_two_sided"] == pytest.approx(0.0237207, abs=1e-6)
    assert "BC2: 6 successes (>= 6 required)" in ev.report_markdown(passing)
    lenient = ev.criteria_report(baseline, candidate, dataclasses.replace(FIRST_PILOT, min_hard_successes=5))
    assert lenient["student_pass"]


def test_a_pooled_or_hard_task_in_neither_run_fails_its_rule():
    # Both runs hold BC1 only: a clear BC1 gain must not pass the pooled BC1 + BC3 + BC6 rule on a third of its tasks.
    result = ev.criteria_report(rows(BC1, 5), rows(BC1, 25))
    pooled = result["pooled"]
    assert pooled["n"] == 30 and pooled["ci_pp"][0] > 0
    assert pooled["missing_tasks"] == ["BC3", "BC6"] and not pooled["pass"] and not result["student_pass"]
    md = ev.report_markdown(result)
    assert "**Student FAILS** (pooled BC1+BC3+BC6: fail, BC3+BC6 missing)" in md
    assert "- Pooled: no episodes of BC3, BC6 in either run, so the rule fails." in md
    full = ev.criteria_report(
        merge(rows(BC1, 5), rows(BC3, 10), rows(BC6, 10)), merge(rows(BC1, 25), rows(BC3, 25), rows(BC6, 25))
    )
    assert full["pooled"]["missing_tasks"] == [] and full["student_pass"]
    assert "missing" not in ev.report_markdown(full).split("## Per task")[0]
    # A hard stratum task in neither run fails the stratum, even when the present ones reach the count.
    two = dataclasses.replace(FIRST_PILOT, hard_tasks=(BC2, BC3))
    r = ev.criteria_report(
        merge(rows(BC1, 5), rows(BC6, 10), rows(BC2, 0)), merge(rows(BC1, 13), rows(BC6, 18), rows(BC2, 6)), two
    )
    assert r["pooled"]["pass"] and r["hard"]["candidate_successes"] == 6
    assert r["hard"]["missing_tasks"] == ["BC3"] and not r["hard"]["pass"] and not r["student_pass"]
    assert "BC2+BC3: fail, BC3 missing)" in ev.report_markdown(r)


def test_unpaired_runs_are_rejected(tmp_path):
    baseline = merge(rows(BC1, 5), rows(BC3, 10), rows(BC6, 10))
    with pytest.raises(ValueError, match="unpaired"):
        ev.criteria_report(baseline, merge(rows(BC1, 5, n=29), rows(BC3, 10), rows(BC6, 10)))
    candidate = merge(rows(BC1, 5), rows(BC3, 10), rows(BC6, 10))
    key = next(iter(candidate))
    baseline[key] = dict(baseline[key], policy_seed=1)
    candidate[key] = dict(candidate[key], policy_seed=2)
    with pytest.raises(ValueError, match="policy_seed differs"):
        ev.criteria_report(baseline, candidate)
    path = tmp_path / "dup.jsonl"
    row = json.dumps(dict(task_id=BC1, scene_idx=0, suite="nominal", official_success=True))
    path.write_text(row + "\n" + row + "\n")
    with pytest.raises(ValueError, match="appears twice"):
        ev.load_rows(path)


def test_report_cli(tmp_path, capsys):
    for name, parts in (("base", (rows(BC1, 5), rows(BC3, 10), rows(BC6, 10))), ("cand", (rows(BC1, 13),))):
        ev.write_rows(tmp_path / f"{name}.jsonl", merge(*parts).values())
    ev.write_rows(tmp_path / "cand2.jsonl", merge(rows(BC3, 18), rows(BC6, 18)).values())
    ev.main(
        ["report", "--baseline", f"70k={tmp_path / 'base.jsonl'}", "--candidate", str(tmp_path / "cand.jsonl")]
        + ["--candidate", str(tmp_path / "cand2.jsonl"), "--out-json", str(tmp_path / "r.json")]
        + ["--out-md", str(tmp_path / "r.md")]
    )
    result = json.loads((tmp_path / "r.json").read_text())
    assert result["student_pass"] and result["candidate"]["label"] == "cand" and len(result["candidate"]["files"]) == 2
    assert "**Student PASSES**" in capsys.readouterr().out


# --- runner -----------------------------------------------------------------------------------------------------------


class FakeEnv:
    def __init__(self, job):
        self.job = job
        self.closed = False

    def close(self):
        self.closed = True


class FakeJudge:
    def __init__(self, env):
        self.env = env
        self.stop = None

    def summary(self):
        ok = self.stop == "success"
        return dict(official_success=ok, official_stop=self.stop, official_score=float(ok), official_max=1.0)


def fake_rollout(env, judge, policy, *, ep_seed, max_ticks=None):
    judge.stop = "success" if env.job["scene_idx"] % 2 == 0 else "timeout"
    return dict(ticks=max_ticks or 100)


def test_runner_shards_resume_and_merge(tmp_path):
    jobs = list(manifest.eval_jobs([BC1], seeds_per_scene=2))
    assert len(jobs) == 60 and len({ev.pair_key(j) for j in jobs}) == 60
    out = tmp_path / "eval"
    (out / "shards").mkdir(parents=True)
    envs = []

    def env_factory(job):
        envs.append(FakeEnv(job))
        return envs[-1]

    kwargs = dict(policy=None, identity="fake", env_factory=env_factory, judge_factory=FakeJudge, log=str)
    for i in range(2):
        ev.run_shard(jobs[i::2][:10], out / f"shards/shard_{i:02d}.jsonl", rollout=fake_rollout, max_ticks=7, **kwargs)
    assert len(envs) == 20 and all(e.closed for e in envs)
    done = ev.run_shard(jobs[0::2], out / "shards/shard_00.jsonl", rollout=fake_rollout, **kwargs)
    assert len(envs) == 40 and len(done) == 30
    row = done[ev.pair_key(jobs[0])]
    assert (row["ep_seed"], row["policy"], row["ticks"], row["official_success"]) == (
        jobs[0]["policy_seed"],
        "fake",
        7,
        True,
    )
    assert row["rep"] == 0 and row["fall_official"] is False
    with pytest.raises(ValueError, match="shard 1"):
        ev.merge_shards(jobs, out, 2)
    ev.run_shard(jobs[1::2], out / "shards/shard_01.jsonl", rollout=fake_rollout, **kwargs)
    merged = ev.load_rows(ev.merge_shards(jobs, out, 2))
    assert list(merged) == [ev.pair_key(j) for j in jobs]
    with pytest.raises(ValueError, match="was run by"):
        ev.run_shard(jobs[0::2], out / "shards/shard_00.jsonl", rollout=fake_rollout, **dict(kwargs, identity="other"))
    with pytest.raises(ValueError, match="outside this shard"):
        ev.run_shard(jobs[1::2], out / "shards/shard_00.jsonl", rollout=fake_rollout, **kwargs)


def test_the_student_cadence_is_recorded_and_never_mixed(tmp_path):
    jobs = list(manifest.eval_jobs([BC1], seeds_per_scene=1))[:4]
    out = tmp_path / "eval"
    (out / "shards").mkdir(parents=True)
    kwargs = dict(policy=None, identity="fake", env_factory=FakeEnv, judge_factory=FakeJudge, log=str)
    shard0 = out / "shards/shard_00.jsonl"
    done = ev.run_shard(jobs[0::2], shard0, rollout=fake_rollout, exec_steps=30, **kwargs)
    assert {r["exec_steps"] for r in done.values()} == {30}
    with pytest.raises(ValueError, match="ran at exec_steps 30, not 10"):
        ev.run_shard(jobs[0::2], shard0, rollout=fake_rollout, exec_steps=10, **kwargs)
    ev.run_shard(jobs[1::2], out / "shards/shard_01.jsonl", rollout=fake_rollout, exec_steps=10, **kwargs)
    with pytest.raises(ValueError, match="more than one policy or cadence"):
        ev.merge_shards(jobs, out, 2)
    # the report pairs one cadence with the same one; rows without the field (the cluster's) ran at 10
    legacy = merge(rows(BC1, 5), rows(BC3, 10), rows(BC6, 10))
    at = lambda r, n: {k: dict(v, exec_steps=n) for k, v in r.items()}  # noqa: E731
    assert ev.criteria_report(legacy, at(legacy, 10))["exec_steps"] == 10
    with pytest.raises(ValueError, match="baseline ran at exec_steps 10, the candidate at 30"):
        ev.criteria_report(legacy, at(legacy, 30))
    mixed = at(legacy, 30)
    first = next(iter(mixed))
    mixed[first] = dict(mixed[first], exec_steps=10)
    with pytest.raises(ValueError, match="candidate: rows of more than one cadence"):
        ev.criteria_report(at(legacy, 30), mixed)
    assert "one policy query every 30 ticks" in ev.report_markdown(ev.criteria_report(at(legacy, 30), at(legacy, 30)))


def test_runner_cli_rejects_bad_arguments(tmp_path):
    with pytest.raises(SystemExit):
        ev.main(["run", "--out-dir", str(tmp_path), "--shard", "2/2"])
    with pytest.raises(SystemExit):
        ev.main(["run", "--out-dir", str(tmp_path), "--seeds-per-scene", "0"])
    assert ev.parse_shard("1/4") == (1, 4)


@pytest.mark.skipif(not os.environ.get("LOCOMAN_CLUSTER_EVAL_DIR"), reason="LOCOMAN_CLUSTER_EVAL_DIR not set")
def test_cluster_files_reproduce_the_known_numbers():
    root = Path(os.environ["LOCOMAN_CLUSTER_EVAL_DIR"])
    baseline = ev.load_rows(root / "locoman_70k_eval_official_1080.jsonl")
    candidate = ev.load_rows(root / "locoman_70k_step4c_clean_eval_1080.jsonl")
    result = ev.criteria_report(baseline, candidate, FIRST_PILOT)  # the numbers known under the first pilot's rules
    pooled, hard, splits = result["pooled"], result["hard"], result["retention"]["splits"]
    assert (pooled["n"], pooled["baseline_successes"], pooled["candidate_successes"]) == (60, 34, 32)
    assert pooled["ci_pp"] == [-13.33, 6.67] and not pooled["pass"]
    assert (hard["baseline_successes"], hard["candidate_successes"], hard["fisher_p_two_sided"]) == (0, 0, 1.0)
    assert (splits["OOD"]["n"], splits["OOD"]["baseline_successes"], splits["OOD"]["candidate_successes"]) == (
        60,
        38,
        34,
    )
    assert result["retention"]["warning"] is None and not result["student_pass"]
    assert len(result["per_task"]) == 36
