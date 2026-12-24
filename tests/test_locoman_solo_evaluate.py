"""The solo mode's student evaluation (`locomani.locoman.solo.evaluate`): the row's extra fields, the report under the
strict judge with the official verdict and the failure classes beside it, and its command line. Doubles only."""

import json

import pytest

from locomani.locoman import evaluate as ev
from locomani.locoman import manifest
from locomani.locoman.solo import evaluate as sev
from locomani.locoman.solo.failure import CLASSES

BC1, BC3, BC6 = manifest.PILOT_TASKS
LB1 = "Lower-Body-Control/task1"


def rows(task, strict, n=30, official=None, classes=("never_lifted",), judge="placed"):
    """n strict rows of a task in the eval layout (20 nominal, 10 perturbed): the first `strict` succeed under the strict
    judge, the first `official` (default: the same) under the official one; failures take `classes` in turn."""
    official = strict if official is None else official
    out = {}
    for i in range(n):
        suite, scene = ("nominal", i) if i < 20 else ("perturbed", i - 20)
        ok = i < strict
        row = dict(task_id=task, scene_idx=scene, suite=suite, rep=0, official_success=ok, strict_success=ok,
                   official_task_success=i < official, official_done=i < official, judge=judge,
                   failure_class="student_ok" if ok else classes[(i - strict) % len(classes)])  # fmt: skip
        out[ev.pair_key(row)] = row
    return out


def merge(*parts):
    out = {}
    for part in parts:
        out.update(part)
    return out


BASE = merge(rows(BC1, 5, official=9, classes=("never_lifted", "not_placed")), rows(BC3, 2), rows(BC6, 10, official=12))
GOOD = merge(rows(BC1, 14, official=16, classes=("dropped",)), rows(BC3, 9), rows(BC6, 18, official=18))


class Judge:
    def __init__(self, stop, done=None):
        self.stop = stop
        if done is not None:
            self.official_done = done


def test_row_extra_writes_both_verdicts_and_the_class():
    rec = {"class": "not_placed", "official_tick": 400}
    x = sev.row_extra(None, Judge("timeout", done=True), dict(ticks=900, failure=rec))
    assert x == dict(strict_success=False, official_task_success=True, failure_class="not_placed", failure=rec)
    win = sev.row_extra(None, Judge("success", done=True), dict(failure={"class": "student_ok"}))
    assert win["strict_success"] and win["official_task_success"] and win["failure_class"] == "student_ok"
    plain = sev.row_extra(None, Judge("success"), None)  # a judge without the official flag, a result without a record
    assert plain == dict(strict_success=True, official_task_success=True, failure_class="unknown", failure={})
    assert sev.row_extra(None, Judge("robot_fell"), {})["official_task_success"] is False


class FakeEnv:
    def __init__(self, job):
        self.job = job

    def close(self):
        self.closed = True


class FakeJudge:
    def __init__(self, env):
        self.stop, self.official_done = None, env.job["scene_idx"] % 3 == 0

    def summary(self):
        return dict(official_success=self.stop == "success", official_stop=self.stop, judge="placed",
                    official_done=self.official_done, placed_ticks=0, placed_checks=[])  # fmt: skip


def fake_rollout(env, judge, policy, *, ep_seed, max_ticks=None):
    ok = env.job["scene_idx"] % 6 == 0
    judge.stop = "success" if ok else "timeout"
    return dict(ticks=100, failure={"class": "student_ok" if ok else "not_at_target"})


def test_the_shard_runner_adds_the_fields_only_when_asked(tmp_path):
    jobs = list(manifest.eval_jobs([BC1], seeds_per_scene=1))[:8]
    kw = dict(policy=None, identity="fake", env_factory=FakeEnv, judge_factory=FakeJudge, rollout=fake_rollout, log=str)
    plain = ev.run_shard(jobs, tmp_path / "plain.jsonl", **kw)
    strict = ev.run_shard(jobs, tmp_path / "strict.jsonl", row_extra=sev.row_extra, **kw)
    added = {"strict_success", "official_task_success", "failure_class", "failure"}
    for key, row in strict.items():
        assert set(row) - set(plain[key]) == added
        assert {k: v for k, v in row.items() if k not in added and k != "wall_s"} == {
            k: v for k, v in plain[key].items() if k != "wall_s"
        }
        assert row["strict_success"] == row["official_success"] and row["official_task_success"] == row["official_done"]
    assert [r["failure_class"] for r in strict.values()][:3] == ["student_ok", "not_at_target", "not_at_target"]
    again = ev.load_rows(tmp_path / "strict.jsonl")  # the fields survive the file, and a resume runs nothing again
    assert again == json.loads(json.dumps({str(k): v for k, v in strict.items()})) or list(again) == list(strict)
    assert ev.run_shard(jobs, tmp_path / "strict.jsonl", row_extra=sev.row_extra, **dict(kw, env_factory=None)) == again


def test_the_pass_is_the_pooled_strict_interval_and_the_official_tables_only_report():
    r = sev.solo_report(BASE, GOOD)
    assert r["mode"] == "solo" and r["judge"] == "placed" and r["student_pass"] and r["first"] is None
    p = r["strict"]["pooled"]
    assert (p["n"], p["baseline_successes"], p["candidate_successes"]) == (90, 17, 41) and p["ci_pp"][0] > 0
    assert p["tasks"] == ["BC1", "BC3", "BC6"] and set(r["strict"]["per_task"]) == {BC1, BC3, BC6}
    o = r["official"]["pooled"]
    assert (o["baseline_successes"], o["candidate_successes"]) == (23, 43)
    assert r["retention"] is None and r["bootstrap"]["draws"] == 10000
    # the official verdict alone does not pass: the same strict rows on both sides, a clear official gain
    flat = sev.solo_report(
        BASE, merge(rows(BC1, 5, official=25), rows(BC3, 2, official=20), rows(BC6, 10, official=28))
    )
    assert not flat["student_pass"] and flat["official"]["pooled"]["ci_pp"][0] > 0
    worse = sev.solo_report(GOOD, BASE)
    assert not worse["student_pass"] and worse["strict"]["pooled"]["delta_pp"] < 0
    partial = sev.solo_report(rows(BC1, 5), rows(BC1, 25))  # a task missing on both sides fails the pooled rule
    assert not partial["student_pass"] and partial["strict"]["pooled"]["missing_tasks"] == ["BC3", "BC6"]


def test_rows_of_another_judge_are_refused():
    official = merge(rows(BC1, 5, judge=None), rows(BC3, 2), rows(BC6, 10))
    with pytest.raises(ValueError, match="baseline: 30 of 90 episodes were not judged by the strict judge"):
        sev.solo_report(official, GOOD)
    with pytest.raises(ValueError, match="candidate"):
        sev.solo_report(GOOD, official)
    with pytest.raises(ValueError, match="baseline"):
        sev.solo_report(BASE, GOOD, first=official)
    sev.solo_report(merge(BASE, rows(LB1, 3, judge=None)), GOOD)  # tasks outside the pilot set are not read


def test_the_failure_classes_are_counted_per_side_and_task():
    r = sev.solo_report(BASE, GOOD)
    b, c = r["classes"]["baseline"], r["classes"]["candidate"]
    assert (b["pooled"]["n"], b["pooled"]["failed"], c["pooled"]["failed"]) == (90, 73, 49)
    assert b["per_task"]["BC1"]["classes"]["never_lifted"] == 13 and b["per_task"]["BC1"]["classes"]["not_placed"] == 12
    assert c["per_task"]["BC1"]["classes"] == {**dict.fromkeys(CLASSES, 0), "dropped": 16}
    assert r["classes"]["change"]["dropped"] == 16 and r["classes"]["change"]["not_placed"] == -12
    assert sum(r["classes"]["change"].values()) == 49 - 73 and list(b["pooled"]["classes"]) == list(CLASSES)
    odd = {
        k: dict(v, failure_class="student_ok" if i % 2 else None) for i, (k, v) in enumerate(rows(BC1, 0, n=4).items())
    }
    assert sev.class_counts(odd.values()) == dict(n=4, failed=4, classes={**dict.fromkeys(CLASSES, 0), "unknown": 4})
    view = sev.official_view(rows(BC1, 5, official=9))
    assert sum(v["official_success"] for v in view.values()) == 9
    legacy = {
        k: {x: y for x, y in v.items() if x != "official_task_success"} for k, v in rows(BC1, 5, official=9).items()
    }
    assert sum(v["official_success"] for v in sev.official_view(legacy).values()) == 9  # falls back on official_done


def test_the_first_student_and_the_retention_tasks_only_report():
    first = merge(rows(BC1, 1), rows(BC3, 0), rows(BC6, 3))
    keep = {**rows(LB1, 30, judge=None)}
    lost = {**rows(LB1, 20, judge=None)}
    r = sev.solo_report(GOOD, BASE, first=first, retention=(keep, lost))
    assert not r["student_pass"] and r["first"]["student_pass"]  # worse than the round before, better than the first
    assert r["first"]["strict"]["pooled"]["baseline_successes"] == 4 and "classes" in r["first"]
    assert r["retention"]["tasks"] == ["LB1"] and r["retention"]["splits"]["OOD"]["delta_pp"] == -100.0
    assert r["retention"]["warning"].startswith("Retention OOD dropped")
    md = sev.report_markdown(r, "S1", "S2", "70k")
    assert (
        "# Solo student report: S2 vs S1" in md and "**S2 vs S1: FAIL (strict, pooled BC1+BC3+BC6: 41 -> 17 of 90" in md
    )
    assert "## S2 vs 70k, the first student (report only)" in md and "S2 vs 70k: PASS" in md
    assert "### Strict (the box placed and at rest for a second)" in md and "### Official (LocoMan's own check" in md
    assert (
        "### pooled: S1 failed 49 of 90, S2 failed 73 of 90" in md and "| dropped | 16 | 17.8 | 0 | 0.0 | -16 |" in md
    )
    assert "## Retention (official judge, report only)" in md and "**Warning:** Retention OOD" in md
    assert "unknown" not in md  # a class nobody has is not listed
    line = sev.class_line(r["classes"], "S1", "S2")
    assert line.startswith("failure classes (S1 -> S2, of 90 and 90 episodes): ") and "dropped 16 -> 0" in line
    short = sev.report_markdown(sev.solo_report(BASE, GOOD), "70k", "S1")
    assert "the first student" not in short and "Retention" not in short and "70k: PASS" in short


def test_the_report_command_says_pass_or_fail_and_exits_zero(tmp_path, capsys):
    files = {}
    for name, data in (("base", BASE), ("good", GOOD), ("first", merge(rows(BC1, 1), rows(BC3, 0), rows(BC6, 3))),
                       ("keep", rows(LB1, 30, judge=None)), ("lost", rows(LB1, 20, judge=None)),
                       ("official", merge(rows(BC1, 5, judge=None), rows(BC3, 2), rows(BC6, 10)))):  # fmt: skip
        files[name] = tmp_path / f"{name}.jsonl"
        ev.write_rows(files[name], data.values())
    out = ["--out-json", str(tmp_path / "r.json"), "--out-md", str(tmp_path / "r.md")]
    assert sev.main(["report", "--baseline", f"70k={files['base']}", "--candidate", f"S1={files['good']}", *out]) == 0
    text = capsys.readouterr().out
    assert (
        "S1 vs 70k: PASS (strict, pooled BC1+BC3+BC6: 17 -> 41 of 90" in text and "failure classes (70k -> S1" in text
    )
    saved = json.loads((tmp_path / "r.json").read_text())
    assert saved["student_pass"] and saved["baseline"]["label"] == "70k" and saved["candidate"]["label"] == "S1"
    assert (tmp_path / "r.md").read_text().startswith("# Solo student report: S1 vs 70k")
    argv = ["report", "--baseline", f"S1={files['good']}", "--candidate", f"S2={files['base']}",
            "--first", f"70k={files['first']}", "--retention-baseline", f"70k={files['keep']}",
            "--retention-candidate", f"S2={files['lost']}", *out]  # fmt: skip
    assert sev.main(argv) == 0  # a failing student is a report, not an error
    text = capsys.readouterr().out
    assert "S2 vs S1: FAIL" in text and "S2 vs 70k: PASS" in text and "[report only]" in text
    assert "retention warning: Retention OOD dropped" in text
    saved = json.loads((tmp_path / "r.json").read_text())
    assert not saved["student_pass"] and saved["first"]["label"] == "70k" and saved["retention"]["warning"]
    with pytest.raises(SystemExit):
        sev.main(["report", "--baseline", str(files["base"]), "--candidate", str(files["good"]),
                  "--retention-baseline", str(files["keep"]), *out])  # fmt: skip
    with pytest.raises(ValueError, match="not judged by the strict judge"):
        sev.main(["report", "--baseline", str(files["official"]), "--candidate", str(files["good"]), *out])


def test_the_runner_judges_strictly_and_merges_like_the_handback_evaluation(tmp_path, monkeypatch):
    seen = {}

    def run_shard(jobs, path, **kw):
        seen.update(kw, jobs=jobs, path=path)

    monkeypatch.setattr(sev.E, "run_shard", run_shard)
    monkeypatch.setattr(sev.E, "open_policy", lambda policy, cfg: ("policy", "fake-id"))
    out = tmp_path / "eval"
    assert sev.main(["run", "--out-dir", str(out), "--shard", "1/4", "--policy", "fake", "--max-ticks", "20"]) == 0
    assert seen["judge_factory"] is sev.strict_judge and seen["rollout"] is sev.tracked_rollout
    assert seen["row_extra"] is sev.row_extra and seen["identity"] == "fake-id" and seen["max_ticks"] == 20
    assert seen["path"] == out / "shards" / "shard_01.jsonl" and len(seen["jobs"]) == 45  # 180 pilot episodes in four
    assert {j["task_id"] for j in seen["jobs"]} == {BC1, BC3, BC6}
    monkeypatch.undo()
    jobs = sev.E.eval_jobs("pilot", None, 2)
    kw = dict(policy=None, identity="fake", env_factory=FakeEnv, judge_factory=FakeJudge, rollout=fake_rollout, log=str)
    for i in range(3):
        ev.run_shard(jobs[i::4], out / "shards" / f"shard_{i:02d}.jsonl", row_extra=sev.row_extra, **kw)
    with pytest.raises(FileNotFoundError):  # the fourth shard has not run
        sev.main(["merge", "--out-dir", str(out), "--num-shards", "4"])
    ev.run_shard(jobs[3::4], out / "shards" / "shard_03.jsonl", row_extra=sev.row_extra, **kw)
    assert sev.main(["merge", "--out-dir", str(out), "--num-shards", "4"]) == 0
    merged = ev.load_rows(out / "all_eval_results.jsonl")
    assert len(merged) == 180 and all("failure_class" in r and r["judge"] == "placed" for r in merged.values())
    assert sev.solo_report(merged, merged)["strict"]["pooled"]["n"] == 180
