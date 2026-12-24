"""Student evaluation of the solo mode: the official evaluation scenes under the strict judge, both verdicts in one run.

The jobs, the shards, the merge, the pairing and the bootstrap are the handback mode's (`locomani.locoman.evaluate`).
What this module changes:

run     the episode judge is PlacedJudge (the task's own check, then the object placed and at rest for a second) and a
        FailureTracker watches the episode. A row's `official_success` is the judge's success, so in these rows it is
        the STRICT verdict (written once more as `strict_success`); `official_task_success` is what the official judge
        would have said (the task's own check was seen: PlacedJudge.official_done); `failure_class` and `failure` are
        failure.py's class and record (`student_ok` on a success).
merge   the handback evaluation's merge (the same file layout).
report  a candidate against a baseline (the student of the round before; in round 1 the first student, 70k), both
        judged "placed" (other rows are refused):
        - the pass: the pooled BC1 + BC3 + BC6 paired bootstrap of the STRICT success (10,000 draws, seed 20261214)
          has a 95 % interval whose lower bound is > 0; then the strict table per task;
        - the same tables under the official verdict, report only;
        - the failure classes of both sides: counts and shares of all episodes, pooled and per task, and the change;
        - `--first`: the same tables against the first student, report only (from round 2 on);
        - `--retention-baseline` / `--retention-candidate`: the retention tasks under the official judge (rows of
          `python -m locomani.locoman.evaluate run --task-set retention`), report only: for the final student.
        The report says pass or fail and never stops anything: its exit code is 0 either way.

    python -m locomani.locoman.solo.evaluate run --out-dir OUT --shard 0/4 --policy tcp://127.0.0.1:5555
    python -m locomani.locoman.solo.evaluate merge --out-dir OUT --num-shards 4
    python -m locomani.locoman.solo.evaluate report --baseline 70k=A.jsonl --candidate S1=B.jsonl \
        --out-json report.json --out-md report.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from locomani.locoman import evaluate as E
from locomani.locoman.solo.failure import CLASSES, STUDENT_OK, FailureTracker

JUDGE = "placed"
UNKNOWN = "unknown"


# --- runner -----------------------------------------------------------------------------------------------------------


def strict_judge(env):
    """PlacedJudge on the env after its reset."""
    from locomani.locoman.judge import make_judge

    return make_judge(env, JUDGE)


def tracked_rollout(env, judge, policy, *, ep_seed, max_ticks=None):
    """The student's rollout with a FailureTracker as its monitor; the result carries the tracker's record."""
    from locomani.locoman.rollout import run_student

    tracker = FailureTracker(env)
    result = run_student(env, judge, policy, ep_seed=ep_seed, max_ticks=max_ticks, record=False, monitor=tracker)
    result["failure"] = tracker.record(env)
    return result


def row_extra(env, judge, result) -> dict:
    """The fields this evaluation adds to a row (module doc)."""
    rec = dict(result.get("failure") or {}) if isinstance(result, dict) else {}
    done = getattr(judge, "official_done", None)
    success = judge.stop == "success"
    return dict(
        strict_success=bool(success),
        official_task_success=bool(success if done is None else done),
        failure_class=str(rec.get("class") or UNKNOWN),
        failure=rec,
    )


# --- report -----------------------------------------------------------------------------------------------------------


def only_tasks(rows: dict, tasks) -> dict:
    tasks = set(tasks)
    return {k: r for k, r in rows.items() if k[0] in tasks}


def check_strict(rows: dict, label: str) -> None:
    """Refuse rows that the strict judge did not judge."""
    bad = [k for k, r in rows.items() if r.get("judge") != JUDGE]
    if bad:
        raise ValueError(
            f"{label}: {len(bad)} of {len(rows)} episodes were not judged by the strict judge (first: {bad[0]}); "
            "run them with python -m locomani.locoman.solo.evaluate run"
        )


def official_view(rows: dict) -> dict:
    """The rows with `official_success` set to the official verdict (the task's own check was seen)."""
    return {
        k: dict(r, official_success=bool(r.get("official_task_success", r.get("official_done", False))))
        for k, r in rows.items()
    }


def class_counts(rows) -> dict:
    """{n, failed, classes {class: n}} of rows: the strict failures by `failure_class` (CLASSES, then "unknown")."""
    rows = list(rows)
    out = dict.fromkeys(CLASSES, 0)
    failed = [r for r in rows if not r.get("official_success")]
    for r in failed:
        c = r.get("failure_class")
        c = c if c in CLASSES else UNKNOWN  # a failed row classed student_ok, or without a class
        out[c] = out.get(c, 0) + 1
    return dict(n=len(rows), failed=len(failed), classes=out)


def class_table(rows: dict, tasks) -> dict:
    """The failure classes of a run: pooled over `tasks` and per task (by short name)."""
    return dict(
        pooled=class_counts(r for k, r in rows.items() if k[0] in set(tasks)),
        per_task={E.short_name(t): class_counts(r for k, r in rows.items() if k[0] == t) for t in tasks},
    )


def class_change(base: dict, cand: dict) -> dict:
    """{class: candidate count - baseline count} of two `class_counts`."""
    names = list(dict.fromkeys([*base["classes"], *cand["classes"]]))
    return {c: int(cand["classes"].get(c, 0)) - int(base["classes"].get(c, 0)) for c in names}


def _tables(baseline: dict, candidate: dict, criteria: E.Criteria) -> dict:
    """The strict and the official tables (pooled, per task) of candidate against baseline, and the classes."""
    tasks = criteria.pooled_tasks
    b, c = only_tasks(baseline, tasks), only_tasks(candidate, tasks)
    check_strict(b, "baseline")
    check_strict(c, "candidate")
    strict = E.criteria_report(b, c, criteria)
    official = E.criteria_report(official_view(b), official_view(c), criteria)
    classes = dict(baseline=class_table(b, tasks), candidate=class_table(c, tasks))
    classes["change"] = class_change(classes["baseline"]["pooled"], classes["candidate"]["pooled"])
    return dict(
        bootstrap=strict["bootstrap"],
        exec_steps=strict["exec_steps"],
        student_pass=bool(strict["pooled"]["pass"]),
        strict=dict(pooled=strict["pooled"], per_task=strict["per_task"]),
        official=dict(pooled=official["pooled"], per_task=official["per_task"]),
        classes=classes,
    )


def solo_report(baseline: dict, candidate: dict, criteria: E.Criteria | None = None, *, first: dict | None = None,
                retention: tuple[dict, dict] | None = None) -> dict:  # fmt: skip
    """The solo verdict of `candidate` against `baseline` (`load_rows` dicts; module doc). `first`: the first
    student's rows, for the report-only tables against it; `retention`: (baseline rows, candidate rows) of the
    retention tasks under the official judge."""
    criteria = criteria or E.Criteria()
    out = dict(mode="solo", judge=JUDGE, **_tables(baseline, candidate, criteria), first=None, retention=None)
    if first is not None:
        t = _tables(first, candidate, criteria)
        out["first"] = dict(student_pass=t["student_pass"], strict=t["strict"], official=t["official"],
                            classes=t["classes"])  # fmt: skip
    if retention is not None:
        out["retention"] = E.criteria_report(retention[0], retention[1], criteria)["retention"]
    return out


def _class_lines(classes: dict, base_label: str, cand_label: str) -> list[str]:
    lines = []
    for name, b, c in [("pooled", classes["baseline"]["pooled"], classes["candidate"]["pooled"])] + [
        (t, classes["baseline"]["per_task"][t], classes["candidate"]["per_task"][t])
        for t in classes["baseline"]["per_task"]
    ]:
        lines += [
            f"### {name}: {base_label} failed {b['failed']} of {b['n']}, {cand_label} failed {c['failed']} of {c['n']}",
            "",
            f"| class | {base_label} n | {base_label} % | {cand_label} n | {cand_label} % | change |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for cls, delta in class_change(b, c).items():
            bn, cn = b["classes"].get(cls, 0), c["classes"].get(cls, 0)
            if cls == UNKNOWN and not bn and not cn:
                continue
            lines.append(f"| {cls} | {bn} | {_pct(bn, b['n'])} | {cn} | {_pct(cn, c['n'])} | {delta:+d} |")
        lines.append("")
    return lines


def _pct(n: int, total: int) -> str:
    return f"{100 * n / total:.1f}" if total else "-"


def _verdict_tables(t: dict) -> list[str]:
    strict, official = t["strict"], t["official"]
    return [
        "### Strict (the box placed and at rest for a second)",
        "",
        E.HEADER,
        E._row(" + ".join(strict["pooled"]["tasks"]) + " pooled", strict["pooled"]),
        *(E._row(row["short"], row) for row in strict["per_task"].values()),
        "",
        "### Official (LocoMan's own check; report only)",
        "",
        E.HEADER,
        E._row(" + ".join(official["pooled"]["tasks"]) + " pooled", official["pooled"]),
        *(E._row(row["short"], row) for row in official["per_task"].values()),
        "",
    ]


def pass_line(result: dict, base_label: str, cand_label: str) -> str:
    """One line: the verdict and the numbers it rests on."""
    p = result["strict"]["pooled"]
    missing = p.get("missing_tasks")
    return (
        f"{cand_label} vs {base_label}: {'PASS' if result['student_pass'] else 'FAIL'} (strict, pooled "
        f"{'+'.join(p['tasks'])}: {p['baseline_successes']} -> {p['candidate_successes']} of {p['n']}, "
        f"delta {p['delta_pp'] if p['n'] else '-'} pp, 95% CI {E._ci(p['ci_pp'])}; the lower bound must be > 0"
        + (f"; no episodes of {', '.join(missing)}" if missing else "")
        + ")"
    )


def class_line(classes: dict, base_label: str, cand_label: str) -> str:
    """One line: the pooled failure classes of both sides."""
    b, c = classes["baseline"]["pooled"], classes["candidate"]["pooled"]
    parts = [
        f"{cls} {b['classes'].get(cls, 0)} -> {c['classes'].get(cls, 0)}"
        for cls in class_change(b, c)
        if cls != UNKNOWN or b["classes"].get(cls) or c["classes"].get(cls)
    ]
    return f"failure classes ({base_label} -> {cand_label}, of {b['n']} and {c['n']} episodes): " + ", ".join(parts)


def report_markdown(result: dict, base_label: str = "baseline", cand_label: str = "candidate",
                    first_label: str = "70k") -> str:  # fmt: skip
    b = result["bootstrap"]
    lines = [
        f"# Solo student report: {cand_label} vs {base_label}",
        "",
        "Judge: the strict one (PlacedJudge) on the official evaluation scenes; the official verdict is read from the "
        "same episodes.",
        f"Paired by task, scene, suite and repetition. Intervals: {b['draws']} paired bootstrap draws, seed {b['seed']}.",
        f"Student cadence: one policy query every {result['exec_steps']} ticks on both sides.",
        "",
        f"**{pass_line(result, base_label, cand_label)}**",
        "",
        f"## {cand_label} vs {base_label} (the pass)",
        "",
        *_verdict_tables(result),
        "## Failure classes (strict failures; shares of all episodes)",
        "",
        *_class_lines(result["classes"], base_label, cand_label),
    ]
    if result.get("first"):
        f = result["first"]
        lines += [
            f"## {cand_label} vs {first_label}, the first student (report only)",
            "",
            pass_line(f, first_label, cand_label),
            "",
            *_verdict_tables(f),
            *_class_lines(f["classes"], first_label, cand_label),
        ]
    ret = result.get("retention")
    if ret is not None:
        lines += ["## Retention (official judge, report only)", ""]
        if ret["splits"]:
            lines += [
                f"Tasks: {', '.join(ret['tasks'])}. ID = nominal scenes 00-09, OOD = perturbed suite.",
                "",
                E.HEADER,
                *(E._row(split, row) for split, row in ret["splits"].items()),
                "",
                f"**Warning:** {ret['warning']}" if ret["warning"] else "No retention warning.",
            ]
        else:
            lines.append("No retention tasks in both runs.")
        if ret.get("missing_tasks"):
            lines.append(f"Missing retention tasks: {', '.join(ret['missing_tasks'])}.")
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


# --- command line -----------------------------------------------------------------------------------------------------


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("run", "merge"):
        s = sub.add_parser(name)
        s.add_argument("--out-dir", type=Path, required=True)
        s.add_argument("--tasks", nargs="+", help="explicit task ids instead of the pilot set (BC1, BC3, BC6)")
        s.add_argument("--seeds-per-scene", type=int, default=2)
        if name == "run":
            s.add_argument("--shard", type=E.parse_shard, default=(0, 1), metavar="I/N")
            s.add_argument("--policy", type=E.policy_arg, default="gr00t", help="gr00t, fake or a serve endpoint")
            s.add_argument("--max-ticks", type=int, help="cut episodes short (smoke runs)")
            s.add_argument("--locoman-config", type=Path)
            s.add_argument("--locoman-set", action="append", default=[], metavar="KEY=VALUE")
        else:
            s.add_argument("--num-shards", type=int, required=True)
    r = sub.add_parser("report")
    r.add_argument("--baseline", type=E._labeled, required=True, metavar="[LABEL=]PATH")
    r.add_argument("--candidate", type=E._labeled, required=True, metavar="[LABEL=]PATH")
    r.add_argument("--first", type=E._labeled, metavar="[LABEL=]PATH", help="the first student's strict rows")
    r.add_argument("--retention-baseline", type=E._labeled, metavar="[LABEL=]PATH")
    r.add_argument("--retention-candidate", type=E._labeled, metavar="[LABEL=]PATH")
    r.add_argument("--out-json", type=Path, required=True)
    r.add_argument("--out-md", type=Path, required=True)
    args = p.parse_args(argv)

    if args.command == "report":
        if bool(args.retention_baseline) != bool(args.retention_candidate):
            p.error("--retention-baseline and --retention-candidate go together")
        retention = None
        if args.retention_baseline:
            retention = (E.load_rows(args.retention_baseline[1]), E.load_rows(args.retention_candidate[1]))
        first = E.load_rows(args.first[1]) if args.first else None
        result = solo_report(E.load_rows(args.baseline[1]), E.load_rows(args.candidate[1]), first=first,
                             retention=retention)  # fmt: skip
        labels = args.baseline[0], args.candidate[0]
        first_label = args.first[0] if args.first else "70k"
        result["baseline"] = dict(label=labels[0], file=str(args.baseline[1]))
        result["candidate"] = dict(label=labels[1], file=str(args.candidate[1]))
        if args.first:
            result["first"]["label"], result["first"]["file"] = first_label, str(args.first[1])
        args.out_json.write_text(json.dumps(result, indent=1) + "\n")
        args.out_md.write_text(report_markdown(result, *labels, first_label))
        print(pass_line(result, *labels))
        print(class_line(result["classes"], *labels))
        if args.first:
            print(pass_line(result["first"], first_label, labels[1]) + " [report only]")
        if retention is not None and result["retention"].get("warning"):
            print(f"retention warning: {result['retention']['warning']}")
        print(f"report: {args.out_md}")
        return 0

    if args.seeds_per_scene < 1:
        p.error("--seeds-per-scene must be >= 1")
    jobs = E.eval_jobs("pilot", args.tasks, args.seeds_per_scene)
    if args.command == "merge":
        print(E.merge_shards(jobs, args.out_dir, args.num_shards))
        return 0
    cfg = E._locoman_config(args)
    index, count = args.shard
    path = args.out_dir / "shards" / f"shard_{index:02d}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    policy, identity = E.open_policy(args.policy, cfg)
    E.run_shard(
        jobs[index::count],
        path,
        policy=policy,
        identity=identity,
        env_factory=lambda job: E.open_env(cfg, job),
        judge_factory=strict_judge,
        rollout=tracked_rollout,
        max_ticks=args.max_ticks,
        exec_steps=cfg.exec_steps,
        row_extra=row_extra,
    )
    return 0


__all__ = [
    "JUDGE",
    "STUDENT_OK",
    "class_counts",
    "class_table",
    "official_view",
    "report_markdown",
    "row_extra",
    "solo_report",
    "strict_judge",
    "tracked_rollout",
]

if __name__ == "__main__":
    raise SystemExit(main())
