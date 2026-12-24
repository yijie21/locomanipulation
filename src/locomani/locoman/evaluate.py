"""Student evaluation on `eval_official`: the sharded episode runner and the criteria report (decisions Q20, Q21).

Runner: one student episode (`rollout.run_student`) per job of `manifest.eval_jobs(tasks, seeds_per_scene)`,
jobs `i::n` of the list for `--shard i/n`, one JSONL row per episode (the job's fields, the judge's summary,
`fall_official`, `policy`, `exec_steps`, `ep_seed`, `ticks`, `wall_s`); `merge` checks the shards cover every job
once with one policy and one cadence and writes them in job order. `exec_steps` is `LocomanConfig.exec_steps`, the
student's ticks per policy query; rows without it (the cluster's files) ran at 10.

Report: rows of a baseline and a candidate, paired by (task_id, scene_idx, suite, rep); rows without `rep` (the
cluster's 1,080-episode files) count as repetition 0, which `manifest.eval_jobs` seeds like the cluster's 70k run.
Both sides must share one cadence (`exec_steps`); the report refuses otherwise.
- Student pass (Q20, tasks of 2026-12-16): the pooled BC1 + BC3 + BC6 paired bootstrap of candidate minus baseline
  success (10,000 draws, seed 20261214, the legacy report's method) has a 95 % interval whose lower bound is > 0.
  `Criteria.hard_tasks` (none by default; BC2 under the first pilot) adds a stratum that needs `min_hard_successes`
  and gets a two-sided Fisher exact p against the baseline.
- Per-task tables of every task present in both files.
- Retention (Q21, report only): the retention tasks' paired deltas on the ID / OOD / Nominal / Full splits; a drop
  of >= 10 pp on Retention OOD (the perturbed suite) is flagged as a warning and does not fail the student.

    python -m locomani.locoman.evaluate run --out-dir OUT --shard 0/4 [--policy gr00t --locoman-set checkpoint=C]
    python -m locomani.locoman.evaluate merge --out-dir OUT --num-shards 4
    python -m locomani.locoman.evaluate report --baseline 70k=A.jsonl --candidate R1=B.jsonl \
        --out-json report.json --out-md report.md
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 20261214
SPLITS = ("ID", "OOD", "Nominal", "Full")
LEGACY_EXEC_STEPS = 10  # the cadence of rows without `exec_steps` (the cluster's 70k files: fixed10)
EVAL_SPLIT = "eval_official"


@dataclass(frozen=True)
class Criteria:
    """Q20 / Q21 pass rules. Task ids are LocoMan's `<category>/task<n>`."""

    pooled_tasks: tuple[str, ...] = (  # manifest.PILOT_TASKS: BC1 + BC3 + BC6
        "Bimanual-Coordination/task1",
        "Bimanual-Coordination/task3",
        "Bimanual-Coordination/task6",
    )
    hard_tasks: tuple[str, ...] = ()  # a stratum judged by its success count alone (none: the rule is skipped)
    min_hard_successes: int = 6
    retention_tasks: tuple[str, ...] = (  # manifest.RETENTION_CHECK_TASKS
        "Bimanual-Coordination/task4",
        "Bimanual-Coordination/task5",
        "Lower-Body-Control/task1",
        "Postural-Adaptation/task4",
        "Upper-Body-Manipulation/task3",
    )
    retention_split: str = "OOD"
    retention_warn_drop_pp: float = 10.0
    draws: int = BOOTSTRAP_DRAWS
    seed: int = BOOTSTRAP_SEED
    confidence: float = 0.95


def short_name(task_id: str) -> str:
    """BC1 for Bimanual-Coordination/task1, LB1 for Lower-Body-Control/task1, ..."""
    category, _, task = task_id.partition("/")
    return "".join(word[0] for word in category.split("-")[:2]) + task.removeprefix("task")


# --- rows -------------------------------------------------------------------------------------------------------------


def pair_key(row) -> tuple:
    return row["task_id"], int(row["scene_idx"]), row["suite"], int(row.get("rep", 0))


def row_exec_steps(row) -> int:
    """The student's ticks per query of a row (`LEGACY_EXEC_STEPS` for rows written before the field)."""
    return int(row.get("exec_steps", LEGACY_EXEC_STEPS))


def cadence(rows, label: str) -> int:
    """The one `exec_steps` of a run's rows; mixed cadences are an error."""
    found = sorted({row_exec_steps(r) for r in rows.values()})
    if len(found) != 1:
        raise ValueError(
            f"{label}: rows of more than one cadence (exec_steps {found})" if found else f"{label}: no rows"
        )
    return found[0]


def load_rows(paths) -> dict:
    """Rows of one or more JSONL files keyed by `pair_key`; a repeated key is an error."""
    rows = {}
    for path in [paths] if isinstance(paths, (str, Path)) else paths:
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key = pair_key(row)
            if key in rows:
                raise ValueError(f"{path}: episode {key} appears twice")
            rows[key] = row
    return rows


def write_rows(path, rows):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tmp.replace(path)


# --- statistics -------------------------------------------------------------------------------------------------------


def paired_bootstrap(diff, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED, confidence=0.95):
    """Percentile interval (pp) of the mean paired difference; resamples pairs via loss/tie/win counts."""
    diff = np.asarray(diff, dtype=int)
    n = len(diff)
    if not n:
        return None
    if not np.isin(diff, (-1, 0, 1)).all():
        raise ValueError("paired differences must be -1, 0 or 1")
    counts = np.bincount(diff + 1, minlength=3)
    rng = np.random.default_rng(seed)
    sample = rng.multinomial(n, counts / n, size=draws)
    tail = 100 * (1 - confidence) / 2
    lo, hi = np.percentile(100 * (sample[:, 2] - sample[:, 0]) / n, [tail, 100 - tail])
    return [round(float(lo), 2), round(float(hi), 2)]


def fisher_exact_two_sided(a, b, c, d) -> float:
    """Two-sided Fisher exact p of [[a, b], [c, d]]: tables with the same margins no more likely than this one."""
    n1, n2, k = a + b, c + d, a + c
    weight = [math.comb(n1, x) * math.comb(n2, k - x) for x in range(max(0, k - n2), min(k, n1) + 1)]
    observed = math.comb(n1, a) * math.comb(n2, c)
    return min(1.0, sum(w for w in weight if w <= observed) / math.comb(n1 + n2, k))


def compare(pairs, criteria: Criteria) -> dict:
    """Success counts, delta and paired interval of (baseline_row, candidate_row) pairs."""
    n = len(pairs)
    base = np.array([bool(b["official_success"]) for b, _ in pairs], dtype=int)
    cand = np.array([bool(c["official_success"]) for _, c in pairs], dtype=int)
    falls = [sum(bool(r.get("fall_official", False)) for r in side) for side in zip(*pairs)] if n else [0, 0]
    diff = cand - base
    return dict(
        n=n,
        baseline_successes=int(base.sum()),
        candidate_successes=int(cand.sum()),
        baseline_sr_pct=round(100 * float(base.mean()), 2) if n else None,
        candidate_sr_pct=round(100 * float(cand.mean()), 2) if n else None,
        delta_pp=round(100 * float(diff.mean()), 2) if n else None,
        ci_pp=paired_bootstrap(diff, criteria.draws, criteria.seed, criteria.confidence),
        wins=int((diff > 0).sum()),
        losses=int((diff < 0).sum()),
        baseline_falls=int(falls[0]),
        candidate_falls=int(falls[1]),
    )


def split_mask(row, split) -> bool:
    nominal = row["suite"] == "nominal"
    return {
        "ID": nominal and int(row["scene_idx"]) < 10,
        "OOD": not nominal,
        "Nominal": nominal,
        "Full": True,
    }[split]


def _check_pair(key, b, c):
    for name in ("policy_seed", "ep_seed", "stance_offset"):
        if name in b and name in c and b[name] != c[name]:
            raise ValueError(f"episode {key}: {name} differs ({b[name]!r} vs {c[name]!r}); the runs are not paired")


def paired(baseline, candidate, tasks):
    """(key, baseline_row, candidate_row) of `tasks`, in key order; both sides must hold the same episodes."""
    tasks = set(tasks)
    base_keys = {k for k in baseline if k[0] in tasks}
    cand_keys = {k for k in candidate if k[0] in tasks}
    if base_keys != cand_keys:
        raise ValueError(
            f"unpaired episodes: {len(base_keys - cand_keys)} only in the baseline, "
            f"{len(cand_keys - base_keys)} only in the candidate"
        )
    out = []
    for key in sorted(base_keys):
        _check_pair(key, baseline[key], candidate[key])
        out.append((key, baseline[key], candidate[key]))
    return out


def criteria_report(baseline, candidate, criteria: Criteria | None = None) -> dict:
    """The Q20 student verdict, per-task tables and the Q21 retention check; inputs are `load_rows` dicts."""
    criteria = criteria or Criteria()
    steps = cadence(baseline, "baseline"), cadence(candidate, "candidate")
    if steps[0] != steps[1]:
        raise ValueError(f"the baseline ran at exec_steps {steps[0]}, the candidate at {steps[1]}: not comparable")
    tasks = sorted({k[0] for k in baseline} & {k[0] for k in candidate})
    # A pooled or hard task in neither run fails its rule: the verdict is over all of them or none (`paired` already
    # refuses a task that only one run holds).
    missing_pooled = [short_name(t) for t in criteria.pooled_tasks if t not in tasks]
    missing_hard = [short_name(t) for t in criteria.hard_tasks if t not in tasks]
    pooled_pairs = paired(baseline, candidate, criteria.pooled_tasks)
    hard_pairs = paired(baseline, candidate, criteria.hard_tasks)
    pooled = compare([(b, c) for _, b, c in pooled_pairs], criteria)
    pooled["tasks"] = [short_name(t) for t in criteria.pooled_tasks]
    pooled["missing_tasks"] = missing_pooled
    pooled["pass"] = bool(pooled["n"]) and pooled["ci_pp"][0] > 0 and not missing_pooled
    hard = compare([(b, c) for _, b, c in hard_pairs], criteria)
    hard["tasks"] = [short_name(t) for t in criteria.hard_tasks]
    hard["missing_tasks"] = missing_hard
    hard["min_successes"] = criteria.min_hard_successes
    hard["fisher_p_two_sided"] = (
        fisher_exact_two_sided(
            hard["candidate_successes"],
            hard["n"] - hard["candidate_successes"],
            hard["baseline_successes"],
            hard["n"] - hard["baseline_successes"],
        )
        if hard["n"]
        else None
    )
    hard["pass"] = (
        bool(hard["n"]) and hard["candidate_successes"] >= criteria.min_hard_successes and not missing_hard
    ) or not criteria.hard_tasks
    per_task = {}
    for task in tasks:
        rows = paired(baseline, candidate, (task,))
        per_task[task] = dict(short=short_name(task), **compare([(b, c) for _, b, c in rows], criteria))
    retention_present = [t for t in criteria.retention_tasks if t in tasks]
    retention = dict(tasks=[short_name(t) for t in retention_present], splits={}, warning=None)
    if retention_present:
        rows = paired(baseline, candidate, retention_present)
        for split in SPLITS:
            retention["splits"][split] = compare([(b, c) for _, b, c in rows if split_mask(b, split)], criteria)
        watched = retention["splits"][criteria.retention_split]
        if watched["n"] and watched["delta_pp"] <= -criteria.retention_warn_drop_pp:
            retention["warning"] = (
                f"Retention {criteria.retention_split} dropped {-watched['delta_pp']:.2f} pp "
                f"(>= {criteria.retention_warn_drop_pp:g} pp)"
            )
    missing_retention = [short_name(t) for t in criteria.retention_tasks if t not in tasks]
    if missing_retention:
        retention["missing_tasks"] = missing_retention
    return dict(
        bootstrap=dict(draws=criteria.draws, seed=criteria.seed, confidence=criteria.confidence),
        exec_steps=steps[0],
        student_pass=pooled["pass"] and hard["pass"],
        pooled=pooled,
        hard=hard,
        per_task=per_task,
        retention=retention,
    )


def _p(value):
    return "-" if value is None else f"{value:.4g}"


def _ci(ci):
    return f"[{ci[0]:+.2f}, {ci[1]:+.2f}]" if ci else "-"


def _row(label, r):
    return (
        f"| {label} | {r['n']} | {r['baseline_successes']} | {r['candidate_successes']} | "
        f"{r['baseline_sr_pct'] if r['n'] else '-'} | {r['candidate_sr_pct'] if r['n'] else '-'} | "
        f"{r['delta_pp']:+.2f} | {_ci(r['ci_pp'])} | {r['wins']}/{r['losses']} | "
        f"{r['baseline_falls']}/{r['candidate_falls']} |"
        if r["n"]
        else f"| {label} | 0 | - | - | - | - | - | - | - | - |"
    )


HEADER = (
    "| | n | Base succ | Cand succ | Base SR % | Cand SR % | Δ pp | 95% CI | W/L | Falls B/C |\n"
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
)


def _verdict(rule) -> str:
    missing = rule.get("missing_tasks")
    return ("pass" if rule["pass"] else "fail") + (f", {'+'.join(missing)} missing" if missing else "")


def _missing_line(label, rule) -> list[str]:
    missing = rule.get("missing_tasks")
    return [f"- {label}: no episodes of {', '.join(missing)} in either run, so the rule fails."] if missing else []


def report_markdown(result, baseline_label="baseline", candidate_label="candidate") -> str:
    pooled, hard, retention = result["pooled"], result["hard"], result["retention"]
    b = result["bootstrap"]
    lines = [
        f"# Student criteria: {candidate_label} vs {baseline_label}",
        "",
        f"Paired by task, scene, suite and repetition. Intervals: {b['draws']} paired bootstrap draws, seed {b['seed']}.",
        f"Student cadence: one policy query every {result.get('exec_steps', LEGACY_EXEC_STEPS)} ticks on both sides.",
        "",
        f"**Student {'PASSES' if result['student_pass'] else 'FAILS'}** "
        f"(pooled {'+'.join(pooled['tasks'])}: {_verdict(pooled)}"
        + (f", {'+'.join(hard['tasks'])}: {_verdict(hard)})" if hard["tasks"] else ")"),
        "",
        "## Criteria (Q20)",
        "",
        HEADER,
        _row(" + ".join(pooled["tasks"]) + " pooled", pooled),
        *([_row(" + ".join(hard["tasks"]), hard)] if hard["tasks"] else []),
        "",
        f"- Pooled: lower bound {pooled['ci_pp'][0] if pooled['ci_pp'] else '-'} pp > 0 is required.",
        *_missing_line("Pooled", pooled),
        *_missing_line("+".join(hard["tasks"]), hard),
        *(
            [
                f"- {'+'.join(hard['tasks'])}: {hard['candidate_successes']} successes "
                f"(>= {hard['min_successes']} required); "
                f"two-sided Fisher exact p vs the baseline = {_p(hard['fisher_p_two_sided'])}."
            ]
            if hard["tasks"]
            else []
        ),
        "",
        "## Per task",
        "",
        HEADER,
        *(_row(row["short"], row) for row in result["per_task"].values()),
        "",
        "## Retention (Q21, report only)",
        "",
    ]
    if retention["splits"]:
        lines += [
            f"Tasks: {', '.join(retention['tasks'])}. ID = nominal scenes 00-09, OOD = perturbed suite.",
            "",
            HEADER,
            *(_row(split, row) for split, row in retention["splits"].items()),
            "",
            f"**Warning:** {retention['warning']}" if retention["warning"] else "No retention warning.",
        ]
    else:
        lines.append("No retention tasks in both runs.")
    if retention.get("missing_tasks"):
        lines.append(f"Missing retention tasks: {', '.join(retention['missing_tasks'])}.")
    return "\n".join(lines) + "\n"


# --- runner -----------------------------------------------------------------------------------------------------------


def parse_shard(text):
    index, sep, count = text.partition("/")
    try:
        i, n = int(index), int(count)
    except ValueError:
        i = n = -1
    if not sep or n < 1 or not 0 <= i < n:
        raise argparse.ArgumentTypeError(f"--shard expects i/n with 0 <= i < n, got {text!r}")
    return i, n


def episode_seed(job) -> int:
    """The job's policy seed (`ep_seed`, else `policy_seed`), else one derived with the manifest's seed helper."""
    for name in ("ep_seed", "policy_seed"):
        if job.get(name) is not None:
            return int(job[name])
    from .manifest import seed

    return int(seed(EVAL_SPLIT, *pair_key(job)))


def open_env(cfg, job, split=EVAL_SPLIT):
    """A reset `LocomanEnv` for the job (perturbed suites start from the job's stance offset)."""
    from .env import LocomanEnv

    env = LocomanEnv(cfg, job["task_id"], scene_idx=job["scene_idx"], split=split)
    offset = job.get("stance_offset") if job["suite"] != "nominal" else None
    env.reset(stance_offset_xy_yaw=tuple(offset) if offset else None, settle_ticks=30)
    return env


def open_judge(env):
    """The official judge (the stub judge on `split="stub"`)."""
    from .judge import judge_class

    return judge_class(env)(env)


def open_policy(kind, cfg):
    """(policy, identity) for `--policy fake|gr00t|ENDPOINT`; gr00t loads `cfg.checkpoint` in this process.

    fake: seeded-noise standing chunks of the config's shared SONIC controller, with zero visual features (smoke runs).
    ENDPOINT (tcp://127.0.0.1:PORT or ipc://PATH): a client of `python -m locomani.locoman.serve`, whose identity is
    the served policy's (decision Q10 C).
    """
    from . import policy as policies

    if kind.startswith(("tcp://", "ipc://")):
        client = policies.PolicyClient(kind)
        return client, client.identity
    if kind == "fake":
        from .env import shared_runtime

        controller, _ = shared_runtime(cfg)
        return policies.FakePolicy.standing(controller, noise_scale=0.02, with_features=True), "fake"
    if kind != "gr00t":
        raise ValueError(f"--policy must be gr00t, fake or a tcp:// / ipc:// endpoint, got {kind!r}")
    return policies.Gr00tPolicy(cfg), str(cfg.path("checkpoint"))


def policy_arg(value: str) -> str:
    """argparse type of `--policy`: gr00t, fake, or a policy-server endpoint."""
    if value in ("gr00t", "fake") or value.startswith(("tcp://", "ipc://")):
        return value
    raise argparse.ArgumentTypeError(f"expected gr00t, fake or tcp://127.0.0.1:PORT / ipc://PATH, got {value!r}")


def student_rollout(env, judge, policy, *, ep_seed, max_ticks=None):
    from .rollout import run_student

    return run_student(env, judge, policy, ep_seed=ep_seed, max_ticks=max_ticks, record=False)


def episode_row(job, judge, result, identity, ep_seed, wall_s, exec_steps=LEGACY_EXEC_STEPS) -> dict:
    summary = judge.summary()
    ticks = result.get("ticks") if isinstance(result, dict) else None
    return dict(
        job,
        ep_seed=ep_seed,
        policy=identity,
        exec_steps=int(exec_steps),
        **summary,
        fall_official=judge.stop == "robot_fell",
        ticks=ticks,
        wall_s=round(wall_s, 2),
    )


def run_shard(jobs, path, *, policy, identity, env_factory, judge_factory, rollout, max_ticks=None, log=print,
              exec_steps=LEGACY_EXEC_STEPS, row_extra=None):  # fmt: skip
    """Run the jobs not yet in `path`, rewriting the file after each episode; returns all rows of the shard.
    `exec_steps` is the cadence the env factory's config runs the student at (recorded, and checked on a resume).
    `row_extra(env, judge, result)`, when given, returns more fields for the episode's row, read before the env is
    closed (the solo mode's strict evaluation: both verdicts and the failure class)."""
    path = Path(path)
    rows = load_rows(path) if path.exists() else {}
    for key, row in rows.items():
        if row.get("policy") != identity:
            raise ValueError(f"{path}: episode {key} was run by {row.get('policy')!r}, not {identity!r}")
        if row_exec_steps(row) != int(exec_steps):
            raise ValueError(f"{path}: episode {key} ran at exec_steps {row_exec_steps(row)}, not {exec_steps}")
    wanted = {pair_key(j) for j in jobs}
    if not set(rows) <= wanted:
        raise ValueError(f"{path} holds episodes outside this shard")
    for job in jobs:
        key = pair_key(job)
        if key in rows:
            continue
        ep_seed = episode_seed(job)
        start = time.monotonic()
        env = env_factory(job)
        try:
            judge = judge_factory(env)
            result = rollout(env, judge, policy, ep_seed=ep_seed, max_ticks=max_ticks)
            rows[key] = episode_row(job, judge, result, identity, ep_seed, time.monotonic() - start, exec_steps)
            if row_extra is not None:
                rows[key].update(row_extra(env, judge, result))
        finally:
            close = getattr(env, "close", None)
            if close is not None:
                close()
        write_rows(path, rows.values())
        log(f"{key} {rows[key].get('official_stop')}")
    return rows


def merge_shards(jobs, out_dir, num_shards) -> Path:
    shards = Path(out_dir) / "shards"
    rows, identities = {}, set()
    for i in range(num_shards):
        part = load_rows(shards / f"shard_{i:02d}.jsonl")
        expected = {pair_key(j) for j in jobs[i::num_shards]}
        if set(part) != expected:
            raise ValueError(
                f"shard {i}: {len(expected - set(part))} episodes missing, {len(set(part) - expected)} extra"
            )
        identities |= {(r.get("policy"), row_exec_steps(r)) for r in part.values()}
        rows.update(part)
    if len(identities) != 1:
        found = sorted(f"{p} @ exec_steps {e}" for p, e in identities)
        raise ValueError(f"shards were run by more than one policy or cadence: {found}")
    dest = Path(out_dir) / "all_eval_results.jsonl"
    write_rows(dest, [rows[pair_key(j)] for j in jobs])
    return dest


def task_list(task_set, tasks):
    if tasks:
        return tuple(tasks)
    from . import manifest

    return tuple(manifest.PILOT_TASKS if task_set == "pilot" else manifest.RETENTION_CHECK_TASKS)


def eval_jobs(task_set, tasks, seeds_per_scene):
    from . import manifest

    return list(manifest.eval_jobs(task_list(task_set, tasks), seeds_per_scene=seeds_per_scene))


def _labeled(text):
    label, sep, path = text.partition("=")
    if not sep:
        label, path = Path(text).stem, text
    return label, Path(path)


def _locoman_config(args):
    from .config import LocomanConfig

    cfg = LocomanConfig.load(args.locoman_config) if args.locoman_config else LocomanConfig()
    return cfg.with_overrides(args.locoman_set)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("run", "merge"):
        s = sub.add_parser(name)
        s.add_argument("--out-dir", type=Path, required=True)
        s.add_argument("--task-set", choices=("pilot", "retention"), default="pilot")
        s.add_argument("--tasks", nargs="+", help="explicit task ids instead of the task set")
        s.add_argument("--seeds-per-scene", type=int, default=2)
        if name == "run":
            s.add_argument("--shard", type=parse_shard, default=(0, 1), metavar="I/N")
            s.add_argument("--policy", type=policy_arg, default="gr00t", help="gr00t, fake or a serve endpoint")
            s.add_argument("--max-ticks", type=int, help="cut episodes short (smoke runs)")
            s.add_argument("--locoman-config", type=Path)
            s.add_argument("--locoman-set", action="append", default=[], metavar="KEY=VALUE")
        else:
            s.add_argument("--num-shards", type=int, required=True)
    r = sub.add_parser("report")
    r.add_argument("--baseline", type=_labeled, action="append", required=True, metavar="[LABEL=]PATH")
    r.add_argument("--candidate", type=_labeled, action="append", required=True, metavar="[LABEL=]PATH")
    r.add_argument("--retention-warn-pp", type=float, default=Criteria.retention_warn_drop_pp)
    r.add_argument("--out-json", type=Path, required=True)
    r.add_argument("--out-md", type=Path, required=True)
    args = p.parse_args(argv)

    if args.command == "report":
        criteria = Criteria(retention_warn_drop_pp=args.retention_warn_pp)
        baseline = load_rows([path for _, path in args.baseline])
        candidate = load_rows([path for _, path in args.candidate])
        result = criteria_report(baseline, candidate, criteria)
        labels = args.baseline[0][0], args.candidate[0][0]
        result["baseline"] = dict(label=labels[0], files=[str(path) for _, path in args.baseline])
        result["candidate"] = dict(label=labels[1], files=[str(path) for _, path in args.candidate])
        args.out_json.write_text(json.dumps(result, indent=1) + "\n")
        args.out_md.write_text(report_markdown(result, *labels))
        print(args.out_md.read_text())
        return

    if args.seeds_per_scene < 1:
        p.error("--seeds-per-scene must be >= 1")
    jobs = eval_jobs(args.task_set, args.tasks, args.seeds_per_scene)
    if args.command == "merge":
        print(merge_shards(jobs, args.out_dir, args.num_shards))
        return
    cfg = _locoman_config(args)
    index, count = args.shard
    path = args.out_dir / "shards" / f"shard_{index:02d}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    policy, identity = open_policy(args.policy, cfg)
    run_shard(
        jobs[index::count],
        path,
        policy=policy,
        identity=identity,
        env_factory=lambda job: open_env(cfg, job),
        judge_factory=open_judge,
        rollout=student_rollout,
        max_ticks=args.max_ticks,
        exec_steps=cfg.exec_steps,
    )


if __name__ == "__main__":
    main()
