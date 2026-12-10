"""TODO 27 (plan docs/handoff/scene-rsi-plan-20261016.md D8): a family's sealed pool, drawn only after its inner loop
ends, run under the seed and under the gate's accepted incumbents (each one's skills snapshot and overrides, exactly
as the gate judged it). The final incumbent and the seed run first; with --all the intermediate incumbents follow, for
the growth curve. Rounds land in <hidden>/sealed/<name>/ (a rerun skips rounds already written); the summary --
per-version and per-task wins with their 95% Wilson intervals, falls and drops, the final against the seed paired by
start (`final_vs_seed`: scripts/rsi/verdict.py's `sealed` kind, the gate's net and loss-share conditions reported,
and the per-task Holm-corrected regression test; TODO 56.1) -- goes to
<hidden>/sealed/summary.json. D8: a family whose final incumbent wins >= 50% of the sealed pool enters bucket 1.

Run it in the loop's sandbox checkout, detached (nohup setsid), like the gate:
    PY=third_party/GR00T-WholeBodyControl/.venv_sim/bin/python
    PYTHONPATH=src $PY scripts/rsi/sealed.py pick_single [--all] [--procs 12 --gpus 0,1]
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(HERE), str(REPO / "src")]

import batch as B  # noqa: E402
import family as F  # noqa: E402
import verdict as V  # noqa: E402
from gate import overrides, stage_of, wilson  # noqa: E402

from locomani.tasks.scene import body  # noqa: E402

BUCKET1_RATE = 0.50


def versions(gate: Path) -> list[tuple[str, Path]]:
    """[(name, candidate dir)]: the seed, then every accepted incumbent in gate order. Empty when the gate was never
    called (it is the gate's first call that copies the seed in): a family of an alternating run whose turn never
    came, or whose iterations sent nothing to the gate."""
    if not (gate / "incumbent_seed").exists():
        return []
    out = [("seed", gate / "incumbent_seed")]
    ledger = gate / "ledger.jsonl"
    for line in ledger.read_text().splitlines() if ledger.exists() else []:
        v = json.loads(line)
        if v.get("accepted") and not v.get("dry_run"):
            out.append((f"{v['call']:02d}_{v['hash']}", gate / f"{v['call']:02d}_{v['hash']}" / "cand"))
    return out


def tally(rounds: dict) -> dict:
    per = collections.defaultdict(lambda: [0, 0])
    for r in rounds.values():
        per[r["task"]][0] += bool(r["ok"])
        per[r["task"]][1] += 1
    ok = sum(r["ok"] for r in rounds.values())
    return dict(ok=ok, n=len(rounds), ci=wilson(ok, len(rounds)), fell=sum(r["fell"] for r in rounds.values()),
                dropped=sum(r["dropped"] for r in rounds.values()),
                per_task={k: f"{a}/{n}" for k, (a, n) in sorted(per.items())},
                per_task_ci={k: wilson(a, n) for k, (a, n) in sorted(per.items())})  # fmt: skip


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("family")
    ap.add_argument("--all", action="store_true", help="also run the intermediate incumbents")
    ap.add_argument("--procs", type=int, default=int(os.environ.get("RSI_PROCS", "12")))
    ap.add_argument("--gpus", default=os.environ.get("RSI_GPUS", "0,1"))
    a = ap.parse_args(argv)
    hidden = REPO / "outputs" / "scene_rsi_20261016_hidden" / a.family
    pool, out = hidden / "pool_sealed", hidden / "sealed"
    vs = versions(hidden / "gate")
    if not vs:  # (until 2026-12-10 a traceback and exit 1, which the alternating run recorded as a failed sealed set)
        print(f"{a.family}: the gate was never called here ({hidden / 'gate'} holds no seed): no version to run")
        return 0
    if not pool.exists():
        res = F.draw(F.load(a.family), "sealed", pool)
        print(f"sealed pool: {res['written']} starts, unavailable {res['unavailable']}")
    # TODO 36 (review 2026-10-22): nothing accepted -> vs[-1] is the seed; it ran twice as [seed, seed]
    order = list(dict.fromkeys([vs[-1], vs[0]] + (vs[1:-1] if a.all else [])))
    # with traces (npz): the final video replays the sealed rounds (evolution_media.py --rounds; user 2026-11-07)
    jobs = [B.Job(d / "skills", out / name, overrides(d), None, True) for name, d in order]
    missing = B.run_jobs(jobs, a.family, pool, a.procs, out / "run.log", a.gpus)
    summary = dict(pool=str(pool), versions={name: tally(B.outcomes(out / name)) for name, _ in order},
                   # a pack family's progress stages per version (gso_pack_all.md D15): {stage: rounds}
                   stages={name: dict(sorted(collections.Counter(stage_of(r) for r in B.outcomes(out / name).values()).items()))
                           for name, _ in order},
                   missing={order[k][0]: v for k, v in missing.items() if v},
                   # TODO 33.1.2: the body model's predictions against the delivered reaches, beside the success rate
                   prediction={name: body.score(B.outcomes(out / name).values()) for name, _ in order})  # fmt: skip
    final, seed = B.outcomes(out / order[0][0]), B.outcomes(out / "seed")
    keys = sorted(set(final) & set(seed))
    rate = sum(final[k]["ok"] for k in keys) / max(len(keys), 1)
    k_ok = sum(final[k]["ok"] for k in keys)
    # TODO 56.1: the final against the seed paired by start under verdict.py's `sealed` kind (the gate's net and
    # loss-share conditions, reported) with the per-task regression report; a success against a failure is a win
    vs = V.judge(final, seed, "sealed")
    summary.update(final=order[0][0],
                   final_vs_seed={k: vs[k] for k in ("n", "b", "c", "p_one_sided", "decision", "reasons", "per_task")},
                   final_rate=round(rate, 3), final_rate_ci=wilson(k_ok, len(keys)), bucket1=rate >= BUCKET1_RATE)  # fmt: skip
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
