"""One LocoMan solo episode, and one round of them: the root restored, the teacher package run to the end, the row written.

The pools, the ids, the config, the package loader, the environments and the lock are the handback bed's
(`locomani.bench.locoman`: run.Bed, run.load_package, pools.PoolStore, episodes); the teacher is the solo one
(`locomani.locoman.solo`: find_root with the failure record, run_takeover = run_solo). What this module adds:

    verdict(res)             {ok, official, why}: `official` the episode judge's success, `ok` that success with at
                             least one package tick; `why` one of WHYS
    run(bed, eid, setting)   the id's pool entry -> its root and the student's failure record there (failures.py) -> an
                             env of the root's scene -> run_solo -> verdict -> the handback bed's row (record.make_row)
                             with `mode: "solo"` and the `solo` dict. A failure is a row with `error`, not an exception.
    run_round(...)           every id of a round under the machine's one-LocoMan lock, one JSON row each to `out`;
                             exit codes as the handback bed's

The row's `solo` dict: `end` (how the package ended: returned, budget, episode_end, error), `return_tick`,
`package_ticks`, `block_ticks`, `hold_ticks`, `student_failure` (failure.py's record of the student's failing run:
shown to roles, it names no scene and no seed) and `teacher_failure` (the same record of the teacher's part; {} on a
success). The row's `teacher` dict is the handback bed's: tier "B" or "none", `handback_tick` None.
"""

from __future__ import annotations

import importlib
import json
import sys
import time
import traceback
from pathlib import Path

from locomani.bench.locoman import episodes as EP
from locomani.bench.locoman import pools, record
from locomani.bench.locoman import run as RUN
from locomani.bench.locoman_solo import failures as FL

TEACHER_MODULE = "locomani.locoman.solo"
SEED_DIR = Path(__file__).resolve().parent / "seed"  # the solo mode's empty seed package
EXIT_OK, EXIT_ROWS, EXIT_ARGS, EXIT_STOPPED = RUN.EXIT_OK, RUN.EXIT_ROWS, RUN.EXIT_ARGS, RUN.EXIT_STOPPED
# error: the episode raised; fell: the robot fell; idle_ok: the judge's success with no package tick (not a win);
# returned_early: the package returned and the hold ended without the success; budget: the teacher budget ran out;
# timeout: the package was still at work when the official clock ended; not_success: the task's own failure
WHYS = ("error", "fell", "idle_ok", "returned_early", "budget", "timeout", "not_success")


def _get(res, name, default=None):
    return res.get(name, default) if isinstance(res, dict) else getattr(res, name, default)


def verdict(res) -> dict:
    """{ok, official, why} of one SoloResult (or its dict)."""
    official = bool(_get(res, "success"))
    acted = int(_get(res, "teacher_ticks") or 0) > 0
    end = str(_get(res, "end") or _get(res, "handback_reason") or "")
    out = dict(official=official, ok=False, why="")
    if _get(res, "error"):
        out["why"] = "error"
    elif _get(res, "fell") or _get(res, "outcome") == "robot_fell":
        out["why"] = "fell"
    elif official and not acted:
        out["why"] = "idle_ok"
    elif official:
        out["ok"] = True
    elif end == "returned":
        out["why"] = "returned_early"
    elif end == "budget":
        out["why"] = "budget"
    elif _get(res, "outcome") in ("timeout", "max_ticks"):
        out["why"] = "timeout"
    else:
        out["why"] = "not_success"
    return out


def solo_of(res) -> dict:
    """The row's `solo` dict (module doc)."""
    rt = _get(res, "return_tick")
    return dict(
        end=str(_get(res, "end") or ""),
        return_tick=None if rt is None else int(rt),
        package_ticks=int(_get(res, "teacher_ticks") or 0),
        block_ticks=int(_get(res, "block_ticks") or 0),
        hold_ticks=int(_get(res, "hold_ticks") or 0),
        student_failure=record._plain(dict(_get(res, "student_failure") or {})),
        teacher_failure=record._plain(dict(_get(res, "teacher_failure") or {})),
    )


def make_bed(cfg, pkg, extra: dict | None = None, **parts) -> RUN.Bed:
    """The handback bed's run context with the solo teacher as its contract."""
    teacher = parts.pop("teacher", None) or importlib.import_module(TEACHER_MODULE)
    missing = [n for n in RUN.CONTRACT if not hasattr(teacher, n)]
    if missing:
        raise RUN.ContractMissing(f"{TEACHER_MODULE} has no {', '.join(missing)}")
    return RUN.Bed(cfg, pkg, dict(extra or {}), teacher=teacher, **parts)


def run(bed: RUN.Bed, eid: str, setting: dict) -> dict:
    """One episode -> its row. A failure of the package, the teacher or the bed is a row with `error`, not an exception."""
    cfg = bed.cfg
    t0 = time.time()
    try:
        key, letter, n = EP.parse_id(eid)
    except EP.EpisodeRefused:
        key, letter, n = str(eid), "", -1
    base = record.row_fields(eid, key, letter, n)
    extra = dict(bed.extra, setting=setting, mode="solo")
    try:
        entry = EP.resolve(cfg, eid)
        K = bed.pkg.apply_set(setting, entry["task"])
        store = pools.PoolStore(cfg, key, letter)
        root = store.load_root(entry)
        failure = FL.record_of(store, entry, root)
        env = bed.env_for(root.task, EP.refuse_split(str(root.split), "the root's "), root.scene_idx)
        env.reset()
        jd = bed.judge(env)
        T = bed.contract()
        flow: dict = {}
        res = T.run_takeover(env, jd, bed.student(env), RUN.package_runner(bed.pkg, K, flow), root,
                             bed.teacher_config(), mode=cfg.mode, failure=failure)  # fmt: skip
        row = record.make_row(base, res, verdict(res), entry, flow, time.time() - t0,
                              dict(extra, package=RUN.package_hash(bed.pkg), solo=solo_of(res)))  # fmt: skip
        rt, hold = row["solo"]["return_tick"], row["solo"]["hold_ticks"]
        if hold and rt is not None:  # where the package ended and the harness's hold began, as a mark in tick order
            marks = dict(row["marks"], **{"pkg_hold" if "hold" in row["marks"] else "hold": int(rt)})
            row["marks"] = dict(sorted(marks.items(), key=lambda kv: kv[1]))
        return row
    except Exception:  # noqa: BLE001 - a row says what happened
        return dict(record.error_row(base, traceback.format_exc(), time.time() - t0, extra), solo=solo_of({}))


def run_round(bed: RUN.Bed, ids: list[str], out: Path, setting: dict) -> int:
    """Run every id; one JSON row per id to `out`. -> EXIT_OK when every id has a row without an error, else EXIT_ROWS."""
    rows = []
    out = Path(out)
    with RUN.Lock(bed.cfg.lock_path(), bed.cfg.lock_wait_s):
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as fh:
            for eid in ids:
                row = run(bed, eid, setting)
                rows.append(row)
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                t, s = row["teacher"], row["solo"]
                print(f"{eid}: success={row['success']} judge={row['bench_success']} why={row['why'] or '-'} "
                      f"end={s['end'] or '-'} takeover={t['takeover_tick']} package={s['package_ticks']} "
                      f"hold={s['hold_ticks']} student={s['student_failure'].get('class', '-')} "
                      f"steps={row['steps']} {row['wall_s']}s", file=sys.stderr)  # fmt: skip
        bed.close()
    print(json.dumps(summary(rows)), file=sys.stderr)
    return EXIT_OK if rows and all(r["error"] is None for r in rows) else EXIT_ROWS


def summary(rows: list[dict]) -> dict:
    n = len(rows)
    s = [r.get("solo") or {} for r in rows]
    return dict(
        n=n,
        solved=sum(r["success"] for r in rows),
        judge=sum(r["bench_success"] for r in rows),
        errors=sum(r["error"] is not None for r in rows),
        why=sorted({r["why"] for r in rows if r["why"]}),
        package_ticks=sum(x.get("package_ticks", 0) for x in s),
        hold_ticks=sum(x.get("hold_ticks", 0) for x in s),
        wall_s=round(sum(r["wall_s"] for r in rows), 1),
        whys=list(WHYS),
    )


__all__ = ["SEED_DIR", "WHYS", "make_bed", "run", "run_round", "verdict"]
