"""How the student failed at each pool root: the pool's side file of failure records, and the pass that fills it.

A solo episode starts at a stored student failure (the handback bed's pools, `locoman.pools`). The record of how the
student failed there (`locomani.locoman.solo.failure`: the class and the object's events) comes from one of two places:

    the root    a pool built by this bed (`python -m locomani.bench.locoman_solo pools`) finds its roots with the solo
                `find_root`, which watches the student's failing run: `root.info["failure"]`
    a rerun     a pool built before (round 1 uses the handback mode's strict pools as they are) has no record: the
                classification pass (`... classify`) replays the student's recorded actions from reset to the root and
                lets the student run on from the root's snapshot with its own noise stream, a tracker watching both
                parts. After a restore the student's renders, and so its actions, differ slightly from the first run
                (snapshot module doc), so the rerun is the same failure only as far as the student repeats it: the
                pool kept the root because two more reruns failed too. A rerun that succeeds is recorded as
                `student_ok` (no class).

Either way the record lands in `<pool>/failures.jsonl`, one line per entry: n, sha (the entry's root file), source
("root" or "rerun"), exact (rerun only: the replayed prefix hashed like the root's snapshot), record. The last line of
an entry wins; a line whose sha is not the entry's is ignored. The pool's own files are never written.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from locomani.bench.locoman import episodes as EP
from locomani.bench.locoman import pools
from locomani.bench.locoman.config import POOLS, TASKS

SIDE_FILE = "failures.jsonl"


def side_path(store) -> Path:
    return store.dir / SIDE_FILE


def load(store) -> dict[int, dict]:
    """{n: the entry's last line} of the pool's side file."""
    path = side_path(store)
    if not path.is_file():
        return {}
    out = {}
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            out[int(row["n"])] = row
    return out


def write(store, entry: dict, record: dict, source: str, **more) -> dict:
    row = dict(n=int(entry["n"]), sha=entry.get("sha"), source=source, **more, record=record,
               at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))  # fmt: skip
    with side_path(store).open("a") as fh:
        fh.write(json.dumps(row) + "\n")
    return row


def record_of(store, entry: dict, root=None, lines: dict | None = None) -> dict:
    """The student's failure record of a pool entry: the root's own, else the side file's line for this root file;
    {} when neither has one (the package's `env.view.failure()` is then empty)."""
    rec = (getattr(root, "info", None) or {}).get("failure") if root is not None else None
    if rec:
        return dict(rec)
    line = (load(store) if lines is None else lines).get(int(entry["n"]))
    if line and line.get("sha") == entry.get("sha") and isinstance(line.get("record"), dict):
        return dict(line["record"], source=line.get("source"))
    return {}


def copy_root_records(store) -> int:
    """The side file's lines for the entries that have none for their root file and whose root carries its own record
    (a pool this bed built). `pools.build` names only the roots its own call added, so a build that was stopped leaves
    stored roots without a line: this walks every entry. -> the lines written."""
    lines = load(store)
    n = 0
    for entry in store.entries():
        if (lines.get(int(entry["n"])) or {}).get("sha") == entry.get("sha"):
            continue
        rec = (store.load_root(entry).info or {}).get("failure")
        if rec:
            write(store, entry, rec, "root")
            n += 1
    return n


def classify_entry(bed, store, entry: dict) -> tuple[dict, str, dict]:
    """(record, source, more) of one entry: the root's own record, else a tracked rerun of the student (module doc)."""
    from locomani.locoman import manifest
    from locomani.locoman.rollout import run_student
    from locomani.locoman.snapshot import restore_snapshot, state_hash
    from locomani.locoman.solo.failure import FailureTracker

    root = store.load_root(entry)
    rec = (root.info or {}).get("failure")
    if rec:
        return dict(rec), "root", {}
    env = bed.env_for(root.task, EP.refuse_split(str(root.split), "the root's "), root.scene_idx)
    offset = entry.get("stance_offset")
    if offset:
        env.reset(stance_offset_xy_yaw=tuple(offset))
    else:
        env.reset()
    judge, policy = bed.judge(env), bed.student(env)
    tick0 = int(env.step_50hz)
    prefix = root.prefix_actions
    if prefix is None or len(prefix) != int(root.tick) - tick0:
        n = None if prefix is None else len(prefix)
        raise RuntimeError(f"the root carries {n} prefix actions for ticks {tick0}..{root.tick}")
    tracker = FailureTracker(env)
    for a in prefix:  # the student's own actions up to the root, as find_root recorded them
        env.step(np.asarray(a, dtype=np.float32), render_obs=False)
        judge.update(env)
        tracker.update(env, judge)
    replayed = state_hash(env)
    j, hist, queue, query_idx, tick = restore_snapshot(env, root.snapshot)
    exact = state_hash(env) == replayed
    carry = dict(judge=j if j is not None else judge, history=hist, queue=queue, query_idx=query_idx, tick=tick,
                 stream_seed=manifest.seed(int(root.ep_seed), tick0))  # fmt: skip
    run_student(env, None, policy, ep_seed=int(root.ep_seed), start=carry, record=False, monitor=tracker)
    return tracker.record(env), "rerun", dict(exact=bool(exact))


def classify_pool(bed, key: str, letter: str, *, redo: bool = False, shard: tuple[int, int] = (0, 1), limit: int = 0,
                  log=print) -> dict:  # fmt: skip
    """Fill the side file of the pool (key, letter): every entry without a line for its root file (`redo`: every
    entry), entries i, i + n, ... of the pool for `shard` (i, n), at most `limit` of them (0: all). An entry whose
    rerun raises is logged and left without a line. -> {entries, done, skipped, errors, classes}."""
    from locomani.locoman.solo.failure import counts

    store = pools.PoolStore(bed.cfg, key, letter)
    lines = load(store)
    i, n = shard
    todo = [e for e in store.entries()[i::n] if redo or (lines.get(int(e["n"])) or {}).get("sha") != e.get("sha")]
    todo = todo[:limit] if limit else todo
    out = dict(key=key, letter=letter, entries=len(store.entries()), done=0, skipped=0, errors=0)
    out["skipped"] = len(store.entries()[i::n]) - len(todo)
    for e in todo:
        t0 = time.time()
        try:
            rec, source, more = classify_entry(bed, store, e)
        except Exception as exc:  # noqa: BLE001 - one entry's rerun must not end the pass
            out["errors"] += 1
            log(f"{key}/{letter}/{e['n']}: error {type(exc).__name__}: {exc}")
            continue
        write(store, e, rec, source, **more)
        out["done"] += 1
        log(f"{key}/{letter}/{e['n']}: {rec.get('class')} ({source}{'' if more.get('exact', True) else ', prefix inexact'}"
            f", stop {rec.get('stop')} at {rec.get('end_tick')}) {time.time() - t0:.1f}s")  # fmt: skip
    bed.close()
    out["classes"] = counts(r.get("record") for r in load(store).values())
    return out


def summary(cfg, keys=None, letters=None) -> dict:
    """The classes of the run's pools from their side files alone (no simulator, no root file read):
    {key: {letter: {entries, classified, classes}}, "all": {class: n}}."""
    from locomani.locoman.solo.failure import counts

    out: dict = {}
    every = []
    for key in keys or [k for k in TASKS if EP.split_of(k) == cfg.split()]:
        out[key] = {}
        for letter in letters or tuple(POOLS):
            store = pools.PoolStore(cfg, key, letter)
            entries = store.entries()
            lines = load(store)
            recs = [
                lines[int(e["n"])].get("record")
                for e in entries
                if int(e["n"]) in lines and lines[int(e["n"])].get("sha") == e.get("sha")
            ]
            every += recs
            out[key][letter] = dict(entries=len(entries), classified=len(recs), classes=counts(recs))
    out["all"] = counts(every)
    return out
