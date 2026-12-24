"""python -m locomani.bench.locoman_solo: the LocoMan teacher bed, solo mode (the teacher finishes alone, no handback).

    run <key> --ids F|SPEC --setting J --out F [--skills DIR] [--bench-set k=v ...] [--set k=v ...]
        one round of one task's ids (a file, one "<key>/<pool>/<n>" per line, or a spec "bc1/P/0-4"): the machine's
        one-LocoMan lock, the episodes, one JSON row each. Exit 0 only when every id has a row without an error.
    check --ids F|SPEC [--set k=v ...]
        refuse or accept the ids (no simulator, no pool file read)
    pools --task KEY --pool P|A|S --count K [--set k=v ...] [--dry-run]
        append up to K student failures to the pool (the handback bed's pools.py with the solo find_root: every root
        carries the record of how the student failed). A failure the student alone gets out of in one of
        `root_reruns` reruns (2) is dropped
    classify --task KEY --pool P|A|S [--redo] [--shard I/N] [--limit K] [--set k=v ...]
        the failure records of a pool built before (round 1: the handback mode's strict pools): one tracked student
        rerun per root without a record, written to the pool's side file failures.jsonl (failures.py)
    classes [--task KEY] [--pool P|A|S] [--set k=v ...]
        the failure classes of the run's pools from their side files (no simulator)
    harvest <key> --skills DIR --out DIR [--reps R] [--shard I/N] --set render=true [--set k=v ...]
        the accepted package on fresh train_raw failures: verified solo episodes as dataset.py's pickles + videos (the
        handback bed's harvest.py with the solo teacher: every frame from the takeover on is the teacher's)

The episode judge on train_raw is the strict one (`judge=placed`, PlacedJudge: the object placed and at rest for a
second): it is this bed's default, and `judge=official` is refused there. The stub scene keeps its stub judge.

Keys: bc1, bc3, bc6 (train_raw scenes), stub_lift, stub_stand (the stub scene, --set stub=true). --skills DIR is the
teacher package (default: this module's empty seed package). --bench-set k=v are the run's switches
(locomani.bench.options; recorded in every row as `bench`); --set k=v are the handback bed's LocomanBenchConfig fields,
`--set teacher.<field>=v` TeacherConfig's. The official evaluation scenes are refused in every layer.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import signal
import sys
from pathlib import Path

from locomani.bench import options
from locomani.bench.locoman import config as cfgmod
from locomani.bench.locoman import episodes as EP
from locomani.bench.locoman.config import POOLS, TASKS

BENCH = "locoman_solo"
POOL_DIR = "outputs/locoman_solo_pools"  # this bed's default pool directory (the handback bed's is its own)
EXIT_OK, EXIT_ROWS, EXIT_ARGS, EXIT_STOPPED = 0, 1, 2, 3  # run.py's codes; repeated so `check` imports no runtime
CMDS = ("run", "check", "pools", "classify", "classes", "harvest")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m locomani.bench.locoman_solo", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("cmd", choices=CMDS)
    ap.add_argument("task", nargs="?", help="run, harvest: the task key")
    ap.add_argument("--task", dest="task_opt", help=argparse.SUPPRESS)
    ap.add_argument("--ids")
    ap.add_argument("--out")
    ap.add_argument("--setting", default="{}")
    ap.add_argument("--skills", help="the teacher package folder (default: the solo seed package)")
    ap.add_argument("--set", dest="set", action="append", default=[], metavar="KEY=VALUE",
                    help="a LocomanBenchConfig field; teacher.<field>=v for TeacherConfig")  # fmt: skip
    ap.add_argument("--pool", choices=tuple(POOLS), help="pools, classify, classes: the pool letter")
    ap.add_argument("--count", type=int, default=0, help="pools: entries to add")
    ap.add_argument("--dry-run", action="store_true", help="pools: list the candidates, run nothing")
    ap.add_argument("--redo", action="store_true", help="classify: every entry again")
    ap.add_argument("--limit", type=int, default=0, help="classify: at most this many entries (0: all)")
    ap.add_argument("--reps", type=int, default=2, help="harvest: repetitions (policy seeds) per scene")
    ap.add_argument("--shard", default="0/1", metavar="I/N", help="harvest, classify: items I, I+N, ...")
    options.add_arguments(ap)
    return ap


def config_of(sets: list[str]) -> cfgmod.LocomanBenchConfig:
    """The run's LocomanBenchConfig with this bed's defaults: its own pool directory, and the strict judge on train_raw
    (an explicit `judge=official` there is refused)."""
    named = {kv.split("=", 1)[0] for kv in sets}
    cfg = cfgmod.LocomanBenchConfig().with_overrides(sets)
    if "pool_dir" not in named:
        cfg = dataclasses.replace(cfg, pool_dir=POOL_DIR)
    if not cfg.stub and "judge" not in named:
        cfg = dataclasses.replace(cfg, judge="placed")
    if not cfg.stub and cfg.judge != "placed":
        raise ValueError(f"judge={cfg.judge}: the solo mode judges train_raw with the strict judge (judge=placed)")
    cfg.validate_scope()
    return cfg


def _shard(text: str) -> tuple[int, int]:
    i, n = (int(x) for x in text.split("/"))
    if not 0 <= i < n:
        raise ValueError(f"--shard {text}: I/N with 0 <= I < N")
    return i, n


def _log(s: str) -> None:
    print(s, file=sys.stderr)


def _pools(a, cfg) -> int:
    from locomani.bench.locoman import pools
    from locomani.bench.locoman_solo import failures as FL
    from locomani.bench.locoman_solo import run as RUN

    key = a.task or ""
    if key not in TASKS or not a.pool or a.count < 1:
        print(f"usage: pools --task <{'|'.join(TASKS)}> --pool <{'|'.join(POOLS)}> --count K", file=sys.stderr)
        return EXIT_ARGS
    try:
        finder = None if a.dry_run else RUN.make_bed(cfg, None).contract().find_root
        out = pools.build(cfg, key, a.pool, a.count, finder=finder, dry_run=a.dry_run, log=_log)
        if not a.dry_run:  # the new roots' records, copied to the side file (`classes` reads no root file)
            store = pools.PoolStore(cfg, key, a.pool)
            for n in out["added"]:
                entry = store.entry(n)
                rec = (store.load_root(entry).info or {}).get("failure")
                if rec:
                    FL.write(store, entry, rec, "root")
            out["classes"] = FL.summary(cfg, [key], [a.pool])[key][a.pool]["classes"]
    except (ValueError, RuntimeError) as e:  # a refused argument, or the teacher contract missing
        print(f"error: {e}", file=sys.stderr)
        return EXIT_ARGS
    print(json.dumps(out, indent=1))
    return EXIT_OK


def _classify(a, cfg) -> int:
    from locomani.bench.locoman_solo import failures as FL
    from locomani.bench.locoman_solo import run as RUN

    key = a.task or ""
    try:
        shard = _shard(a.shard)
        if key not in TASKS or not a.pool or a.limit < 0:
            raise ValueError
    except ValueError:
        print(f"usage: classify --task <{'|'.join(TASKS)}> --pool <{'|'.join(POOLS)}> [--redo] [--shard I/N] [--limit K]",
              file=sys.stderr)  # fmt: skip
        return EXIT_ARGS
    try:
        bed = RUN.make_bed(cfg, None)
        out = FL.classify_pool(bed, key, a.pool, redo=a.redo, shard=shard, limit=a.limit, log=_log)
    except (ValueError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_ARGS
    print(json.dumps(out, indent=1))
    return EXIT_OK if not out["errors"] else EXIT_ROWS


def _classes(a, cfg) -> int:
    from locomani.bench.locoman_solo import failures as FL

    key = a.task or ""
    if key and key not in TASKS:
        print(f"usage: classes [--task <{'|'.join(TASKS)}>] [--pool <{'|'.join(POOLS)}>]", file=sys.stderr)
        return EXIT_ARGS
    print(json.dumps(FL.summary(cfg, [key] if key else None, [a.pool] if a.pool else None), indent=1))
    return EXIT_OK


def _harvest(a, cfg, resolved, setting) -> int:
    from locomani.bench.locoman import harvest as HV
    from locomani.bench.locoman import run as HRUN
    from locomani.bench.locoman_solo import run as RUN

    key = a.task or ""
    try:
        i, n = _shard(a.shard)
        if key not in TASKS or not a.out or not a.skills or a.reps < 1:
            raise ValueError
    except ValueError:
        print(f"usage: harvest <{'|'.join(TASKS)}> --skills DIR --out DIR [--reps R] [--shard I/N]", file=sys.stderr)
        return EXIT_ARGS
    if not cfg.render:
        print("error: harvest records the ego video; add --set render=true", file=sys.stderr)
        return EXIT_ARGS
    try:
        job_list = HV.jobs(key, cfg.split(), a.reps, (i, n))
        pkg = HRUN.load_package(a.skills)
        bed = RUN.make_bed(cfg, pkg, _extra(resolved, cfg))
    except (ValueError, ImportError, HRUN.ContractMissing) as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_ARGS
    except Exception as e:  # noqa: BLE001 - a package that does not load is an argument error
        print(f"error: the package does not load: {type(e).__name__}: {e}", file=sys.stderr)
        return EXIT_ARGS
    signal.signal(signal.SIGTERM, lambda *_: (bed.close(), sys.exit(EXIT_STOPPED)))
    signal.signal(signal.SIGINT, lambda *_: (bed.close(), sys.exit(EXIT_STOPPED)))
    out = HV.harvest(bed, key, job_list, setting, Path(a.out), i, log=_log)
    print(json.dumps(out, indent=1))
    return EXIT_OK if not out.get("error") else EXIT_ROWS


def _extra(resolved, cfg) -> dict:
    return dict(bench=resolved.record(), locoman_bench_config=cfg.to_dict(), view="truth")


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    a.task = a.task or a.task_opt
    try:
        resolved = options.resolve(a.bench or BENCH, a.bench_set, allow_planned=False)
        if resolved.options.bench != BENCH:
            raise ValueError(f"this is the LocoMan solo bed; bench={resolved.options.bench}")
        cfg = config_of(a.set)
        setting = json.loads(a.setting)
        cfgmod.check_scope(resolved.options)
        if a.cmd == "pools":
            return _pools(a, cfg)
        if a.cmd == "classify":
            return _classify(a, cfg)
        if a.cmd == "classes":
            return _classes(a, cfg)
        if a.cmd == "harvest":
            return _harvest(a, cfg, resolved, setting)
        if not a.ids:
            raise ValueError("--ids is required")
        ids = EP.ids_of(a.ids)
        for i in ids:
            EP.check_id(cfg, i)  # an evaluation id or a foreign pool is refused before anything is built
    except (ValueError, json.JSONDecodeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_ARGS
    if a.cmd == "check":
        print(f"{len(ids)} ids ok")
        return EXIT_OK
    if not (a.task and a.out):
        print("usage: run <key> --ids F --setting J --out F", file=sys.stderr)
        return EXIT_ARGS
    wrong = [i for i in ids if i.split("/")[0] != a.task]
    if wrong:
        print(f"error: ids of another task than {a.task}: {wrong[:3]}", file=sys.stderr)
        return EXIT_ARGS
    try:
        for i in ids:
            EP.resolve(cfg, i)  # every id has its pool entry before a simulator starts
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_ARGS
    from locomani.bench.locoman import run as HRUN
    from locomani.bench.locoman_solo import run as RUN

    try:
        pkg = HRUN.load_package(a.skills or cfg.seed_skills or str(RUN.SEED_DIR))
    except Exception as e:  # noqa: BLE001 - a package that does not load is an argument error
        print(f"error: the package does not load: {type(e).__name__}: {e}", file=sys.stderr)
        return EXIT_ARGS
    try:
        bed = RUN.make_bed(cfg, pkg, _extra(resolved, cfg))  # the solo teacher's contract, before a simulator starts
    except (ImportError, HRUN.ContractMissing) as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_ARGS
    signal.signal(signal.SIGTERM, lambda *_: (bed.close(), sys.exit(EXIT_STOPPED)))
    signal.signal(signal.SIGINT, lambda *_: (bed.close(), sys.exit(EXIT_STOPPED)))
    return RUN.run_round(bed, ids, Path(a.out), setting)


if __name__ == "__main__":
    raise SystemExit(main())
