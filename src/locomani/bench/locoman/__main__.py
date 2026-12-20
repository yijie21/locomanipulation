"""python -m locomani.bench.locoman: the LocoMan teacher bed.

    run <key> --ids F|SPEC --setting J --out F [--skills DIR] [--bench-set k=v ...] [--set k=v ...]
        one round of one task's ids (a file, one "<key>/<pool>/<n>" per line, or a spec "bc1/P/0-4"): the machine's one-LocoMan
        lock, the episodes, one JSON row each. Exit 0 only when every id has a row without an error.
    check --ids F|SPEC [--set k=v ...]
        refuse or accept the ids (no simulator, no pool file read)
    pools --task KEY --pool P|A|S --count K [--set k=v ...] [--dry-run]
        append up to K student failures to the pool (pools.py); --dry-run lists the candidates it would walk first
    harvest <key> --skills DIR --out DIR [--reps R] [--shard I/N] --set render=true [--set k=v ...]
        the accepted package on fresh train_raw failures: verified rescues as dataset.py's pickles + videos (harvest.py);
        --set judge=placed judges them with PlacedJudge (the object placed and at rest, not the official first contact)

Keys: bc1, bc3, bc6 (train_raw scenes), stub_lift, stub_stand (the stub scene, --set stub=true). --skills DIR is the teacher
package (default: the empty seed package of this module). --bench-set k=v are the run's switches (locomani.bench.options;
recorded in every row as `bench`); --set k=v are LocomanBenchConfig fields, `--set teacher.<field>=v` TeacherConfig's, e.g.
--set pools=PA to open the acceptance pool too, --set mode=screen for the cheap first level, --set policy=tcp://host:port
--set student=<label> --set render=true for the shared GR00T server. The official evaluation scenes are refused in every layer.
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
from pathlib import Path

from locomani.bench import options
from locomani.bench.locoman import config as cfgmod
from locomani.bench.locoman import episodes as EP
from locomani.bench.locoman.config import POOLS, TASKS

# run.py's exit codes (humanoidarena's); repeated here so `check` imports no runtime
EXIT_OK, EXIT_ROWS, EXIT_ARGS, EXIT_STOPPED = 0, 1, 2, 3


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m locomani.bench.locoman", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    ap.add_argument("cmd", choices=("run", "check", "pools", "harvest"))
    ap.add_argument("task", nargs="?", help="run: the task key")
    ap.add_argument("--ids")
    ap.add_argument("--out")
    ap.add_argument("--setting", default="{}")
    ap.add_argument("--skills", help="the teacher package folder (default: the seed package)")
    ap.add_argument("--set", dest="set", action="append", default=[], metavar="KEY=VALUE",
                    help="a LocomanBenchConfig field; teacher.<field>=v for TeacherConfig")  # fmt: skip
    ap.add_argument("--pool", choices=tuple(POOLS), help="pools: the pool letter")
    ap.add_argument("--count", type=int, default=0, help="pools: entries to add")
    ap.add_argument("--dry-run", action="store_true", help="pools: list the candidates, run nothing")
    ap.add_argument("--reps", type=int, default=2, help="harvest: repetitions (policy seeds) per scene")
    ap.add_argument("--shard", default="0/1", metavar="I/N", help="harvest: jobs I, I+N, ...")
    options.add_arguments(ap)
    return ap


def _pools(a, cfg) -> int:
    from locomani.bench.locoman import pools

    key = a.task or ""
    if key not in TASKS or not a.pool or a.count < 1:
        print(f"usage: pools --task <{'|'.join(TASKS)}> --pool <{'|'.join(POOLS)}> --count K", file=sys.stderr)
        return EXIT_ARGS
    try:
        out = pools.build(cfg, key, a.pool, a.count, dry_run=a.dry_run, log=lambda s: print(s, file=sys.stderr))
    except (ValueError, RuntimeError) as e:  # a refused argument, or the teacher contract missing
        print(f"error: {e}", file=sys.stderr)
        return EXIT_ARGS
    print(json.dumps(out, indent=1))
    return EXIT_OK


def _harvest(a, cfg, resolved, setting) -> int:
    from locomani.bench.locoman import harvest as HV
    from locomani.bench.locoman import run as RUN

    key = a.task or ""
    try:
        i, n = (int(x) for x in a.shard.split("/"))
        if key not in TASKS or not a.out or not a.skills or a.reps < 1 or not 0 <= i < n:
            raise ValueError
    except ValueError:
        print(f"usage: harvest <{'|'.join(TASKS)}> --skills DIR --out DIR [--reps R] [--shard I/N]", file=sys.stderr)
        return EXIT_ARGS
    if not cfg.render:
        print("error: harvest records the ego video; add --set render=true", file=sys.stderr)
        return EXIT_ARGS
    try:
        job_list = HV.jobs(key, cfg.split(), a.reps, (i, n))
        pkg = RUN.load_package(a.skills)
        bed = RUN.Bed(cfg, pkg, dict(bench=resolved.record(), locoman_bench_config=cfg.to_dict(), view="truth"))
        bed.contract()
    except (ValueError, ImportError, RUN.ContractMissing) as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_ARGS
    except Exception as e:  # noqa: BLE001 - a package that does not load is an argument error
        print(f"error: the package does not load: {type(e).__name__}: {e}", file=sys.stderr)
        return EXIT_ARGS
    signal.signal(signal.SIGTERM, lambda *_: (bed.close(), sys.exit(EXIT_STOPPED)))
    signal.signal(signal.SIGINT, lambda *_: (bed.close(), sys.exit(EXIT_STOPPED)))
    out = HV.harvest(bed, key, job_list, setting, Path(a.out), i, log=lambda s: print(s, file=sys.stderr))
    print(json.dumps(out, indent=1))
    return EXIT_OK if not out.get("error") else EXIT_ROWS


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    ap.add_argument("--task", dest="task_opt", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    a.task = a.task or a.task_opt
    try:
        resolved = options.resolve(a.bench or "locoman", a.bench_set, allow_planned=False)
        if resolved.options.bench != "locoman":
            raise ValueError(f"this is the LocoMan bed; bench={resolved.options.bench}")
        cfg = cfgmod.LocomanBenchConfig().with_overrides(a.set)
        cfg.validate_scope()
        if cfg.judge != "official" and a.cmd != "harvest":
            raise ValueError(
                f"judge={cfg.judge} is for harvest: a pool root's snapshot carries the judge it was found with"
            )
        setting = json.loads(a.setting)
        cfgmod.check_scope(resolved.options)
        if a.cmd == "pools":
            return _pools(a, cfg)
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
    from locomani.bench.locoman import run as RUN

    extra = dict(bench=resolved.record(), locoman_bench_config=cfg.to_dict(), view="truth")
    try:
        pkg = RUN.load_package(a.skills or cfg.seed_skills or str(cfgmod.SEED_DIR))
    except Exception as e:  # noqa: BLE001 - a package that does not load is an argument error
        print(f"error: the package does not load: {type(e).__name__}: {e}", file=sys.stderr)
        return EXIT_ARGS
    bed = RUN.Bed(cfg, pkg, extra)
    try:
        bed.contract()  # the teacher's module and its contract, before a simulator starts
    except (ImportError, RUN.ContractMissing) as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_ARGS
    signal.signal(signal.SIGTERM, lambda *_: (bed.close(), sys.exit(EXIT_STOPPED)))
    signal.signal(signal.SIGINT, lambda *_: (bed.close(), sys.exit(EXIT_STOPPED)))
    return RUN.run_round(bed, ids, Path(a.out), setting)


if __name__ == "__main__":
    raise SystemExit(main())
