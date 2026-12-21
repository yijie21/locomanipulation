"""Episode ids, the pool entries behind them, and the refusal of LocoMan's official evaluation scenes.

An id is "<key>/<letter>/<n>": key one of config.TASKS (bc1, bc3, bc6, stub_lift, stub_stand; no "/"), letter P (diagnostic),
A (acceptance) or S (sealed), n the entry's index in that pool (config.POOLS: P 0..59, A and S 100..159). The entry is one
stored student failure (pools.py): a train_raw (or stub) scene, a policy seed, the takeover root. Layers:

    1. `LocomanBenchConfig.validate_scope`   the run's split is train_raw or stub, the pools are letters of PAS
    2. the CLI (`__main__`)                  `check_id` of every id, then `resolve` of every id, before an env is built
    3. `check_id`                            key, letter (no E), the run's pools, n inside the pool, key vs the run's split
    4. `resolve`                             the stored entry: its split (never eval_official), task, scene, index, student
    5. `pools.build`, `run.make_env`, `run.run`   (see config.py)
"""

from __future__ import annotations

import json
import os

from locomani.bench.locoman.config import (
    POOL_SPLITS,
    POOLS,
    REFUSED_SPLITS,
    STUB_KEYS,
    TASKS,
    LocomanBenchConfig,
)


class EpisodeRefused(ValueError):
    """An id the bed does not run: an evaluation scene, a pool this run was not given, a bad index or entry."""


def parse_id(episode_id: str) -> tuple[str, str, int]:
    parts = str(episode_id).split("/")
    if len(parts) != 3:
        raise EpisodeRefused(f"{episode_id!r} is not <key>/<pool>/<n> (keys have no '/': {', '.join(TASKS)})")
    key, letter, n = parts
    if not (n.isascii() and n.isdigit()):
        raise EpisodeRefused(f"{episode_id}: n must be a plain non-negative integer")
    return key, letter, int(n)


def split_of(key: str) -> str:
    """The split a task key's episodes come from."""
    return "stub" if key in STUB_KEYS else "train_raw"


def refuse_split(split: str, what: str = "") -> str:
    """`split` when it is a pool split; EpisodeRefused for eval_official (and anything else)."""
    if split in REFUSED_SPLITS or split not in POOL_SPLITS:
        raise EpisodeRefused(
            f"{what}split {split!r}: the official evaluation scenes are never run here (pools: {POOL_SPLITS})"
        )
    return split


def check_id(cfg: LocomanBenchConfig, episode_id: str) -> tuple[str, str, int]:
    """Refuse an id that is not of a pool this run may open (no pool file is read). -> (key, letter, n)."""
    cfg.validate_scope()
    key, letter, n = parse_id(episode_id)
    if key not in TASKS:
        raise EpisodeRefused(f"{episode_id}: task key {key!r} is not one of {', '.join(TASKS)}")
    if letter == "E" or letter not in POOLS or len(letter) != 1:
        raise EpisodeRefused(f"{episode_id}: pool {letter!r}: the eval_official scenes are never run here")
    if letter not in cfg.pools:
        raise EpisodeRefused(f"{episode_id}: this run opens pool(s) {cfg.pools!r} only (LocomanBenchConfig.pools)")
    first, size = POOLS[letter]
    if not first <= n < first + size:
        raise EpisodeRefused(f"{episode_id}: pool {letter} holds the indices {first}..{first + size - 1}")
    if split_of(key) != cfg.split():
        raise EpisodeRefused(f"{episode_id}: {key} is a {split_of(key)} task; this run is stub={cfg.stub}")
    refuse_split(split_of(key), f"{episode_id}: ")
    return key, letter, n


def resolve(cfg: LocomanBenchConfig, episode_id: str) -> dict:
    """The stored pool entry of a checked id (pools.py), checked against the id and the run: EpisodeRefused otherwise."""
    from locomani.bench.locoman import pools

    key, letter, n = check_id(cfg, episode_id)
    entry = pools.PoolStore(cfg, key, letter).entry(n)
    if entry is None:
        raise EpisodeRefused(
            f"{episode_id}: no entry {n} in the pool {letter} of {key} under {cfg.pool_root()} "
            f"(build it: python -m locomani.bench.locoman pools --task {key} --pool {letter} --count K)"
        )
    refuse_split(str(entry.get("split")), f"{episode_id}: the stored entry's ")
    want = dict(key=key, letter=letter, n=n, task=TASKS[key], split=cfg.split())
    got = {k: entry.get(k) for k in want}
    if got != want:
        raise EpisodeRefused(f"{episode_id}: the stored entry says {got}, the id means {want}")
    if entry.get("student") != cfg.student_label():
        raise EpisodeRefused(
            f"{episode_id}: the pool was built with the student {entry.get('student')!r}, this run's is "
            f"{cfg.student_label()!r} (a root is the student's own failure)"
        )
    if entry.get("judge", pools.LEGACY_JUDGE) != cfg.judge:
        raise EpisodeRefused(
            f"{episode_id}: the pool was built under judge={entry.get('judge', pools.LEGACY_JUDGE)} (its roots carry "
            f"that judge), this run has judge={cfg.judge}"
        )
    return entry


def ids_of(spec: str) -> list[str]:
    """'bc1/P/0-9,bc6/P/3' or a file of ids (one per line) -> the ids."""
    if os.path.exists(spec):
        return [s.strip() for s in open(spec) if s.strip()]
    out = []
    for part in spec.split(","):
        bits = part.split("/")
        if len(bits) != 3:
            raise EpisodeRefused(f"{part!r} is not <key>/<pool>/<n> or <key>/<pool>/<lo>-<hi>")
        key, letter, n = bits
        if "-" in n:
            lo, hi = n.split("-", 1)
            if not (lo.isdigit() and hi.isdigit()):
                raise EpisodeRefused(f"{part!r}: the range must be <lo>-<hi>")
            out += [f"{key}/{letter}/{i}" for i in range(int(lo), int(hi) + 1)]
        else:
            out.append(part)
    return out


def describe(entry: dict) -> str:
    return json.dumps({k: entry.get(k) for k in ("key", "letter", "n", "split", "scene_idx", "tick")})
