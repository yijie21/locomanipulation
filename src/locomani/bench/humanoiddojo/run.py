"""Skill package loader and single/round takeover runner for HumanoidDojo warehouse tasks."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import itertools
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

from locomani.bench.humanoiddojo.config import HumanoidDojoConfig, TeacherConfig
from locomani.bench.humanoiddojo.guard import EDITABLE, FROZEN, check_package
from locomani.bench.humanoiddojo.handback import TakeoverResult, run_takeover
from locomani.bench.humanoiddojo.judge import verdict
from locomani.bench.humanoiddojo.pools import PoolStore, parse_episode_id

SEED_DIR = Path(__file__).resolve().parent / "seed"
_PKG_COUNTER = itertools.count()


def package_hash(pkg_dir: Path) -> str:
    h = hashlib.sha256()
    for fname in (*FROZEN, *EDITABLE):
        h.update((Path(pkg_dir) / fname).read_bytes())
    return h.hexdigest()[:12]


def load_package(pkg_dir: Path, *, base_dir: Path = SEED_DIR, enforce_guard: bool = True) -> ModuleType:
    """Validate `pkg_dir` against `guard.py` and load it under an isolated module name."""
    pkg_dir = Path(pkg_dir).resolve()
    if enforce_guard:
        chk = check_package(base_dir, pkg_dir)
        if not chk["ok"]:
            raise ValueError(f"Guard refused skill package {pkg_dir}: {chk['violations'][:5]}")
    mod_name = f"_humanoiddojo_skill_{next(_PKG_COUNTER)}"
    spec = importlib.util.spec_from_file_location(
        mod_name, pkg_dir / "__init__.py", submodule_search_locations=[str(pkg_dir)]
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load spec for {pkg_dir}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
        importlib.import_module(f"{mod_name}.skill")
    except BaseException:
        for k in [k for k in sys.modules if k == mod_name or k.startswith(f"{mod_name}.")]:
            del sys.modules[k]
        raise
    mod.path = pkg_dir
    return mod


def result_to_row(eid: str, task: str, res: TakeoverResult, *, pkg_hash: str) -> dict:
    v = verdict(res)
    return {
        "id": eid,
        "task": task,
        "pkg_hash": pkg_hash,
        "ok": v["ok"],
        "official": v["official"],
        "why": v["why"],
        "success": res.success,
        "official_score": round(res.official_score, 2),
        "fell": res.fell,
        "outcome": res.outcome,
        "tier": res.tier,
        "takeover_tick": res.takeover_tick,
        "handback_tick": res.handback_tick,
        "end_tick": res.end_tick,
        "teacher_ticks": res.teacher_ticks,
        "fallback_ticks": res.fallback_ticks,
        "sampled_ticks": res.sampled_ticks,
        "learn_loss": res.learn_loss,
        "handback_reason": res.handback_reason,
        "marks": res.marks,
        "notes": res.notes,
        "error": res.error,
    }


def run_episode(
    env: Any,
    policy: Any,
    planner: Any,
    pkg_dir: Path,
    eid: str,
    cfg: HumanoidDojoConfig,
    tcfg: TeacherConfig,
    *,
    ik_solver: Any = None,
) -> tuple[dict, TakeoverResult]:
    """Load pool root for `eid`, run `pkg_dir`, and return `(row, TakeoverResult)`."""
    task, pool, idx = parse_episode_id(eid)
    if env.public_task != task:
        raise ValueError(f"Env task {env.public_task!r} != episode task {task!r}")
    store = PoolStore(cfg.pool_dir, task, pool)
    root = store.load_root(idx)
    pkg = load_package(pkg_dir)
    res = run_takeover(
        env, policy, planner, pkg.run, root, tcfg, K=getattr(pkg, "K", {}),
        exec_steps=cfg.exec_steps, max_ticks=cfg.max_control_steps, ik_solver=ik_solver,
    )
    return result_to_row(eid, task, res, pkg_hash=package_hash(pkg_dir)), res


def run_round(
    env: Any,
    policy: Any,
    planner: Any,
    pkg_dir: Path,
    eids: list[str],
    cfg: HumanoidDojoConfig,
    tcfg: TeacherConfig,
    *,
    out_jsonl: Path | None = None,
    ik_solver: Any = None,
) -> list[dict]:
    """Evaluate `pkg_dir` across a sequence of pool episode IDs and optionally write JSONL rows."""
    rows: list[dict] = []
    for eid in eids:
        row, _ = run_episode(env, policy, planner, pkg_dir, eid, cfg, tcfg, ik_solver=ik_solver)
        rows.append(row)
        if out_jsonl is not None:
            out_jsonl.parent.mkdir(parents=True, exist_ok=True)
            with out_jsonl.open("a") as f:
                f.write(json.dumps(row) + "\n")
    return rows
