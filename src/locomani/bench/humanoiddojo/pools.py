"""Disjoint P/A/S student failure pool store and builder for HumanoidDojo warehouse tasks.

Pools are strictly isolated by deterministic spatial/policy seed hashing (`P`, `A`, `S`) and
refuse official evaluation splits (`E`, `eval_official`) at every entry point.
"""

from __future__ import annotations

import hashlib
import json
import pickle
from pathlib import Path
from typing import Any

from locomani.bench.humanoiddojo.config import (
    POOLS,
    HumanoidDojoConfig,
    TeacherConfig,
    check_pool_letter,
    check_task_id,
    deterministic_seed,
)
from locomani.bench.humanoiddojo.handback import Root, find_root

SPATIAL_TAG = "humanoiddojo_rsi_spatial_v1"
POLICY_TAG = "humanoiddojo_rsi_policy_v1"


def candidate_seeds(public_task: str, pool: str, candidate_idx: int) -> tuple[int, int]:
    """Return disjoint `(spatial_seed, ep_seed)` for candidate `candidate_idx` of `(public_task, pool)`."""
    task = check_task_id(public_task)
    letter = check_pool_letter(pool)
    first, _ = POOLS[letter]
    slot = first + int(candidate_idx)
    spatial = deterministic_seed(SPATIAL_TAG, task, letter, slot)
    ep = deterministic_seed(POLICY_TAG, task, letter, slot)
    return spatial, ep


def episode_id(public_task: str, pool: str, index: int) -> str:
    return f"{check_task_id(public_task)}/{check_pool_letter(pool)}/{int(index)}"


def parse_episode_id(eid: str) -> tuple[str, str, int]:
    parts = str(eid).split("/")
    if len(parts) != 3:
        raise ValueError(f"Expected '<task>/<pool>/<idx>', got {eid!r}")
    return check_task_id(parts[0]), check_pool_letter(parts[1]), int(parts[2])


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class PoolStore:
    """On-disk store for one `(public_task, pool)` failure pool."""

    def __init__(self, pool_dir: str | Path, public_task: str, pool: str):
        self.task = check_task_id(public_task)
        self.pool = check_pool_letter(pool)
        self.root_dir = Path(pool_dir) / self.task / self.pool
        self.roots_dir = self.root_dir / "roots"
        self.entries_path = self.root_dir / "entries.jsonl"
        self.meta_path = self.root_dir / "meta.json"

    def entries(self) -> list[dict]:
        if not self.entries_path.is_file():
            return []
        return [json.loads(line) for line in self.entries_path.read_text().splitlines() if line.strip()]

    def meta(self) -> dict:
        if not self.meta_path.is_file():
            return {"task": self.task, "pool": self.pool, "next_candidate": 0, "walked": 0}
        return json.loads(self.meta_path.read_text())

    def append_root(self, root: Root, *, student_label: str, exec_steps: int) -> dict:
        self.roots_dir.mkdir(parents=True, exist_ok=True)
        existing = self.entries()
        idx = len(existing)
        blob = pickle.dumps(root, protocol=pickle.HIGHEST_PROTOCOL)
        sha = _sha256_bytes(blob)
        rel = f"roots/{idx:04d}.pkl"
        (self.root_dir / rel).write_bytes(blob)
        row = {
            "id": episode_id(self.task, self.pool, idx),
            "task": self.task,
            "pool": self.pool,
            "index": idx,
            "spatial_seed": int(root.spatial_seed),
            "ep_seed": int(root.ep_seed),
            "tick": int(root.tick),
            "student_label": student_label,
            "exec_steps": int(exec_steps),
            "student_outcome": root.student_outcome,
            "student_steps": int(root.student_steps),
            "root_file": rel,
            "sha256": sha,
        }
        with self.entries_path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        return row

    def save_meta(self, meta: dict) -> None:
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.meta_path.write_text(json.dumps(meta, indent=2) + "\n")

    def load_root(self, index: int) -> Root:
        rows = self.entries()
        if index < 0 or index >= len(rows):
            raise IndexError(f"Pool {self.task}/{self.pool} has {len(rows)} entries; requested {index}")
        row = rows[index]
        blob = (self.root_dir / row["root_file"]).read_bytes()
        if _sha256_bytes(blob) != row["sha256"]:
            raise ValueError(f"Corrupted root pickle for {row['id']}")
        root = pickle.loads(blob)
        if root.public_task != self.task or root.pool != self.pool:
            raise ValueError(f"Root identity mismatch for {row['id']}")
        return root


def build_pool(
    env: Any,
    policy: Any,
    cfg: HumanoidDojoConfig,
    tcfg: TeacherConfig,
    *,
    pool: str,
    target_count: int,
    max_candidates: int = 200,
) -> dict:
    """Walk deterministic `(spatial_seed, ep_seed)` candidates and store failed episodes as takeover roots."""
    store = PoolStore(cfg.pool_dir, env.public_task, pool)
    meta = store.meta()
    next_cand = int(meta.get("next_candidate", 0))
    walked = int(meta.get("walked", 0))
    successes = int(meta.get("student_successes", 0))
    added = 0

    while len(store.entries()) < target_count and (next_cand - int(meta.get("next_candidate", 0))) < max_candidates:
        spatial_seed, ep_seed = candidate_seeds(env.public_task, pool, next_cand)
        root = find_root(
            env, policy, tcfg, pool=pool, pool_index=len(store.entries()),
            spatial_seed=spatial_seed, ep_seed=ep_seed, exec_steps=cfg.exec_steps, max_ticks=cfg.max_control_steps,
        )
        next_cand += 1
        walked += 1
        if root is None:
            successes += 1
        else:
            store.append_root(root, student_label=cfg.student_label, exec_steps=cfg.exec_steps)
            added += 1
        store.save_meta(
            {
                "task": env.public_task,
                "pool": pool,
                "student_label": cfg.student_label,
                "exec_steps": cfg.exec_steps,
                "next_candidate": next_cand,
                "walked": walked,
                "student_successes": successes,
                "failures_stored": len(store.entries()),
            }
        )
    return store.meta() | {"added": added}
