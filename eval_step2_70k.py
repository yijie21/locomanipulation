"""Zero-Leakage Paired Blind eval_official Evaluator for Step 2 Fine-Tuned 70k Checkpoint.

Evaluates 12 tasks x 30 eval_official episodes = 360 blind episodes (12 balanced shards across 5 GPUs):
  - 6 Target Tier-B Tasks (180 blind episodes: 20 nominal scene_00..19 + 10 perturbed OOD scene_00..09 per task)
  - 6 Untargeted Anchor Tasks (1 per category, 180 blind episodes) to audit zero catastrophic forgetting!

Uses 100% identical policy_seed and stance_offset as Step 1 run_70k_eval_official.py for exact paired comparison,
with ZERO Agent calls, ZERO SAM 3, ZERO VLM, ZERO online Critic, and ZERO simulator rewinds!
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import argparse
import hashlib
import json
import random
import socket
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

MVP = Path("/wuji-vefps-D/wuji-il/yijie/locoman_mvp")
REF_DIR = MVP / "evals_v5_36tasks/e1e_70000_20261212"
sys.path.insert(0, str(MVP / "code"))
sys.path.insert(0, str(MVP / "code_v2"))
sys.path.insert(0, str(MVP / "code_v3"))
sys.path.insert(0, str(MVP / "code_v4"))
sys.path.insert(0, str(MVP / "code_v5_36tasks"))
sys.path.insert(0, str(REF_DIR))
sys.path.insert(0, str(REF_DIR / "official"))
sys.path.insert(0, str(REF_DIR / "upstream"))

import g1_sonic_config  # noqa: F401
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.policy.gr00t_policy import Gr00tPolicy
from eval.sync_eval_mujoco_gr00t.scoring import checker_for

import locoman_36tasks_env
from locoman_36tasks_env import THIRTY_SIX_SPECS, LocoMan36TasksEnv
from flow_steerer_6cat import Gr00tFlowSteerer
from sonic_latent_manifold import build_or_load_sonic_manifold
from scriptfree_6cat_runner import deterministic_stance_perturbation
import agent_guided_36tasks_runner as runner36

TARGET_6_TASKS = [
    "Upper-Body-Manipulation/task6",
    "Postural-Adaptation/task5",
    "Postural-Adaptation/task6",
    "Whole-Body-Coordination/task2",
    "Long-Horizon-Execution/task3",
    "Long-Horizon-Execution/task2",
]

ANCHOR_6_TASKS = [
    "Lower-Body-Control/task6",
    "Upper-Body-Manipulation/task3",
    "Bimanual-Coordination/task4",
    "Postural-Adaptation/task4",
    "Whole-Body-Coordination/task6",
    "Long-Horizon-Execution/task6",
]

ALL_12_EVAL_TASKS = TARGET_6_TASKS + ANCHOR_6_TASKS


def det_seed(*parts: Any) -> int:
    return int(hashlib.sha256(json.dumps(parts).encode("utf-8")).hexdigest()[:8], 16) % (2**31)


class OfficialJudge:
    def __init__(self, env: LocoMan36TasksEnv) -> None:
        self.checker = checker_for(env.task_id)(env.mjModel, hold_seconds=0.0)
        self.falls = 0
        self.stop: str | None = None
        self.stop_step: int | None = None
        self.r: dict[str, Any] = {}
        self.update(env)

    def update(self, env: LocoMan36TasksEnv) -> None:
        if self.stop is not None:
            return
        d = env.mjData
        r = self.r = self.checker.evaluate(d, env.step_50hz * 0.02)
        if env.step_50hz == 0:
            return
        fell = (not getattr(self.checker, "handles_fall_detection", False)) and (
            float(d.xpos[env._pelvis_id, 2]) < 0.40 or float(d.xmat[env._pelvis_id, 8]) < 0.25
        )
        self.falls = (self.falls + 1) if fell else 0
        if r.get("failure"):
            self.stop = "task_failure"
            self.stop_step = int(env.step_50hz)
        elif r.get("success"):
            self.stop = "success"
            self.stop_step = int(env.step_50hz)
        elif self.falls >= 25:
            self.stop = "robot_fell"
            self.stop_step = int(env.step_50hz)
        elif env.step_50hz >= int(env.spec["max_steps_50hz"]):
            self.stop = "timeout"
            self.stop_step = int(env.step_50hz)

    def summary(self) -> dict[str, Any]:
        return {
            "official_success": self.stop == "success",
            "official_stop": self.stop or "v5_fall_cutoff",
            "official_step": self.stop_step,
            "official_score": float(self.r.get("score", 0.0)),
            "official_max": float(self.r.get("max_score", 1.0)),
            "official_norm_score": float(self.r.get("normalized_score", 0.0)),
            "completed_steps": int(self.r.get("completed_steps", 0)),
            "total_steps": int(self.r.get("total_steps", 1)),
            "stages": self.r.get("step_results", []),
            "initial_goal": bool(self.r.get("initial_goal_satisfied", False)),
        }


def build_360_jobs() -> list[dict[str, Any]]:
    """Partition 360 episodes across 12 balanced shards (splitting Long-Horizon/task2 across shards 0 & 1)."""
    buckets: list[list[tuple[str, int, str]]] = [[] for _ in range(12)]
    lh2_eps = [("Long-Horizon-Execution/task2", s, "nominal") for s in range(20)] + [
        ("Long-Horizon-Execution/task2", s, "perturbed") for s in range(10)
    ]
    for i, ep in enumerate(lh2_eps):
        buckets[0 if i < 15 else 1].append(ep)

    # Pair shards 0 & 1 with the two shortest tasks (14s & 13s) so every shard has ~equal duration
    short_pair = ["Lower-Body-Control/task6", "Postural-Adaptation/task4"]
    for sh_i, tid_s in enumerate(short_pair):
        for s in range(15):
            buckets[sh_i].append((tid_s, s, "nominal"))
    # Remaining half of those two short tasks go into shard 2!
    for tid_s in short_pair:
        for s in range(15, 20):
            buckets[2].append((tid_s, s, "nominal"))
        for s in range(10):
            buckets[2].append((tid_s, s, "perturbed"))

    rem_9 = [t for t in ALL_12_EVAL_TASKS if t not in ("Long-Horizon-Execution/task2", *short_pair)]
    assert len(rem_9) == 9
    for idx_r, tid in enumerate(rem_9):
        sh = 3 + idx_r
        for s in range(20):
            buckets[sh].append((tid, s, "nominal"))
        for s in range(10):
            buckets[sh].append((tid, s, "perturbed"))

    jobs: list[dict[str, Any]] = []
    jid = 0
    for sh_idx, ep_list in enumerate(buckets):
        for tid, sc, suite in ep_list:
            offset = deterministic_stance_perturbation(sc, pert_seed=0, pert_scale=1.0) if suite == "perturbed" else (0.0, 0.0, 0.0)
            jobs.append({
                "job_id": jid,
                "shard_idx": sh_idx,
                "task_id": tid,
                "group": "target_tierB" if tid in TARGET_6_TASKS else "anchor_holdout",
                "category": THIRTY_SIX_SPECS[tid]["category"],
                "scene_idx": sc,
                "suite": suite,
                "pert_seed": 0,
                "stance_offset": [round(float(x), 6) for x in offset],
                "policy_seed": det_seed("eval_official_70k", tid, sc, suite, 0),
                "in_r0_r3_720": bool(sc < 10),
            })
            jid += 1
    assert len(jobs) == 360, f"Expected 360 jobs, got {len(jobs)}"
    return jobs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runtime-ckpt", type=Path, required=True)
    ap.add_argument("--shard-idx", type=int, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    assert 0 <= args.shard_idx < 12
    my_jobs = [j for j in build_360_jobs() if j["shard_idx"] == args.shard_idx]
    shard_out = args.out_dir / "shards" / f"shard_{args.shard_idx:02d}.jsonl"
    shard_out.parent.mkdir(parents=True, exist_ok=True)

    done_ids: set[int] = set()
    if shard_out.exists():
        for ln in shard_out.read_text().splitlines():
            if ln.strip():
                done_ids.add(int(json.loads(ln)["job_id"]))

    manifold = build_or_load_sonic_manifold(MVP / "checkpoints/sonic_manifold_basis.npz")
    policy = Gr00tPolicy(
        embodiment_tag=EmbodimentTag.UNITREE_G1_SONIC,
        model_path=str(args.runtime_ckpt),
        device="cuda:0",
    )
    steerer = Gr00tFlowSteerer(policy, manifold=manifold)
    host = socket.gethostname()
    gpu_vis = os.environ.get("CUDA_VISIBLE_DEVICES", "0")

    try:
        for idx_local, j in enumerate(my_jobs):
            if j["job_id"] in done_ids:
                continue
            t0 = time.time()
            env = LocoMan36TasksEnv(task_id=j["task_id"], scene_idx=int(j["scene_idx"]), split="eval_official", render_dual=False)
            native_step = env.step
            reset_orig = env.reset
            stats: dict[str, Any] = {}
            judge_holder: list[OfficialJudge] = []

            def on_reset(**kw):
                obs_r = reset_orig(**kw)
                judge_holder.clear()
                judge_holder.append(OfficialJudge(env))
                return obs_r

            def on_step(a, render_obs=True):
                obs_s, info_s, done_leg, reason_leg = native_step(a, render_obs=render_obs)
                jg = judge_holder[0]
                jg.update(env)
                if done_leg and "legacy_outcome" not in stats:
                    stats["legacy_outcome"] = reason_leg
                    stats["legacy_step"] = int(env.step_50hz)
                both_latched = ("legacy_outcome" in stats and jg.stop is not None) or (reason_leg == "fall_down")
                return obs_s, info_s, both_latched, reason_leg

            env.reset = on_reset
            env.step = on_step

            pseed = int(j["policy_seed"])
            random.seed(pseed)
            np.random.seed(pseed)
            torch.manual_seed(pseed)

            off_tup = tuple(j["stance_offset"]) if j["suite"] == "perturbed" else None
            res = runner36.run_single_episode_36(
                env=env,
                steerer=steerer,
                manifold=manifold,
                mode="baseline",
                stance_offset=off_tup,
                pert_seed=0,
                critic=None,
                agent=None,
            )
            jg_sum = judge_holder[0].summary()
            leg_out = stats.get("legacy_outcome", res["outcome"])
            leg_succ = bool(leg_out == "success")
            wall_s = round(time.time() - t0, 2)

            rec = dict(
                **j,
                host=host,
                gpu=gpu_vis,
                legacy_success=leg_succ,
                legacy_outcome=leg_out,
                legacy_step=int(stats.get("legacy_step", env.step_50hz)),
                fall_v5=bool(res["outcome"] == "fall_down"),
                fall_official=bool(jg_sum["official_stop"] == "robot_fell"),
                steps_50hz=int(env.step_50hz),
                wall_s=wall_s,
                **jg_sum,
            )
            with shard_out.open("a", encoding="utf-8") as fp:
                fp.write(json.dumps(rec, ensure_ascii=False) + "\n")

            print(
                f"[EvalStep2 Shard {args.shard_idx:02d} | {idx_local+1:2d}/{len(my_jobs):2d}] {j['task_id']:32s} s{j['scene_idx']:02d} {j['suite']:9s} -> "
                f"off={str(rec['official_success']):5s} ({rec['official_score']:.1f}/{int(rec['official_max'])}) leg={str(rec['legacy_success']):5s} ({wall_s:.1f}s)",
                flush=True,
            )
            env.reset = reset_orig
            env.step = native_step
            env.close()
    finally:
        locoman_36tasks_env._cleanup_cached_renderers_36()
    print(f"[EvalStep2 Shard {args.shard_idx:02d}] COMPLETED ALL {len(my_jobs)} JOBS!", flush=True)


if __name__ == "__main__":
    main()
