"""Zero-Leakage Full 36-Task Official Blind Evaluation for LocoMan checkpoint-70000.

Evaluates strictly on split="eval_official" (official zero-overlap test scenes):
  - All 20 official nominal scenes: scene_00 .. scene_19 (36 x 20 = 720 episodes)
  - Official perturbed OOD scenes matching R0..R3 protocol: scene_00 .. scene_09 (36 x 10 = 360 episodes)
  Total = 1,080 blind episodes across all 36 tasks (simultaneously covers full 20-scene official benchmark
  AND exact 720-episode R0..R3 apples-to-apples protocol!).

Records BOTH Official LocoMan Scorer (official_success, official_score, official_max, step_results)
AND V5 Legacy Scorer (legacy_success), latching each independently without censoring the other.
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

import mujoco as mj
import numpy as np
import torch

MVP = Path("/wuji-vefps-D/wuji-il/yijie/locoman_mvp")
REF_DIR = MVP / "evals_v5_36tasks/e1e_70000_20261212"
sys.path.insert(0, str(REF_DIR / "upstream"))
sys.path.insert(0, str(REF_DIR / "official"))
sys.path.insert(0, str(REF_DIR))
sys.path.insert(0, str(MVP / "code_v5_36tasks"))
sys.path.insert(0, str(MVP / "code_v4"))
sys.path.insert(0, str(MVP / "code_v3"))
sys.path.insert(0, str(MVP / "code_v2"))
sys.path.insert(0, str(MVP / "code"))

import g1_sonic_config  # noqa: F401
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.policy.gr00t_policy import Gr00tPolicy
from eval.sync_eval_mujoco_gr00t.scoring import checker_for

import locoman_36tasks_env
from locoman_36tasks_env import ALL_36_TASKS, THIRTY_SIX_SPECS, LocoMan36TasksEnv
from flow_steerer_6cat import Gr00tFlowSteerer
from sonic_latent_manifold import build_or_load_sonic_manifold
from scriptfree_6cat_runner import deterministic_stance_perturbation
import agent_guided_36tasks_runner as runner36


RUNTIME_70K = Path("/wuji-vefps-D/wuji-il/yijie/locoman_mvp/checkpoints/locoman_official/runtime/locoman/gr00t/166cd28a293f5ce8")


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


def build_all_1080_jobs() -> list[dict[str, Any]]:
    """Build all 1,080 eval_official jobs sorted in zig-zag duration-balanced order across 13 shards."""
    # Sort 36 tasks by max_steps_50hz descending for balanced sharding
    sorted_tasks = sorted(ALL_36_TASKS, key=lambda t: (-THIRTY_SIX_SPECS[t]["max_steps_50hz"], t))
    jobs: list[dict[str, Any]] = []
    # Separate Long-Horizon-Execution/task2 across shard 0 and shard 12 (15 eps each),
    # and distribute the remaining 35 tasks across shards 0..11 in zig-zag order!
    other_tasks = [t for t in sorted_tasks if t != "Long-Horizon-Execution/task2"]
    buckets: list[list[tuple[str, int, str]]] = [[] for _ in range(13)]

    # Split Long-Horizon-Execution/task2 (30 eps: 20 nominal + 10 perturbed) evenly between shard 0 and shard 12
    lh2_eps = [( "Long-Horizon-Execution/task2", s, "nominal") for s in range(20)] + [
        ("Long-Horizon-Execution/task2", s, "perturbed") for s in range(10)
    ]
    for idx_e, item in enumerate(lh2_eps):
        buckets[0 if idx_e < 15 else 12].append(item)

    # Zig-zag the remaining 35 tasks across shards 1..11 (and 2 short tasks to shards 0 & 12)
    # Specifically, assign 3 tasks each to shards 1..11 (33 tasks), and 1 short task each to shard 0 and shard 12 (2 tasks = 35 tasks!)
    short_two = other_tasks[-2:]
    main_33 = other_tasks[:-2]
    for tid_s, sh_target in zip(short_two, (0, 12)):
        for s in range(20):
            buckets[sh_target].append((tid_s, s, "nominal"))
        for s in range(10):
            buckets[sh_target].append((tid_s, s, "perturbed"))

    K = 11  # shards 1..11
    for idx_t, tid in enumerate(main_33):
        row = idx_t // K
        col = (idx_t % K) if (row % 2 == 0) else (K - 1 - (idx_t % K))
        sh = 1 + col
        for s in range(20):
            buckets[sh].append((tid, s, "nominal"))
        for s in range(10):
            buckets[sh].append((tid, s, "perturbed"))

    job_id = 0
    for sh_idx, ep_list in enumerate(buckets):
        for tid, sc, suite in ep_list:
            t_idx = int(THIRTY_SIX_SPECS[tid]["task_index"])
            offset = (
                deterministic_stance_perturbation(sc, pert_seed=0, pert_scale=1.0)
                if suite == "perturbed"
                else (0.0, 0.0, 0.0)
            )
            jobs.append({
                "job_id": job_id,
                "shard_idx": sh_idx,
                "task_id": tid,
                "category": THIRTY_SIX_SPECS[tid]["category"],
                "scene_idx": sc,
                "suite": suite,
                "pert_seed": 0,
                "stance_offset": [round(float(x), 6) for x in offset],
                "policy_seed": det_seed("eval_official_70k", tid, sc, suite, 0),
                "in_r0_r3_720": bool(sc < 10),
            })
            job_id += 1
    assert len(jobs) == 1080, f"Expected 1080 jobs, got {len(jobs)}"
    return jobs


def run_smoke_test() -> None:
    print("[Smoke70k] Testing all 36 tasks on split=eval_official + OfficialJudge...", flush=True)
    for tid in ALL_36_TASKS:
        env = LocoMan36TasksEnv(task_id=tid, scene_idx=0, split="eval_official", render_dual=False)
        env.reset(settle_ticks=5)
        jg = OfficialJudge(env)
        leg_s, _ = env.check_task_success(fell=False)
        assert not leg_s, f"Legacy false positive at t=0 on {tid}"
        assert not jg.summary()["official_success"], f"Official false positive at t=0 on {tid}"
    print("[Smoke70k] Loading checkpoint-70000 onto cuda:0 and running 15 closed-loop steps...", flush=True)
    manifold = build_or_load_sonic_manifold(MVP / "checkpoints/sonic_manifold_basis.npz")
    policy = Gr00tPolicy(
        embodiment_tag=EmbodimentTag.UNITREE_G1_SONIC,
        model_path=str(RUNTIME_70K),
        device="cuda:0",
    )
    steerer = Gr00tFlowSteerer(policy, manifold=manifold)
    env = LocoMan36TasksEnv(task_id="Lower-Body-Control/task4", scene_idx=0, split="eval_official", render_dual=False)
    obs = env.reset(settle_ticks=30)
    chunks, _ = steerer.sample_flow_chunks(obs, num_particles=1, apply_fsq=False)
    assert chunks.shape == (1, 40, 66) and np.isfinite(chunks).all()
    jg = OfficialJudge(env)
    for k in range(15):
        obs, _, _, _ = env.step(chunks[0, k], render_obs=(k == 9))
        jg.update(env)
    locoman_36tasks_env._cleanup_cached_renderers_36()
    print("[Smoke70k] ALL 36 TASKS + CHECKPOINT-70000 CLOSED-LOOP SMOKE TEST PASSED!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-idx", type=int, default=-1)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--smoke-only", action="store_true")
    args = ap.parse_args()

    if args.smoke_only:
        run_smoke_test()
        return

    assert 0 <= args.shard_idx < 13, f"Invalid shard_idx {args.shard_idx}"
    all_jobs = build_all_1080_jobs()
    my_jobs = [j for j in all_jobs if j["shard_idx"] == args.shard_idx]
    shard_out = args.out_dir / "shards" / f"shard_{args.shard_idx:02d}.jsonl"
    shard_out.parent.mkdir(parents=True, exist_ok=True)

    done_ids: set[int] = set()
    if shard_out.exists():
        for ln in shard_out.read_text().splitlines():
            if ln.strip():
                try:
                    done_ids.add(int(json.loads(ln)["job_id"]))
                except Exception:
                    pass

    manifold = build_or_load_sonic_manifold(MVP / "checkpoints/sonic_manifold_basis.npz")
    policy = Gr00tPolicy(
        embodiment_tag=EmbodimentTag.UNITREE_G1_SONIC,
        model_path=str(RUNTIME_70K),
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
            env = LocoMan36TasksEnv(
                task_id=j["task_id"],
                scene_idx=int(j["scene_idx"]),
                split="eval_official",
                render_dual=False,
            )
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
                # Stop only when BOTH scorers have latched an outcome (or on immediate fall_down)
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
                "[Shard %02d | %2d/%2d] %-34s s%02d %-9s -> off=%-5s (score=%.2f/%d) leg=%-5s steps=%4d (%.1fs)"
                % (
                    args.shard_idx,
                    idx_local + 1,
                    len(my_jobs),
                    j["task_id"],
                    j["scene_idx"],
                    j["suite"],
                    rec["official_success"],
                    rec["official_score"],
                    int(rec["official_max"]),
                    rec["legacy_success"],
                    rec["steps_50hz"],
                    wall_s,
                ),
                flush=True,
            )
            env.reset = reset_orig
            env.step = native_step
            env.close()
    finally:
        locoman_36tasks_env._cleanup_cached_renderers_36()
    print("[Shard %02d] COMPLETED ALL %d JOBS!" % (args.shard_idx, len(my_jobs)), flush=True)


if __name__ == "__main__":
    main()
