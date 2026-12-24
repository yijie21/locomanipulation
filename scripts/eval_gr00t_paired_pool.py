"""Evaluate GR00T-N1.7 on deterministic paired HumanoidDojo pool episodes."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import Counter
from contextlib import ExitStack, closing
from pathlib import Path
from statistics import fmean

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gr00t_policy_server import COSMOS_PATH, GrootPolicyClient
from priv_features import (
    ALL_TASKS,
    TASKS,
    build_state46_indices,
    compute_static_frac,
    live_frame,
    verify_official_success,
)

from locomani.bench.humanoiddojo.config import POOLS, HumanoidDojoConfig, TeacherConfig, deterministic_seed
from locomani.bench.humanoiddojo.env import HumanoidDojoEnv
from locomani.bench.humanoiddojo.handback import _is_fell
from locomani.bench.humanoiddojo.pools import candidate_seeds
from locomani.bench.humanoiddojo.stack import PersistentStack, _terminate_proc, _wait_for_socket

FALL_THRESHOLDS = TeacherConfig()
POLICY_PYTHON = "Isaac-GR00T/.venv/bin/python"


def summarize(rows):
    winners = [r["static_frac"] for r in rows if r["won"]]
    return dict(
        n_eps=len(rows), wins=len(winners), sr=len(winners) / len(rows),
        phase1_rate=fmean(r["max_stage"] >= 1 for r in rows),
        lift_rate=fmean(r["max_lift_m"] >= 0.08 for r in rows),
        fall_rate=fmean(r["fell"] for r in rows),
        mean_official_score=fmean(r["official_score"] for r in rows),
        mean_ticks=fmean(r["ticks"] for r in rows),
        winner_mean_static_frac=fmean(winners) if winners else None,
    )


def compare_paired(ctrl_report, treat_report):
    ctrl, treat = [
        {(r["task"], r["idx"], r["spatial_seed"]): r["won"] for r in report["episodes"]}
        for report in (ctrl_report, treat_report)
    ]
    n = len(ctrl)
    if not n or ctrl.keys() != treat.keys() or n != len(ctrl_report["episodes"]) or n != len(treat_report["episodes"]):
        raise ValueError("Expected identical, unique, nonempty paired episodes")
    counts = Counter((ctrl[k], treat[k]) for k in ctrl)
    ctrl_sr, treat_sr = fmean(ctrl.values()), fmean(treat.values())
    return dict(
        ctrl_sr=ctrl_sr, treat_sr=treat_sr, delta_sr=treat_sr - ctrl_sr,
        wins_both=counts[True, True], treat_only=counts[False, True],
        ctrl_only=counts[True, False], neither=counts[False, False],
    )


def rollout(args, env, policy, task, idx, seeds):
    start = time.monotonic()
    spatial_seed, ep_seed = seeds
    env.reset(spatial_seed=spatial_seed)
    indices43 = build_state46_indices(env.adapter.names, env.adapter.qa)
    states = []
    max_stage, max_lift_m, renders = 0, 0.0, 0
    for tick in range(args.max_ticks):
        state46 = live_frame(env, indices43, None)["state46"]
        offset = tick % args.exec_steps
        if offset == 0:
            rgb = env.render_ego_rgb()
            seed = deterministic_seed("gr00t_paired_eval", task, args.pool, idx, ep_seed, tick)
            chunk = policy.predict(rgb, state46, env.instruction, seed=seed, noise_scale=1.0)
            renders += 1
        progress = env.step_50hz(chunk[offset])
        max_stage = max(max_stage, int(progress["stage"]))
        max_lift_m = max(max_lift_m, float(env.view.target()["lift_m"]))
        states.append(state46)
        fell = _is_fell(env, FALL_THRESHOLDS)
        if fell or progress["success"]:
            break
    won, official_score = verify_official_success(env)
    return dict(
        task=task, idx=idx, spatial_seed=spatial_seed, ep_seed=ep_seed, won=won, official_score=official_score,
        max_stage=max_stage, max_lift_m=max_lift_m, fell=fell, ticks=len(states), renders=renders,
        static_frac=compute_static_frac(states), wall_s=time.monotonic() - start,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--tasks", nargs="+", choices=ALL_TASKS, default=list(TASKS))
    p.add_argument("--pool", choices=("P", "A", "S"), default="S")
    p.add_argument("--episodes-per-task", type=int, default=10)
    p.add_argument("--start-index", type=int, default=0)
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--max-ticks", type=int, default=3500, help="50 Hz ticks (default 3500, official limit 9000)")
    p.add_argument("--exec-steps", type=int, default=10)
    p.add_argument("--cosmos-path", default=COSMOS_PATH)
    p.add_argument("--policy-python", default=POLICY_PYTHON)
    p.add_argument("--eval-config", default=HumanoidDojoConfig.eval_config)
    args = p.parse_args()
    end = args.start_index + args.episodes_per_task
    if not 0 <= args.start_index < end <= POOLS[args.pool][1]:
        p.error("Episode range must be nonempty and fit the pool")
    if not 1 <= args.exec_steps <= 40 or args.max_ticks < 1:
        p.error("Require 1–40 execution steps and positive max ticks")

    path = args.out_dir / "paired_eval_results.json"
    settings = dict(checkpoint=str(args.checkpoint.resolve()), pool=args.pool, max_ticks=args.max_ticks,
                    exec_steps=args.exec_steps)
    pending = {(t, i): candidate_seeds(t, args.pool, i) for t in args.tasks for i in range(args.start_index, end)}
    rows = []
    tmp = path.with_suffix(".tmp")
    if path.exists():
        saved = json.loads(path.read_text())
        if any(saved[k] != v for k, v in settings.items()):
            p.error("Saved evaluation settings differ")
        rows = saved["episodes"]
        for row in rows:
            if pending.pop((row["task"], row["idx"]), None) != (row["spatial_seed"], row["ep_seed"]):
                p.error("Unexpected or duplicate saved episode")
        if not pending:
            return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with ExitStack() as resources:
        work = Path(resources.enter_context(tempfile.TemporaryDirectory(dir="/tmp")))
        sock = work / "policy.sock"
        cfg = HumanoidDojoConfig(
            render=True, exec_steps=args.exec_steps, max_control_steps=args.max_ticks,
            eval_config=args.eval_config, render_socket=str(work / "render.sock"),
        )
        stack = PersistentStack(cfg, checkpoint=None, gpu=args.gpu, start_renderer=True, start_policy=False)
        resources.callback(stack.close)
        stack.start()
        cmd = [
            args.policy_python, Path(__file__).with_name("gr00t_policy_server.py"),
            "--checkpoint", args.checkpoint, "--cosmos-path", args.cosmos_path, "--socket", sock,
        ]
        log = args.out_dir / "gr00t_policy.log"
        with log.open("w") as stream:
            proc = subprocess.Popen(
                cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(args.gpu), "PYTHONPATH": ""},
                stdout=stream, stderr=subprocess.STDOUT,
            )
        resources.callback(_terminate_proc, proc)
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        _wait_for_socket(sock, proc, log, 600, "GR00T")
        policy = resources.enter_context(closing(GrootPolicyClient(sock)))
        for task in args.tasks:
            indices = [i for t, i in pending if t == task]
            if not indices:
                continue
            with closing(HumanoidDojoEnv(cfg, task)) as env:
                for idx in indices:
                    rows.append(rollout(args, env, policy, task, idx, pending.pop((task, idx))))
                    per_task = {t: summarize([r for r in rows if r["task"] == t]) for t in {r["task"] for r in rows}}
                    report = dict(settings, complete=not pending, overall=summarize(rows), per_task=per_task, episodes=rows)
                    tmp.write_text(json.dumps(report, indent=2))
                    tmp.replace(path)


if __name__ == "__main__":
    main()
