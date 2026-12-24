"""Collect GR00T failure roots and natural wins on independent training resets."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from contextlib import ExitStack, closing
from pathlib import Path
from statistics import fmean

import numpy as np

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

from locomani.bench.humanoiddojo.config import HumanoidDojoConfig, TeacherConfig, deterministic_seed
from locomani.bench.humanoiddojo.env import HumanoidDojoEnv
from locomani.bench.humanoiddojo.handback import _is_fell
from locomani.bench.humanoiddojo.stack import PersistentStack, _terminate_proc, _wait_for_socket

FALL_THRESHOLDS = TeacherConfig()
POLICY_PYTHON = "Isaac-GR00T/.venv/bin/python"


def update_progress(best, r):
    if not best:
        best.update(r, last_progress=0)
    if r["stage"] > best["stage"]:
        best.update(stage=r["stage"], last_progress=r["tick"])
    if r["box_to_goal_xy"] <= best["box_to_goal_xy"] - 0.05:
        best.update(box_to_goal_xy=r["box_to_goal_xy"], last_progress=r["tick"])
    if r["box_lift_m"] >= best["box_lift_m"] + 0.04:
        best.update(box_lift_m=r["box_lift_m"], last_progress=r["tick"])
    if best["stage"] == 0 and r["pelvis_to_box_xy"] <= best["pelvis_to_box_xy"] - 0.05:
        best.update(pelvis_to_box_xy=r["pelvis_to_box_xy"], last_progress=r["tick"])
    if best["stage"] == 0 and "hand_to_box" in r and r["hand_to_box"] <= best.get("hand_to_box", float("inf")) - 0.04:
        best.update(hand_to_box=r["hand_to_box"], last_progress=r["tick"])
    return best["last_progress"]


def detect_failure_tick(records: list[dict]) -> tuple[int, str]:
    for key, reason in (("fell", "fall"), ("fatal", "fatal")):
        for r in records:
            if r[key]:
                return r["tick"], reason
    peak = max(records, key=lambda r: r["box_lift_m"])
    if peak["box_lift_m"] >= 0.08:
        for r in records:
            if r["tick"] > peak["tick"] and r["box_lift_m"] < -0.15:
                return r["tick"], "drop"
    best = {}
    for r in records:
        update_progress(best, r)
    return best["last_progress"], "stall"


def rollout(args, env, policy, task, idx, seeds):
    spatial_seed, ep_seed = seeds
    env.reset(spatial_seed=spatial_seed)
    goal_xy = env.view.goal()["pos"][:2]
    indices = build_state46_indices(env.adapter.names, env.adapter.qa)
    actions, states, records = [], [], []
    best, peak, drop_ticks = {}, -float("inf"), 0
    for tick in range(args.max_ticks):
        state = live_frame(env, indices, None)["state46"]
        offset = tick % args.exec_steps
        if offset == 0:
            seed = deterministic_seed("gr00t_train_collect", task, idx, ep_seed, tick)
            chunk = policy.predict(env.render_ego_rgb(), state, env.instruction, seed=seed, noise_scale=1.0)
        progress = env.step_50hz(chunk[offset])
        actions.append(chunk[offset])
        states.append(state)
        fell = _is_fell(env, FALL_THRESHOLDS)
        box = env.view.target()
        lift = float(box["lift_m"])
        hand_to_box = float(
            min(
                np.linalg.norm(env.wrist_pose("left")["palm"] - box["pos"]),
                np.linalg.norm(env.wrist_pose("right")["palm"] - box["pos"]),
            )
        )
        records.append(
            dict(
                tick=tick + 1,
                fell=fell,
                fatal=bool(progress.get("fatal")),
                stage=int(progress["stage"]),
                box_lift_m=lift,
                box_to_goal_xy=float(np.linalg.norm(box["pos"][:2] - goal_xy)),
                pelvis_to_box_xy=float(np.linalg.norm(env.view.pelvis()["pos"][:2] - box["pos"][:2])),
                hand_to_box=hand_to_box,
            )
        )
        last = update_progress(best, records[-1])
        peak = max(peak, lift)
        drop_ticks = drop_ticks + 1 if peak >= 0.08 and lift < -0.15 else 0
        if fell or progress["success"] or progress.get("fatal") or 0 < args.drop_stop_ticks <= drop_ticks:
            break
        if tick + 1 >= args.min_ticks_before_stall_stop and 0 < args.stall_stop_ticks <= tick + 1 - last:
            break

    won, score = verify_official_success(env)
    static = compute_static_frac(states)
    arrays = dict(actions=np.asarray(actions, np.float32), states46=np.asarray(states, np.float32))
    common = dict(spatial_seed=spatial_seed, ep_seed=ep_seed, static_frac=static)
    meta = dict(task=task, idx=idx, official_score=score, max_stage=best["stage"], max_lift_m=peak, fell=fell, **common)
    folder = args.out_dir / ("self_winners" if won else "roots")
    folder.mkdir(parents=True, exist_ok=True)
    if won:
        t_fail = fail_reason = root_file = None
        np.savez_compressed(folder / f"{task}_w{idx:04d}.npz", **arrays, **common, score=score, source="gr00t_self_win")
    else:
        t_fail, fail_reason = detect_failure_tick(records)
        root_file = f"roots/{task}_f{idx:04d}.npz"
        np.savez_compressed(args.out_dir / root_file, **arrays, **meta, t_fail=t_fail, fail_reason=fail_reason)
    return dict(**meta, won=won, ticks=len(records), t_fail=t_fail, fail_reason=fail_reason, root_file=root_file)


def summarize(rows):
    failures = [r for r in rows if not r["won"]]
    wins = len(rows) - len(failures)
    return dict(
        n_eps=len(rows),
        wins=wins,
        sr=wins / len(rows),
        failures=len(failures),
        phase1_rate=fmean(r["max_stage"] >= 1 for r in rows),
        lift_rate=fmean(r["max_lift_m"] >= 0.08 for r in rows),
        fall_rate=fmean(r["fell"] for r in rows),
        fail_reasons=Counter(r["fail_reason"] for r in failures),
        mean_ticks=fmean(r["ticks"] for r in rows),
        mean_t_fail=fmean(r["t_fail"] for r in failures) if failures else None,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--tasks", nargs="+", choices=ALL_TASKS, default=list(TASKS))
    p.add_argument("--episodes-per-task", type=int, default=60)
    p.add_argument("--start-index", type=int, default=0)
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--max-ticks", type=int, default=2500)
    p.add_argument("--exec-steps", type=int, default=10)
    p.add_argument("--stall-stop-ticks", type=int, default=500)
    p.add_argument("--min-ticks-before-stall-stop", type=int, default=600)
    p.add_argument("--drop-stop-ticks", type=int, default=100)
    p.add_argument("--cosmos-path", default=COSMOS_PATH)
    p.add_argument("--policy-python", default=POLICY_PYTHON)
    p.add_argument("--eval-config", default=HumanoidDojoConfig.eval_config)
    args = p.parse_args()
    if args.start_index < 0 or args.episodes_per_task < 1 or args.max_ticks < 1 or not 1 <= args.exec_steps <= 40:
        p.error("Require nonnegative start, positive counts and 1–40 execution steps")
    if min(args.stall_stop_ticks, args.min_ticks_before_stall_stop, args.drop_stop_ticks) < 0:
        p.error("Stop thresholds must be nonnegative")

    path = args.out_dir / "collection_results.json"
    settings = dict(
        checkpoint=str(args.checkpoint.resolve()),
        max_ticks=args.max_ticks,
        exec_steps=args.exec_steps,
        stall_stop_ticks=args.stall_stop_ticks,
        min_ticks_before_stall_stop=args.min_ticks_before_stall_stop,
        drop_stop_ticks=args.drop_stop_ticks,
        eval_config=args.eval_config,
        cosmos_path=args.cosmos_path,
        policy_python=args.policy_python,
    )
    pending = {
        (t, i): (deterministic_seed("gr00t_train_fail_spatial", t, i), deterministic_seed("gr00t_train_fail_ep", t, i))
        for t in args.tasks
        for i in range(args.start_index, args.start_index + args.episodes_per_task)
    }
    rows = []
    tmp = path.with_suffix(".tmp")
    if path.exists():
        saved = json.loads(path.read_text())
        if any(saved[k] != v for k, v in settings.items()):
            p.error("Saved collection settings differ")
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
            render=True,
            exec_steps=args.exec_steps,
            max_control_steps=args.max_ticks,
            eval_config=args.eval_config,
            render_socket=str(work / "render.sock"),
        )
        stack = PersistentStack(cfg, checkpoint=None, gpu=args.gpu, start_renderer=True, start_policy=False)
        resources.callback(stack.close)
        stack.start()
        cmd = [
            args.policy_python,
            Path(__file__).with_name("gr00t_policy_server.py"),
            "--checkpoint",
            args.checkpoint,
            "--cosmos-path",
            args.cosmos_path,
            "--socket",
            sock,
        ]
        log = args.out_dir / "gr00t_policy.log"
        with log.open("w") as stream:
            proc = subprocess.Popen(
                cmd,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": str(args.gpu), "PYTHONPATH": ""},
                stdout=stream,
                stderr=subprocess.STDOUT,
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
                    report = dict(
                        settings, complete=not pending, overall=summarize(rows), per_task=per_task, episodes=rows
                    )
                    tmp.write_text(json.dumps(report, indent=2))
                    tmp.replace(path)


if __name__ == "__main__":
    main()
