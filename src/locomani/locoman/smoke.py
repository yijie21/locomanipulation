"""LocoMan runtime smoke test on the stub scene (no LocoMan data, no GR00T weights, CPU only, no rendering).

    third_party/SIMPLE/.venv/bin/python -m locomani.locoman.smoke runtime --out DIR [--config FILE] [--set k=v ...]
    third_party/SIMPLE/.venv/bin/python -m locomani.locoman.smoke teacher --out DIR [--config FILE] [--set k=v ...]

Checks, written to `DIR/summary.json` (exit status 1 when one fails):
  stand        reset + settle, then >= 5 s (300 ticks) of FakePolicy standing chunks: pelvis height, tilt, drift
  rollout      `run_student` for 300 ticks with seeded-noise FakePolicy chunks, the StubJudge and the monitor
  snapshot     snapshot at tick 100; the continuation's state hashes equal a restore + action replay from it, two
               policy reruns from it agree, and a replay of all 300 actions from tick 0 matches every hash
  server       PolicyServer + 2 PolicyClient threads: chunks equal direct `policy.chunk` calls, requests batched

`teacher` (the RSI teacher `locomani.locoman.teacher`, FakePolicy students; summary in `DIR/teacher_summary.json`):
  primitives   each motor primitive once on a stub scene with the table 1.45 m out: walk 1 m, turn +-90 deg, sidestep
               +-0.15 m; squat to 0.65 m and back (IK, and planner mode 4 for comparison); walk to the box, reach both
               hands beside it, squeeze, grip, lift 0.15 m, hold 1 s, release
  intent       a 0.6 m walk and a reach with the intent selector: a standing student is always refused ("fallback"),
               a student whose samples are the intended actions plus noise is taken ("sampled")
  takeover     `find_root` (privileged rule) on Stub/lift_box, then scripted packages through `run_takeover`: hug and
               explicit handback (full and screen mode), hug and implicit handback, the lift held to the end (full and
               screen), an immediate handback and a package error; the gate's verdict on those rows
  determinism  the lift takeover again from the same root gives the same actions, segments and state hash
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np

STAND_TICKS = 300
ROLLOUT_TICKS = 300
SNAP_TICK = 100
SMOKE_TASK = "Stub/stand"


def _stand(env, policy) -> dict:
    from locomani.locoman import g1

    t0 = time.monotonic()
    env.reset()
    b = env.im.base_qpos
    settle_z = float(env.mjData.qpos[b + 2])
    xy0 = env.mjData.qpos[b : b + 2].copy()
    zs, tilts, queue, fell_at = [], [], deque(), None
    for _ in range(STAND_TICKS):
        if not queue:
            queue.extend(policy.chunk(env._last_obs)[:10])
        _obs, info, done, outcome = env.step(queue.popleft(), render_obs=not queue)
        zs.append(info["pelvis_z"])
        tilts.append(info["pelvis_tilt_deg"])
        if outcome == "fall_down" and fell_at is None:
            fell_at = info["step_50hz"]
    quat = env.mjData.qpos[b + 3 : b + 7]
    upright = float(env.mjData.xmat[env._pelvis_id, 8])
    out = {
        "ticks": STAND_TICKS,
        "seconds": STAND_TICKS * 0.02,
        "settle_pelvis_z": settle_z,
        "pelvis_z_final": zs[-1],
        "pelvis_z_min": float(min(zs)),
        "pelvis_z_mean_last_50": float(np.mean(zs[-50:])),
        "tilt_deg_max": float(max(tilts)),
        "tilt_deg_final": float(g1.pelvis_tilt_and_roll_deg(quat)[0]),
        "pelvis_up_z_final": upright,
        "xy_drift_m": float(np.linalg.norm(env.mjData.qpos[b : b + 2] - xy0)),
        "fell_at": fell_at,
        "wall_s": round(time.monotonic() - t0, 2),
    }
    out["ok"] = fell_at is None and out["pelvis_z_min"] > 0.65 and out["tilt_deg_max"] < 15.0
    return out


def _rollout_and_snapshot(env, controller) -> tuple[dict, dict]:
    from locomani.locoman import manifest
    from locomani.locoman.judge import StubJudge
    from locomani.locoman.monitor import PhysicalMonitor
    from locomani.locoman.policy import FakePolicy
    from locomani.locoman.rollout import initial_history, run_student
    from locomani.locoman.snapshot import capture_snapshot, restore_snapshot, state_hash, verify_end_to_end_replay

    policy = FakePolicy.standing(controller, noise_scale=0.02, with_features=True)
    ep_seed = manifest.seed("locoman_smoke", SMOKE_TASK, 0)
    t0 = time.monotonic()
    env.reset()
    judge = StubJudge(env)
    monitor = PhysicalMonitor(env)
    init = capture_snapshot(env, judge, initial_history(env), deque(), 0, 0)
    first = run_student(env, judge, policy, ep_seed=ep_seed, max_ticks=SNAP_TICK, monitor=monitor, hashes=True)
    c = first["carry"]
    snap = capture_snapshot(env, c["judge"], c["history"], c["queue"], c["query_idx"], c["tick"])
    rest = run_student(
        env, None, policy, ep_seed=ep_seed, start=c, max_ticks=ROLLOUT_TICKS - SNAP_TICK, monitor=monitor, hashes=True
    )
    rollout_wall = time.monotonic() - t0
    actions = np.concatenate([first["actions"], rest["actions"]])
    all_hashes = first["hashes"] + rest["hashes"]
    queries = first["queries"] + rest["queries"]
    rollout = {
        "task": SMOKE_TASK,
        "ep_seed": ep_seed,
        "ticks": int(len(actions)),
        "stop": rest["stop"],
        # None while the judge is still running; summary() would say "v5_fall_cutoff" (its legacy label)
        "judge_stop": rest["carry"]["judge"].stop,
        "stage": f"{rest['judge']['completed_steps']}/{rest['judge']['total_steps']}",
        "queries": len(queries),
        "queries_with_risk_inputs": sum("vis_tokens" in q and "prop_hist" in q for q in queries),
        "prop_hist_shape": list(queries[0]["prop_hist"].shape) if queries else None,
        "chunk_idx_last": int(rest["chunk_idx"][-1]) if len(rest["chunk_idx"]) else None,
        "alert_reason": first["alert_reason"] or rest["alert_reason"],
        "pelvis_z_final": float(env.mjData.qpos[env.im.base_qpos + 2]),
        "wall_s": round(rollout_wall, 2),
    }
    rollout["ok"] = (
        rollout["ticks"] == ROLLOUT_TICKS
        and rollout["stop"] == "max_ticks"
        and rollout["queries"] == ROLLOUT_TICKS // 10
        and rollout["queries_with_risk_inputs"] == rollout["queries"]
        and rollout["pelvis_z_final"] > 0.65
    )

    # (a) restore the tick-100 snapshot and replay the continuation's actions
    restore_snapshot(env, snap)
    hash_at_snap = state_hash(env)
    replay = []
    for a in rest["actions"]:
        env.step(a, render_obs=False)
        replay.append(state_hash(env))
    mid_match = replay == rest["hashes"]
    # (b) two policy reruns from the snapshot (noise restarts from seed(ep_seed, 100)) agree with each other
    reruns = [
        run_student(env, None, policy, ep_seed=ep_seed, start=snap, max_ticks=ROLLOUT_TICKS - SNAP_TICK, hashes=True)
        for _ in range(2)
    ]
    rerun_match = reruns[0]["hashes"] == reruns[1]["hashes"] and np.array_equal(
        reruns[0]["actions"], reruns[1]["actions"]
    )
    # (c) replay every action from tick 0
    full = verify_end_to_end_replay(
        env, init, list(actions), StubJudge, expected_hashes=all_hashes, render_obs=False, require_success=False
    )
    snapshot = {
        "snap_tick": SNAP_TICK,
        "hash_at_snapshot": hash_at_snap,
        "hash_at_snapshot_recorded": first["hashes"][-1],
        "continuation_replay_hash_match": bool(mid_match),
        "continuation_ticks": len(rest["hashes"]),
        "policy_rerun_from_snapshot_match": bool(rerun_match),
        "full_replay_from_tick0": {k: full[k] for k in ("exact_hash_match", "max_qpos_err", "frames", "judge_stop")},
        "final_hash": all_hashes[-1],
    }
    snapshot["ok"] = bool(
        hash_at_snap == first["hashes"][-1] and mid_match and rerun_match and full["exact_hash_match"]
    )
    return rollout, snapshot


def _server(env, controller) -> dict:
    from locomani.locoman.policy import FakePolicy, PolicyClient, PolicyServer
    from locomani.locoman.snapshot import det_diffusion_noise

    policy = FakePolicy.standing(controller, noise_scale=0.05, with_features=True)
    env.reset()
    obs = env.get_gr00t_obs()
    per_client, results, errors = 6, {}, []
    with PolicyServer(policy, "tcp://127.0.0.1:*", max_batch=4, max_wait_ms=30.0) as server:
        barrier = threading.Barrier(2)

        def client(k: int) -> None:
            try:
                with PolicyClient(server.endpoint, timeout_s=60) as cl:
                    got = []
                    barrier.wait()
                    for q in range(per_client):
                        noise = det_diffusion_noise(1234 + k, q, cl.noise_shape)
                        chunk = cl.chunk(obs, noise)
                        feats = cl.features(obs, chunk)
                        got.append((noise, chunk, feats))
                    results[k] = got
            except Exception as exc:  # reported in the summary
                errors.append(f"client {k}: {type(exc).__name__}: {exc}")

        threads = [threading.Thread(target=client, args=(k,)) for k in range(2)]
        t0 = time.monotonic()
        for t in threads:
            t.start()
        for t in threads:
            t.join(120)
        wall = time.monotonic() - t0
        stats = dict(server.stats)
        endpoint = server.endpoint
    equal = all(
        np.array_equal(chunk, policy.chunk(obs, noise))
        and feats is not None
        and feats["vis_tokens"].shape == (32, 2048)
        for got in results.values()
        for noise, chunk, feats in got
    )
    distinct = len(results) == 2 and not np.array_equal(results[0][0][1], results[1][0][1])
    out = {
        "endpoint": endpoint,
        "clients": 2,
        "requests_per_client": per_client,
        "replies": sum(len(v) for v in results.values()),
        "chunks_equal_direct_calls": bool(equal),
        "clients_got_distinct_chunks": bool(distinct),
        "server_stats": stats,
        "errors": errors,
        "wall_s": round(wall, 3),
    }
    out["ok"] = not errors and out["replies"] == 2 * per_client and equal and distinct
    return out


def runtime(out_dir: Path, cfg) -> dict:
    import mujoco

    from locomani.locoman.env import LocomanEnv

    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict = {"config": cfg.to_dict(), "config_problems": cfg.problems(), "mujoco": mujoco.__version__}
    t0 = time.monotonic()
    env = LocomanEnv(cfg, SMOKE_TASK, split="stub", render=False)
    summary["env"] = {
        "task": SMOKE_TASK,
        "build_s": round(time.monotonic() - t0, 2),
        "timestep": float(env.mjModel.opt.timestep),
        "substeps_per_tick": env.substeps_50hz,
        "nq": int(env.mjModel.nq),
        "nu": int(env.mjModel.nu),
        "index_differences_from_legacy": env.im.legacy_differences(),
    }
    from locomani.locoman.policy import FakePolicy

    controller = env.sonic_ctrl
    steps = [
        ("stand", lambda: _stand(env, FakePolicy.standing(controller))),
        ("rollout_snapshot", lambda: _rollout_and_snapshot(env, controller)),
        ("server", lambda: _server(env, controller)),
    ]
    for name, fn in steps:
        try:
            result = fn()
        except Exception as exc:  # recorded, the remaining checks still run
            import traceback

            result = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
        if name == "rollout_snapshot" and isinstance(result, tuple):
            summary["rollout"], summary["snapshot"] = result
        else:
            summary[name if name != "rollout_snapshot" else "rollout"] = result
    env.close()
    checks = ("stand", "rollout", "snapshot", "server")
    summary["ok"] = all(summary.get(k, {}).get("ok", False) for k in checks)
    summary["wall_s"] = round(time.monotonic() - t0, 2)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    return summary


# --- teacher ------------------------------------------------------------------------------------------------------------
TEACHER_CHECKS = ("primitives", "intent", "takeover", "determinism")
TEACHER_SCENE = dict(table_xy=(1.45, 0.0), box_x=1.35, lift_timeout_ticks=6000)  # room for a 1 m walk to the box


def _rz(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


HUG = dict(margin=0.13, dz=-0.03, squeeze=0.16, lift=0.15, stance=0.48, pre_speed=0.15)  # palms 13 cm off, 3 cm low


def _hug_targets(box, half, pelvis_x, yaw):
    """Palm targets beside the box, the same 12 cm higher (the pre-reach) and a via point high over the table edge."""
    m = half[1] + HUG["margin"]
    left, right = box + [0.0, m, HUG["dz"]], box + [0.0, -m, HUG["dz"]]
    up = [0.0, 0.0, 0.12]
    via = [((pelvis_x + 0.15, box[1] + 0.27, 0.98), (pelvis_x + 0.15, box[1] - 0.27, 0.98))]
    return (left, right), (left + up, right + up), via, _rz(yaw)


def _hug_lift(env, *, stop_after: str = "lift", keep: float = 0.0) -> dict:
    """A scripted two-hand box lift through the facade only (what a skill package may call), from where the robot
    stands: palms over the box sides (via a point high over the table edge), down beside it, squeeze, close
    the hands, raise the palms; `stop_after` "hug" returns after closing the hands, `keep` > 0 holds that long after
    the lift."""
    tgt = env.view.target()
    box0, half = np.asarray(tgt["pos"], float), np.asarray(tgt["half_extent"], float)
    pel = env.view.pelvis()
    palms, above, via, rot = _hug_targets(box0, half, pel["pos"][0], pel["yaw"])
    env.mark("reach")
    env.me.reach("both", above, (rot, rot), via=via, speed=HUG["pre_speed"])
    out = {"hug_palm_err_cm": env.me.reach("both", palms, (rot, rot)).info.get("palm_err_cm")}
    env.me.squeeze(HUG["squeeze"])
    env.me.grip("both")
    env.mark("gripped")
    if stop_after == "hug":
        return out
    up = [0.0, 0.0, HUG["lift"]]
    env.me.reach("both", (env.view.wrist("left")["palm"] + up, env.view.wrist("right")["palm"] + up), (rot, rot),
                 keep_squeeze=True)  # fmt: skip
    env.mark("lifted")
    out["lift_dz"] = round(float(env.view.target()["pos"][2] - box0[2]), 3)
    out["stage"] = env.view.progress()["stage"]
    if keep:
        env.me.hold(keep)
    return out


def _pkg(kind: str):
    """The scripted packages: explicit / implicit handback after the hug, the full lift held to the end, an immediate
    handback and a package error."""

    def run(env):
        if kind == "explicit":
            out = _hug_lift(env, stop_after="hug")
            env.note(f"hug palm error {out['hug_palm_err_cm']} cm")
            env.handback("gripped")
        if kind == "implicit":
            return _hug_lift(env, stop_after="hug")
        if kind == "lift":
            return _hug_lift(env, keep=60.0)
        if kind == "immediate":
            env.handback("seed: no teacher skill yet")
        if kind == "error":
            env.me.hold(0.2)
            raise RuntimeError("deliberate package error")
        return {}

    return run


class _IntentLike:
    """A stand-in student whose samples are the motor's intended actions plus seeded noise (the "sampled" branch)."""

    def __init__(self, noise_scale: float = 0.01):
        self.motor = None
        self.noise_scale = noise_scale
        self.noise_shape = (1, 40, 66)

    def chunk_batch(self, obs_list, noise_list):
        base = self.motor.preview(40)
        out = []
        for noise in noise_list:
            c = base.copy()
            if noise is not None:
                c[:, :64] += self.noise_scale * np.asarray(noise, dtype=np.float32).reshape(-1, 40, 66)[0, :, :64]
            out.append(c)
        return np.stack(out)

    def chunk(self, obs, noise=None):
        return self.chunk_batch([obs], [noise])[0]

    def features(self, obs, chunk):
        return None


def _t_primitives(cfg, tc) -> dict:
    """Each primitive once in three stretches from reset: locomotion, arms raised and `arms_home` then posture, and
    an approach + hug + lift."""
    from locomani.locoman.env import LocomanEnv
    from locomani.locoman.stub_scene import StubScene
    from locomani.locoman.teacher.motor import LocomanMotor, wrap

    t0 = time.monotonic()
    env = LocomanEnv(cfg, "Stub/lift_box", split="stub", render=False, stub=StubScene(**TEACHER_SCENE))
    rows, box_z = [], []
    state = {}

    def fresh(tcfg=tc):
        env.reset()
        me = LocomanMotor(env, None, tcfg)
        step = me._step

        def watched(a, kind, mask=None):
            step(a, kind, mask)
            box_z.append(float(env.mjData.xpos[env._bid("stub_box")][2]))

        me._step = watched
        state["me"] = me
        return me

    def rec(name, commanded, fn, achieved):
        me = state["me"]
        before = (me.pelvis()[0].copy(), me.yaw())
        out = fn()
        rows.append(dict(primitive=name, commanded=commanded, achieved=achieved(before, out), ok=out.ok, why=out.why,
                         ticks=out.t1 - out.t0, tilt_max_deg=out.info.get("tilt_max_deg"), fell=out.info.get("fell"),
                         info=out.info))  # fmt: skip
        return out

    def moved(before, _out):
        return round(float(np.linalg.norm(state["me"].pelvis()[0][:2] - before[0][:2])), 3)

    def turned(before, _out):
        return round(float(np.degrees(wrap(state["me"].yaw() - before[1]))), 1)

    def lateral(before, _out):
        d = state["me"].pelvis()[0][:2] - before[0][:2]
        return round(float(-np.sin(before[1]) * d[0] + np.cos(before[1]) * d[1]), 3)

    def info(key):
        return lambda _b, o: o.info.get(key)

    me = fresh()  # locomotion
    rec("walk_to 1 m", 1.0, lambda: me.walk_to((1.0, 0.0), 0.0), moved)
    rec("turn +90 deg", 90.0, lambda: me.turn(me.yaw() + np.pi / 2), turned)
    rec("turn back to 0 deg", -90.0, lambda: me.turn(0.0), turned)
    rec("sidestep left 0.15 m", 0.15, lambda: me.sidestep(left=0.15), lateral)
    rec("sidestep right 0.15 m", -0.15, lambda: me.sidestep(left=-0.15), lateral)
    me = fresh()  # arms raised and back (at the origin, clear of the table), then posture
    ahead = [me.pelvis()[0] + _rz(me.yaw()) @ np.array([0.40, s * 0.22, 0.22]) for s in (1.0, -1.0)]
    rec("reach both 0.40 m ahead (free)", 0.0, lambda: me.reach("both", ahead, None), info("palm_err_cm"))
    rec("arms_home", 0.0, lambda: me.arms_home(), info("arm_err_deg"))
    rec("posture squat 0.65 m (ik)", 0.65, lambda: me.posture(0.65), info("pelvis_z"))
    rec("posture stand (ik)", round(me.stand_z, 3), lambda: me.posture(), info("pelvis_z"))
    me = fresh(tc.with_overrides(["motor.squat=planner"]))
    rec("posture squat 0.65 m (planner mode 4)", 0.65, lambda: me.posture(0.65), info("pelvis_z"))
    rec("posture stand (planner mode 0)", round(me.stand_z, 3), lambda: me.posture(), info("pelvis_z"))
    me = fresh()  # approach, hug, lift
    box0 = env.mjData.xpos[env._bid("stub_box")].copy()
    half = np.asarray(StubScene(**TEACHER_SCENE).box_half, float)
    approach = float(box0[0] - HUG["stance"])
    rec(f"walk_to the box ({approach:.2f} m)", approach, lambda: me.walk_to((approach, box0[1]), 0.0), moved)
    palms, above, via, rot = _hug_targets(box0, half, me.pelvis()[0][0], me.yaw())
    rec("reach both over the box sides (via)", 0.0,
        lambda: me.reach("both", above, (rot, rot), via=via, speed=HUG["pre_speed"]), info("palm_err_cm"))  # fmt: skip
    rec("reach both down beside the box", 0.0, lambda: me.reach("both", palms, (rot, rot)), info("palm_err_cm"))
    gap = lambda _b, o: [o.info["palm_gap_cmd_m"], o.info["palm_gap_after_m"]]  # noqa: E731
    rec(f"squeeze {HUG['squeeze']} m (palm gap cmd, got)", None, lambda: me.squeeze(HUG["squeeze"]), gap)
    rec("grip both", 1.0, lambda: me.grip("both"), info("closure"))
    n_lift = len(box_z)
    up = [0.0, 0.0, HUG["lift"]]
    rec(f"reach both up {HUG['lift']} m (lift)", 0.0,
        lambda: me.reach("both", (me.palm("left")[0] + up, me.palm("right")[0] + up), (rot, rot), keep_squeeze=True),
        info("palm_err_cm"))  # fmt: skip
    lift_dz = float(env.mjData.xpos[env._bid("stub_box")][2] - box0[2])
    rec("hold 1 s", 0.0, lambda: me.hold(1.0), info("drift_m"))
    hold_dz = float(env.mjData.xpos[env._bid("stub_box")][2] - box0[2])
    rec("release both", 0.0, lambda: me.release("both"), info("closure"))
    env.close()
    falls = [r["primitive"] for r in rows if r["fell"]]
    get = {r["primitive"]: r for r in rows}
    out = dict(
        scene=TEACHER_SCENE,
        rows=rows,
        box=dict(
            dz_after_lift=round(lift_dz, 3),
            dz_after_hold=round(hold_dz, 3),
            dz_max=round(max(box_z[n_lift:]) - float(box0[2]), 3),
        ),  # fmt: skip
        falls=falls,
        wall_s=round(time.monotonic() - t0, 1),
    )
    out["ok"] = bool(
        not falls
        and abs(get["walk_to 1 m"]["achieved"] - 1.0) < 0.1
        and abs(get["turn +90 deg"]["achieved"] - 90.0) < 8.0
        and abs(get["posture squat 0.65 m (ik)"]["achieved"] - 0.65) < 0.03
        and get["arms_home"]["ok"]
    )
    return out


def _t_intent(cfg, tc) -> dict:
    from locomani.locoman.env import LocomanEnv
    from locomani.locoman.policy import FakePolicy
    from locomani.locoman.stub_scene import StubScene
    from locomani.locoman.teacher.intent import IntentSelector
    from locomani.locoman.teacher.motor import LocomanMotor, SimpleStepper

    env = LocomanEnv(cfg, "Stub/lift_box", split="stub", render=False, stub=StubScene(**TEACHER_SCENE))
    out = {}
    for branch in ("fallback", "sampled"):
        env.reset()
        stepper = SimpleStepper(env)
        policy = FakePolicy.standing(env.sonic_ctrl, noise_scale=0.02) if branch == "fallback" else _IntentLike()
        sel = IntentSelector(policy, tc, obs=stepper.obs, ep_seed=1234)
        me = LocomanMotor(env, sel, tc, step=stepper.step)
        if branch == "sampled":
            policy.motor = me
        p0 = me.pelvis()[0].copy()
        walk = me.walk_to((0.6, 0.0), 0.0)
        reach = me.reach("left", me.palm("left")[0] + [0.10, 0.0, 0.10], _rz(me.yaw()))
        out[branch] = dict(
            policy="FakePolicy.standing(noise 0.02)"
            if branch == "fallback"
            else "intent-like (motor preview + 0.01 noise)",
            ledger=sel.summary(),
            tick_kinds=dict(stepper.kinds),
            walked_m=round(float(np.linalg.norm(me.pelvis()[0][:2] - p0[:2])), 3),
            walk_ok=walk.ok,
            reach_palm_err_cm=reach.info.get("palm_err_cm"),
            score_median=round(float(np.median([r["score"] for r in sel.ledger])), 4),
            score_range=[
                round(float(min(r["score"] for r in sel.ledger)), 4),
                round(float(max(r["score"] for r in sel.ledger)), 4),
            ],
            fell=stepper.fell_at,
        )
    env.close()
    out["intent_tol"] = tc.intent_tol
    out["ok"] = bool(
        out["fallback"]["ledger"]["fallback"] > 0
        and out["fallback"]["ledger"]["sampled"] == 0
        and out["sampled"]["ledger"]["sampled"] > 0
        and out["sampled"]["fell"] is None
        and out["fallback"]["fell"] is None
    )
    return out


def _result_brief(res) -> dict:
    return dict(
        success=res.success,
        outcome=res.outcome,
        tier=res.tier,
        handback_reason=res.handback_reason,
        takeover_tick=res.takeover_tick,
        handback_tick=res.handback_tick,
        end_tick=res.end_tick,
        teacher_ticks=res.teacher_ticks,
        sampled_ticks=res.sampled_ticks,
        fallback_ticks=res.fallback_ticks,
        segments=[list(s) for s in res.segments],
        marks=res.marks,
        notes=res.notes,
        alerts=res.alerts[:6],
        screen=res.screen,
        package_return=res.package_return,
        error=None if res.error is None else res.error.strip().splitlines()[-1],
        actions_shape=None if res.actions is None else list(res.actions.shape),
        calls=[(c["name"], c["ok"], c["t1"] - c["t0"]) for c in res.calls],
    )


def _result_hash(res, env) -> str:
    import hashlib

    from locomani.locoman.snapshot import state_hash

    h = hashlib.sha256()
    if res.actions is not None:
        h.update(np.ascontiguousarray(res.actions).tobytes())
    h.update(json.dumps([list(map(int, s)) for s in res.segments]).encode())
    h.update(json.dumps([res.outcome, res.tier, res.handback_tick, res.end_tick]).encode())
    h.update(state_hash(env).encode())
    return h.hexdigest()


def _t_takeover(cfg, tc) -> tuple[dict, dict]:
    from locomani.locoman import manifest
    from locomani.locoman.env import LocomanEnv
    from locomani.locoman.judge import StubJudge
    from locomani.locoman.policy import FakePolicy
    from locomani.locoman.teacher import find_root, gate, run_takeover

    task = "Stub/lift_box"
    env = LocomanEnv(cfg, task, split="stub", render=False)
    student = FakePolicy.standing(env.sonic_ctrl, noise_scale=0.02)
    ep_seed = manifest.seed("locoman_teacher_smoke", task, 0)
    t0 = time.monotonic()
    env.reset()
    root = find_root(env, StubJudge(env), student, task=task, scene_idx=0, split="stub", ep_seed=ep_seed, cfg=tc)
    root_info = (
        None
        if root is None
        else dict(tick=root.tick, outcome=root.student_outcome, steps=root.student_steps, **root.info)
    )
    find_wall = time.monotonic() - t0
    runs, rows, hashes = {}, [], {}
    plan = [("explicit", "full"), ("explicit", "screen"), ("implicit", "full"), ("lift", "full"), ("lift", "screen"),
            ("immediate", "full"), ("error", "full")]  # fmt: skip
    for kind, mode in plan:
        t1 = time.monotonic()
        env.reset()
        res = run_takeover(env, StubJudge(env), student, _pkg(kind), root, tc, mode=mode)
        name = f"{kind}/{mode}"
        runs[name] = dict(_result_brief(res), wall_s=round(time.monotonic() - t1, 1))
        hashes[name] = _result_hash(res, env)
        rows.append(dict(id=f"{task}/S/{len(rows)}", task=task, success=res.success, teacher_ticks=res.teacher_ticks,
                         fallback_ticks=res.fallback_ticks, tier=res.tier, error=res.error))  # fmt: skip
    # determinism: the lift run again from the same root
    env.reset()
    again = run_takeover(env, StubJudge(env), student, _pkg("lift"), root, tc, mode="full")
    det = dict(run="lift/full", first=hashes["lift/full"], second=_result_hash(again, env))
    det["ok"] = det["first"] == det["second"]
    env.close()
    expect = {
        "explicit/full": lambda r: r["tier"] == "A" and r["handback_reason"] == "explicit: gripped",
        "explicit/screen": lambda r: r["outcome"] == "screen" and r["end_tick"] == r["handback_tick"] and r["screen"],
        "implicit/full": lambda r: r["tier"] == "A" and r["handback_reason"] == "implicit",
        "lift/full": lambda r: r["tier"] in ("A", "B") and r["error"] is None and r["teacher_ticks"] > 0,
        "lift/screen": lambda r: r["screen"] is not None and r["error"] is None,
        "immediate/full": lambda r: r["tier"] == "none" and r["teacher_ticks"] == 0 and r["handback_tick"] == root.tick,
        "error/full": lambda r: r["error"] is not None and not r["success"] and r["tier"] == "none",
    }
    checks = {k: bool(f(runs[k])) for k, f in expect.items()}
    out = dict(task=task, ep_seed=ep_seed, root=root_info, find_root_wall_s=round(find_wall, 1), runs=runs,
               checks=checks, gate=gate.verdict(rows, cfg=tc))  # fmt: skip
    out["ok"] = bool(root is not None and all(checks.values()))
    return out, det


def teacher(out_dir: Path, cfg) -> dict:
    """The teacher smoke on the stub scene; writes `out_dir/teacher_summary.json`."""
    from locomani.locoman.teacher import TeacherConfig

    out_dir.mkdir(parents=True, exist_ok=True)
    tc = TeacherConfig()
    summary: dict = {"teacher_config": tc.to_dict()}
    t0 = time.monotonic()
    steps = [("primitives", _t_primitives), ("intent", _t_intent), ("takeover", _t_takeover)]
    for name, fn in steps:
        try:
            result = fn(cfg, tc)
        except Exception as exc:  # recorded, the remaining checks still run
            import traceback

            result = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
        if name == "takeover" and isinstance(result, tuple):
            summary["takeover"], summary["determinism"] = result
        else:
            summary[name] = result
    summary.setdefault("determinism", {"ok": False, "error": "takeover did not run"})
    summary["ok"] = all(summary.get(k, {}).get("ok", False) for k in TEACHER_CHECKS)
    summary["wall_s"] = round(time.monotonic() - t0, 1)
    (out_dir / "teacher_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    return summary


def main(argv=None) -> int:
    from locomani.locoman.config import LocomanConfig

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("runtime", help="stub-scene runtime smoke test")
    t = sub.add_parser("teacher", help="stub-scene teacher smoke test (motor, intent, takeover, determinism)")
    for q in (r, t):
        q.add_argument("--out", type=Path, required=True)
        q.add_argument("--config", type=Path, help="LocomanConfig file (config_base format)")
        q.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    args = p.parse_args(argv)
    cfg = LocomanConfig.load(args.config) if args.config else LocomanConfig()
    cfg = cfg.with_overrides(args.set)
    if args.cmd == "teacher":
        summary = teacher(args.out, cfg)
        brief = {k: summary.get(k, {}).get("ok") for k in TEACHER_CHECKS}
        print(json.dumps({"ok": summary["ok"], **brief, "summary": str(args.out / "teacher_summary.json")}))
        return 0 if summary["ok"] else 1
    summary = runtime(args.out, cfg)
    brief = {k: summary.get(k, {}).get("ok") for k in ("stand", "rollout", "snapshot", "server")}
    print(json.dumps({"ok": summary["ok"], **brief, "summary": str(args.out / "summary.json")}))
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
