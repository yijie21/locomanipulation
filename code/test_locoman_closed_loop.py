"""Physics verification of LocoManSonicEnv + Sonic11PlannerEncoder on both target tasks:
  1. Replays recorded ground-truth 64-D SONIC tokens + hand_close from episode_003298 (BC/task6)
     and episode_001914 (WBC/task2) IN CLOSED LOOP through sonic_v1_1/model_decoder.onnx.
  2. Tests Sonic11PlannerEncoder squat-height + U17 posture-preserving micro-stepping in closed loop.
  3. Saves visual verification strips for both tests.
"""

from pathlib import Path
import cv2
import numpy as np
import pandas as pd

from locoman_sonic_env import BODY29_QPOS_IDX, LOCOMAN_REPO, LocoManSonicEnv, Sonic11PlannerEncoder

OUT_DIR = Path("/wuji-vefps-D/wuji-il/yijie/locoman_mvp/qa_checks")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def test_closed_loop_demo_replay(task_id: str, pq_rel: str, tag: str):
    df = pd.read_parquet(LOCOMAN_REPO / pq_rel)
    st0 = np.asarray(df["observation.state"].iloc[0], dtype=np.float64)
    # Extract initial 29 body joints from state[0] ([0..21] + [29..35])
    q29_init = np.concatenate([st0[0:22], st0[29:36]])

    env = LocoManSonicEnv(task_id, scene_idx=0, render_dual=True)
    env.reset(init_body_q_29=q29_init, settle_ticks=25)

    mt = np.stack(df["action.motion_token"].values).astype(np.float32)
    lhc = np.stack(df["action.left_hand_close"].values).reshape(-1).astype(np.float32)
    rhc = np.stack(df["action.right_hand_close"].values).reshape(-1).astype(np.float32)

    frames = []
    min_z = 999.0
    max_tilt = 0.0
    final_info = {}
    outcome = "running"

    capture_idxs = set(np.linspace(0, len(df) - 1, 5, dtype=int).tolist())
    for i in range(len(df)):
        act66 = np.concatenate([mt[i], [lhc[i], rhc[i]]])
        _, info, done, outcome = env.step(act66, render_obs=False)
        min_z = min(min_z, info["pelvis_z"])
        max_tilt = max(max_tilt, info["pelvis_tilt_deg"])
        final_info = info
        if i in capture_idxs or done:
            hud = env.render_dual_hud(title=f"{tag} Closed-Loop Token Replay", badge=outcome.upper())
            frames.append(cv2.resize(cv2.cvtColor(hud, cv2.COLOR_RGB2BGR), (640, 270)))
        if done:
            break

    strip = np.hstack(frames[:5])
    out_png = OUT_DIR / f"{tag}_closed_loop_replay_strip.png"
    cv2.imwrite(str(out_png), strip)
    env.close()
    print(
        f"[REPLAY {tag}] steps={final_info.get('step_50hz')}/{len(df)} outcome={outcome} "
        f"min_z={min_z:.3f}m max_tilt={max_tilt:.1f}deg obj_z={final_info.get('obj_z',0):.3f}m "
        f"dist_xy={final_info.get('dist_to_goal_xy',0):.3f}m -> {out_png}",
        flush=True,
    )


def test_squat_preserving_microstep():
    pe = Sonic11PlannerEncoder()
    env = LocoManSonicEnv("Bimanual-Coordination/task6", scene_idx=0, render_dual=False)
    env.reset(settle_ticks=30)

    # First squat down to z ~ 0.58m with pitched waist and extended arms
    q_squat = env.mjData.qpos[BODY29_QPOS_IDX].copy()
    q_squat[0] = -0.85  # left_hip_pitch
    q_squat[3] = 1.45   # left_knee
    q_squat[4] = -0.60  # left_ankle_pitch
    q_squat[6] = -0.85  # right_hip_pitch
    q_squat[9] = 1.45   # right_knee
    q_squat[10] = -0.60 # right_ankle_pitch
    q_squat[14] = 0.35  # waist_pitch forward
    q_squat[15] = -0.65 # left_shoulder_pitch extended
    q_squat[22] = -0.65 # right_shoulder_pitch extended

    pe.make_static_stand_plan(
        init_base_quat=env.mjData.qpos[3:7].copy(),
        target_body_q_mujoco=q_squat,
        current_body_q_mujoco=env.mjData.qpos[BODY29_QPOS_IDX].copy(),
        root_z=0.58,
        duration_s=1.0,
        blend_s=0.5,
    )
    for _ in range(50):
        tok = pe.encode_step(env.mjData.qpos[3:7].copy())
        env.step(np.concatenate([tok, [0.0, 0.0]]), render_obs=False)

    xy_before = env.mjData.qpos[0:2].copy()
    z_before = float(env.mjData.qpos[2])
    u17_before = env.mjData.qpos[BODY29_QPOS_IDX][12:29].copy()

    # Now execute squat-height + U17-preserving forward micro-step!
    plan = pe.plan_locomotion(
        base_quat=env.mjData.qpos[3:7].copy(),
        body_q_mujoco=env.mjData.qpos[BODY29_QPOS_IDX].copy(),
        current_pelvis_z=z_before,
        target_vel=0.34,
        move_dir_local=(1.0, 0.0, 0.0),
        preserve_squat_z=True,
        hold_upper_body=True,
    )
    for _ in range(48):
        tok = pe.encode_step(env.mjData.qpos[3:7].copy())
        env.step(np.concatenate([tok, [0.0, 0.0]]), render_obs=False)

    # Settle at squat height
    pe.make_static_stand_plan(
        init_base_quat=env.mjData.qpos[3:7].copy(),
        target_body_q_mujoco=plan.final_q_mujoco,
        current_body_q_mujoco=env.mjData.qpos[BODY29_QPOS_IDX].copy(),
        root_z=plan.target_root_z,
        duration_s=0.35,
        blend_s=0.20,
    )
    for _ in range(15):
        tok = pe.encode_step(env.mjData.qpos[3:7].copy())
        _, info, fell, _ = env.step(np.concatenate([tok, [0.0, 0.0]]), render_obs=False)

    xy_after = env.mjData.qpos[0:2].copy()
    z_after = float(env.mjData.qpos[2])
    u17_err = float(np.max(np.abs(env.mjData.qpos[BODY29_QPOS_IDX][12:29] - u17_before)))
    env.close()
    print(
        f"[SQUAT+U17 MICROSTEP] dxy={np.round(xy_after - xy_before, 3)} "
        f"z_before={z_before:.3f}m -> z_after={z_after:.3f}m | max_u17_drift={u17_err:.3f}rad | tilt={info['pelvis_tilt_deg']:.1f}deg",
        flush=True,
    )


if __name__ == "__main__":
    test_squat_preserving_microstep()
    test_closed_loop_demo_replay(
        "Bimanual-Coordination/task6",
        "data/sonic_six_mujoco_left/data/chunk-003/episode_003298.parquet",
        "bc_task6",
    )
    test_closed_loop_demo_replay(
        "Whole-Body-Coordination/task2",
        "data/sonic_six_mujoco_left/data/chunk-001/episode_001914.parquet",
        "wbc_task2",
    )
