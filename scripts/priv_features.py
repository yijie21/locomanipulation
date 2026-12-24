"""Shared 50 Hz privileged observations and CPU flow inference."""

import json
from functools import cache
from pathlib import Path

import numpy as np

ABLATIONS = ("none", "no_history", "no_goal", "proprio_only")
GOAL_OBS_INDICES = (62, 63, 64, 65, 66, 67, 74, 79)
PROPRIO_MASK_INDICES = tuple(range(53, 75)) + (78, 79)
TASKS = ("I06", "I07", "I10")
RETAIL_TASKS = ("R03", "R04", "R05")
ALL_TASKS = TASKS + RETAIL_TASKS
TASK_INDEX = {"I06": 0, "I07": 1, "I10": 2, "R03": 0, "R04": 1, "R05": 2}


@cache
def environment(task, eval_config, max_ticks):
    from locomani.bench.humanoiddojo.config import HumanoidDojoConfig
    from locomani.bench.humanoiddojo.env import HumanoidDojoEnv

    return HumanoidDojoEnv(HumanoidDojoConfig(render=False, eval_config=eval_config, max_control_steps=max_ticks), task)


def build_state46_indices(adapter_names, adapter_qa):
    from locomani.bench.humanoiddojo.config import PI05_STATE_JOINT_NAMES as joints

    indices = dict(zip(adapter_names, adapter_qa, strict=True))
    order = joints[:22] + joints[29:36] + joints[22:29] + joints[36:]
    return np.array([indices[name] for name in order])


def projected_gravity_wxyz(quat):
    w, x, y, z = quat
    return np.array([2 * (w * y - x * z), -2 * (w * x + y * z), 2 * (x * x + y * y) - 1], np.float32)


def compute_priv_obs80(
    state46,
    pelvis_pos,
    pelvis_yaw,
    pelvis_linvel_world,
    pelvis_angvel_world,
    box_pos,
    box_linvel_world,
    box_yaw,
    box_lift_m,
    left_palm,
    right_palm,
    task,
    goal_pos,
    goal_surface_z,
):
    c, s = np.cos(pelvis_yaw), np.sin(pelvis_yaw)
    rot = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    angle = box_yaw - pelvis_yaw
    delta = goal_pos - box_pos
    obs = np.concatenate(
        [
            state46,
            pelvis_pos[2:],
            rot @ pelvis_linvel_world,
            rot @ pelvis_angvel_world,
            rot @ (box_pos - pelvis_pos),
            rot @ box_linvel_world,
            [np.cos(angle), np.sin(angle), box_lift_m],
            rot @ (goal_pos - pelvis_pos),
            rot @ delta,
            rot @ (left_palm - box_pos),
            rot @ (right_palm - box_pos),
            [goal_surface_z - pelvis_pos[2]],
            np.eye(3)[TASK_INDEX[task]],
            [box_lift_m > 0.05, np.linalg.norm(delta[:2]) < 0.35],
        ],
        dtype=np.float32,
    )
    assert obs.shape == (80,)
    return obs


def live_frame(env, indices43, prev_box_pos):
    from locomani.bench.humanoiddojo.math_utils import quat_to_mat, yaw_of

    p, b = env.view.pelvis(), env.view.target()
    va = env.adapter.rootva
    v = env.data.qvel[va : va + 6]
    pos = b["pos"]
    state = np.concatenate([env.data.qpos[indices43], projected_gravity_wxyz(p["quat"])])
    # MuJoCo free-joint angular velocity is in the body frame.
    return dict(
        state46=state,
        pelvis_pos=p["pos"],
        pelvis_yaw=p["yaw"],
        pelvis_linvel_world=v[:3].copy(),
        pelvis_angvel_world=quat_to_mat(p["quat"]) @ v[3:],
        box_pos=pos,
        box_linvel_world=np.zeros(3) if prev_box_pos is None else (pos - prev_box_pos) * 50,
        box_yaw=yaw_of(b["quat"]),
        box_lift_m=b["lift_m"],
        left_palm=env.view.wrist("left")["palm"],
        right_palm=env.view.wrist("right")["palm"],
    )


def extract_live_priv_obs80(env, indices43, task, goal_pos, goal_surface_z, prev_box_pos):
    frame = live_frame(env, indices43, prev_box_pos)
    return compute_priv_obs80(**frame, task=task, goal_pos=goal_pos, goal_surface_z=goal_surface_z), frame["box_pos"]


def ablation_lags(ablation="none"):
    if ablation not in ABLATIONS:
        raise ValueError(f"Unknown ablation {ablation}")
    return (0, 0, 0, 0) if ablation == "no_history" else (15, 10, 5, 0)


def ablation_mask_indices(ablation="none"):
    if ablation not in ABLATIONS:
        raise ValueError(f"Unknown ablation {ablation}")
    return {"no_goal": GOAL_OBS_INDICES, "proprio_only": PROPRIO_MASK_INDICES}.get(ablation, ())


def pack_obs_history(history, H=4, stride=5, ablation="none"):
    t = len(history) - 1
    if ablation == "no_history":
        stride = 0
    packed = np.concatenate([history[max(0, t - i * stride)] for i in reversed(range(H))], dtype=np.float32)
    if mask := ablation_mask_indices(ablation):
        packed.reshape(H, 80)[:, mask] = 0.0
    return packed


def verify_official_success(env):
    observer = env.stage_observer
    if observer.step != observer.last_step:
        observer._sample(final=True)
    snap = observer.scorer.finish(at_deadline=False)
    raw = snap.get("official_score")
    score = float(raw) if raw is not None else 0.0
    return raw is not None and snap.get("status") == "success" and bool(snap.get("success")) and score >= 99.9, score


def compute_static_frac(states46):
    changes = np.linalg.norm(np.diff(np.asarray(states46)[:, :29], axis=0), axis=1)
    return float(np.mean(changes < 0.008)) if changes.size else 0.0


class OnnxFlowPolicy:
    def __init__(self, onnx_path, meta_path):
        import onnxruntime as ort

        meta = json.loads(Path(meta_path).read_text())
        dims = tuple(meta[k] for k in ("horizon", "action_dim", "obs_dim", "history_len", "history_stride"))
        if dims != (40, 78, 320, 4, 5):
            raise ValueError(f"Incompatible flow metadata {dims}")
        self.ablation = meta.get("ablation", "none")
        self.mask = ablation_mask_indices(self.ablation)
        self.steps = meta["flow_steps"]
        self.obs_mean, self.obs_std, self.act_mean, self.act_std = (
            np.asarray(meta[k], np.float32) for k in ("obs_mean", "obs_std", "act_mean", "act_std")
        )
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(onnx_path), options, providers=["CPUExecutionProvider"])

    def predict(self, obs320, seed, flow_steps=None, noise_scale=1.0):
        obs = np.clip((np.asarray(obs320, np.float32) - self.obs_mean) / self.obs_std, -10, 10)
        if self.mask:
            obs.reshape(4, 80)[:, self.mask] = 0.0
        x = np.random.default_rng(seed).standard_normal((1, 40, 78)).astype(np.float32) * noise_scale
        steps = flow_steps or self.steps
        for i in range(steps):
            t = np.array([i / steps], np.float32)
            v = self.sess.run(None, {"x_t": x, "t": t, "obs": obs[None]})[0]
            x += (1.0 / steps) * v
        return (x[0] * self.act_std + self.act_mean).astype(np.float32)
