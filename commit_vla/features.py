"""Causal inputs shared by the parquet loader and the 50 Hz rollout loop."""
from collections import deque

import numpy as np

VEL_DIM, HIST_LEN, ACT_DIM, TRACK_DIM, HORIZON = 92, 10, 66, 3, 40
ABLATION_MODES = ("none", "vel_only", "hist_only", "suffix_only", "vel_suffix", "causal_fb", "full", "shuffled_hist")
OBS = ("observation.state", "observation.root_orientation", "observation.projected_gravity")
ACTIONS = ("action.motion_token", "action.left_hand_close", "action.right_hand_close")


def quat_omega_from_pair(q_prev: np.ndarray, q_curr: np.ndarray, dt: float = .02) -> np.ndarray:
    a, b = np.asarray(q_prev, np.float64), np.asarray(q_curr, np.float64)
    w = a @ b
    v = a[0] * b[1:] - b[0] * a[1:] - np.cross(a[1:], b[1:])
    if w < 0:
        w, v = -w, -v
    length = np.linalg.norm(v)
    if length == 0:
        return np.zeros(3, np.float32)
    return np.clip(v * (2 * np.arctan2(length, w) / (dt * length)), -20, 20).astype(np.float32)


def extract_causal_feedback_from_arrays(states_43, root_quat_4, proj_grav_3, actions_66, step_idx,
                                        track_err_3=None) -> dict[str, np.ndarray]:
    t = step_idx
    for data, width in zip((states_43, root_quat_4, proj_grav_3, actions_66), (43, 4, 3, ACT_DIM)):
        if data.shape[1:] != (width,):
            raise ValueError(f"Expected [T,{width}], got {data.shape}")
    if t < 0 or t > len(actions_66):
        raise IndexError(t)
    prev, start = max(0, t - 1), max(0, t - 5)
    dq1 = np.clip((states_43[t] - states_43[prev]) / .02, -10, 10)
    dq5 = np.clip((states_43[t] - states_43[start]) / .1, -10, 10)
    omega = quat_omega_from_pair(root_quat_4[prev], root_quat_4[t]) if t else np.zeros(3)
    vel = np.concatenate((dq1, dq5, omega, proj_grav_3[t] - proj_grav_3[start]))
    hist = np.zeros((HIST_LEN, ACT_DIM), np.float32)
    mask = np.zeros(HIST_LEN, np.float32)
    n = min(t, HIST_LEN)
    hist[HIST_LEN-n:] = actions_66[t-n:t]
    mask[HIST_LEN-n:] = 1
    track = np.zeros(TRACK_DIM) if track_err_3 is None else track_err_3
    return dict(vel_feat=vel.astype(np.float32), act_hist=hist, hist_mask=mask,
                track_err=np.asarray(track, np.float32).reshape(TRACK_DIM))


def extract_causal_feedback_from_df(episode_df, step_idx) -> dict[str, np.ndarray]:
    if not 0 <= step_idx < len(episode_df):
        raise IndexError(step_idx)
    # Bound parquet work per datapoint even for long episodes. Never touch action[t].
    start = max(0, step_idx - HIST_LEN)
    obs = [np.stack(episode_df[k].iloc[start:step_idx+1].values) for k in OBS]
    actions = np.empty((0, ACT_DIM), np.float32)
    if step_idx:
        actions = np.column_stack([np.stack(episode_df[k].iloc[start:step_idx].values) for k in ACTIONS])
    track = episode_df["commit_track_err"].iat[step_idx] if "commit_track_err" in episode_df else None
    return extract_causal_feedback_from_arrays(*obs, actions, step_idx - start, track)


def build_suffix_features(prev_chunk_66, offset):
    suffix = np.zeros((HORIZON, ACT_DIM), np.float32)
    mask = np.zeros(HORIZON, np.float32)
    if prev_chunk_66 is None or not 0 < offset < HORIZON:
        return suffix, mask, 0.
    if prev_chunk_66.shape != suffix.shape:
        raise ValueError(f"Expected chunk {suffix.shape}, got {prev_chunk_66.shape}")
    suffix[:HORIZON-offset] = prev_chunk_66[offset:]
    mask[:HORIZON-offset] = 1
    return suffix, mask, offset / HORIZON


class LiveFeedbackBuffer:
    def __init__(self):
        self.obs = deque(maxlen=HIST_LEN + 1)
        self.xy = deque(maxlen=HIST_LEN + 1)
        self.actions = deque(maxlen=HIST_LEN)

    def push_obs(self, env):
        d = env.mjData
        q = env.get_flat_state43().astype(np.float32)
        self.obs.append((q, d.qpos[3:7].astype(np.float32), env.get_state_dict()["projected_gravity"].copy()))
        self.xy.append(d.xpos[env._pelvis_id, :2].copy())
        # The 43-vector interleaves the left hand between the two arms.
        available = env.last_cmd is not None
        err = np.linalg.norm(env.last_cmd.q_target - np.r_[q[:22], q[29:36]]) if available else 0.
        self.track = np.array([err, np.linalg.norm(self.xy[-1] - self.xy[0]), available], np.float32)

    def push_action(self, act66):
        self.actions.append(np.array(act66, np.float32, copy=True))

    def get_features(self, prev_chunk_66, offset):
        actions = np.asarray(self.actions, np.float32).reshape(-1, ACT_DIM)
        obs = (np.stack(values) for values in zip(*self.obs))
        features = extract_causal_feedback_from_arrays(*obs, actions, len(self.obs)-1, self.track)
        suffix, mask, age = build_suffix_features(prev_chunk_66, offset)
        return dict(**features, suffix_66=suffix, suffix_mask=mask, age_norm=np.float32(age))
