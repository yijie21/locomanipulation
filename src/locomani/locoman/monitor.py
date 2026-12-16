"""Physical failure monitor for student rollouts (legacy `coevodagger/physical_monitor.py`).

`PhysicalMonitor(env).update(env, judge)` after every tick returns `{"alert", "reason", "metrics"}`; reasons are
`lost_substage` (the judge's completed stages went down), `balance_collapse` (pelvis below 0.50 m, its z axis below
0.55 or the judge saw a fall), `dropped_object` (a free body lifted 10 cm near a wrist came back down or is falling
from an open hand) and `prolonged_stall` (pelvis, wrists and hands still for `stasis_ticks` ticks while running).
`has_valid_progress` tells whether a segment made progress (a new stage, or one body displaced >= 5 cm for the last
five ticks).
"""

from __future__ import annotations

from collections import deque
from copy import deepcopy

import numpy as np


class PhysicalMonitor:
    def __init__(self, env, stasis_ticks: int = 125) -> None:
        import mujoco

        model = env.mjModel
        free = model.jnt_bodyid[model.jnt_type == mujoco.mjtJoint.mjJNT_FREE]
        self.objects = free[free != env._pelvis_id]
        self.init_z = env.mjData.xpos[self.objects, 2]
        self.init_pelvis_z = float(env.mjData.xpos[env._pelvis_id, 2])
        self.peak_z = self.init_z.copy()
        self.prev_z = self.init_z.copy()
        self.lifted = np.zeros(len(self.objects), bool)
        self.peak_stage = 0
        self.history = deque(maxlen=stasis_ticks)
        self.recent = deque(maxlen=5)

    def clone(self) -> PhysicalMonitor:
        return deepcopy(self)

    def update(self, env, judge) -> dict:
        d = env.mjData
        pelvis = d.xpos[env._pelvis_id]
        upright = float(d.xmat[env._pelvis_id, 8])
        wrists = d.xpos[[env._lw_id, env._rw_id]]
        hands = np.array([env.last_lhc, env.last_rhc])
        objects = d.xpos[self.objects]
        z = objects[:, 2]
        distance = np.linalg.norm(objects[:, None] - wrists, axis=-1)
        near = distance.min(axis=1)
        self.peak_z = np.maximum(self.peak_z, z)
        self.lifted |= (z - self.init_z >= 0.10) & (near < 0.30)
        opened = hands[distance.argmin(axis=1)] < 0.2
        back_down = (z <= self.init_z + 0.03) & (self.peak_z - self.init_z >= 0.12) & (near >= 0.25)
        falling = (self.prev_z - z >= 0.025) & (self.peak_z - z >= 0.12) & (near >= 0.20) & opened
        dropped = self.lifted & (back_down | falling)
        self.prev_z = z

        self.history.append(np.r_[pelvis, wrists.ravel(), hands])
        self.recent.append(np.vstack((pelvis, wrists, objects)))
        reason = None
        if judge.completed_steps < self.peak_stage:
            reason = "lost_substage"
        elif pelvis[2] < 0.50 or upright < 0.55 or judge.stop == "robot_fell":
            reason = "balance_collapse"
        elif dropped.any():
            reason = "dropped_object"
        elif judge.stop is None and len(self.history) == self.history.maxlen:
            window = np.asarray(self.history)
            delta = window - window[0]
            if (
                np.linalg.norm(delta[:, :2], axis=1).max() < 0.025
                and np.ptp(window[:, 2]) < 0.025
                and np.linalg.norm(delta[:, 3:9].reshape(-1, 3), axis=1).max() < 0.035
                and np.ptp(window[:, 9:], axis=0).max() < 0.08
            ):
                reason = "prolonged_stall"
        self.peak_stage = max(self.peak_stage, judge.completed_steps)
        metrics = dict(
            stage=judge.completed_steps,
            upright=upright,
            pelvis_z=float(pelvis[2]),
            positions=self.recent[-1],
            recent=tuple(self.recent),
            alert=reason is not None,
        )
        return dict(alert=metrics["alert"], reason=reason, metrics=metrics)


def has_valid_progress(start_snap_metrics: dict, end_metrics: dict, min_disp: float = 0.05) -> bool:
    if end_metrics["alert"]:
        return False
    if end_metrics["stage"] > start_snap_metrics["stage"]:
        return True
    # The same body must stay displaced over the last five ticks.
    recent = np.asarray(end_metrics["recent"])
    disp = np.linalg.norm(recent - start_snap_metrics["positions"], axis=-1)
    return len(recent) == 5 and bool((disp.min(axis=0) >= min_disp).any())
