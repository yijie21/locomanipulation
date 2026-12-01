"""selfmodel_unified_20261127: the data's settle rule inside a task episode, on the robot's own joint readings.

Model D's data (selfmodel_simplecollect_20261126 through d3_collect) command a reach only once the robot has settled: the
pelvis and both hand points (13 cm ahead of wrist_yaw_link) all slower than v_max for 0.5 s on end (25 policy steps),
a speed being the displacement over the last 0.1 s (5 steps); at most 3 s; the wait opens at the reach's last reference
frame plus the controller's delay (ScaleBFM in SIMPLE's body: 0). The collector reads those points from the simulator. A
task episode may not decide anything on the simulator's state, so here they come from the joint readings alone: forward
kinematics on the robot's own model with the root at its rest pose, the points expressed in the left foot's frame. With
the feet planted a point moves in that frame as it moves in the world (foot slip aside), and nothing in it depends on
where the simulator has the pelvis.

simple_bench.py --settle-v V (default 0, off) imports this module only when on.
"""

from __future__ import annotations

import mujoco
import numpy as np

HAND_OFF = np.array([0.13, 0.0, 0.0])  # m, the data's hand point ahead of wrist_yaw_link
TICKS = 5  # policy steps in the speed's 0.1 s
WIN_F = 25  # policy steps in the 0.5 s window
MAX_F = 150  # policy steps in the 3 s cap
DT = 0.02  # s, one policy step


class Settle:
    """Waits like the data: settled once WIN_F consecutive speeds (each over the last TICKS steps) are under v_max."""

    def __init__(self, motor):
        self.m = motor
        self.model = motor.sim.m
        self.d = mujoco.MjData(self.model)
        self.qadr = np.asarray(motor.kp.qadr)
        body = lambda n: self.model.body(n).id  # noqa: E731
        self.pelvis = body("pelvis")
        self.foot = body("left_ankle_roll_link")
        self.wrists = [body("left_wrist_yaw_link"), body("right_wrist_yaw_link")]

    def points(self) -> np.ndarray:
        """(3, 3): the pelvis and both hand points in the left foot's frame, from the joint readings only."""
        d = self.d
        d.qpos[:] = self.model.qpos0
        d.qpos[self.qadr] = self.m.joints()
        mujoco.mj_kinematics(self.model, d)
        pf, Rf = d.xpos[self.foot].copy(), d.xmat[self.foot].reshape(3, 3).copy()
        pts = [d.xpos[self.pelvis]] + [d.xpos[w] + d.xmat[w].reshape(3, 3) @ HAND_OFF for w in self.wrists]
        return (np.array(pts) - pf) @ Rf

    def wait(self, v_max: float, win_f: int = WIN_F, max_f: int = MAX_F) -> dict:
        """Tick one policy step at a time from now (the motion's end) until settled or MAX_F steps have passed.
        win_f: consecutive speeds under v_max that count as settled (default WIN_F, the data's 0.5 s; a smaller window,
        selfmodel_unified_fastsettle_20261130, still waits while the body moves faster than v_max). max_f: the cap in policy
        steps (default MAX_F, 3 s; selfmodel_sonic_settlefirst_20261130 waits up to SONIC data's 6 s before the first reach).
        -> dict(settled, wait_s, v_end): v_end the last speed (m/s), None if the robot fell before there was one."""
        t0 = self.m.t
        hist, vs = [self.points()], []
        for _ in range(max_f):
            if self.m.fell_at is not None:
                break
            self.m.hold(0.5 * DT)  # exactly one policy step (hold checks before each tick)
            hist.append(self.points())
            if len(hist) > TICKS:
                vs.append(float(np.linalg.norm(hist[-1] - hist[-1 - TICKS], axis=1).max() / (TICKS * DT)))
                if len(vs) >= win_f and max(vs[-win_f:]) < v_max:
                    return dict(settled=True, wait_s=round(self.m.t - t0, 3), v_end=round(vs[-1], 4))
        return dict(settled=False, wait_s=round(self.m.t - t0, 3), v_end=round(vs[-1], 4) if vs else None)
