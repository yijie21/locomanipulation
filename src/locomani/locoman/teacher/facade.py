"""What a teacher skill package sees: the `Facade` (`env` in the package) and its privileged `TruthView`.

    env.K, env.task, env.instruction       the package's parameters (the bed sets K), the task id and its prompt
    env.t, env.tick                        ticks since takeover, the episode's 50 Hz tick
    env.me                                 the nine primitives (`motor.LocomanMotor`): walk_to, turn, sidestep, posture,
                                           reach, grip, release, squeeze, hold; each returns an Outcome (ok, info)
    env.view                               simulator truth (decision Q3 A): pelvis, wrist, hand, objects, target,
                                           progress, goal
    env.blocks                             the four legacy blocks (`blocks.Blocks`): resample, residual, tangent_steer,
                                           hand_timing
    env.handback(reason="")                hand the episode back to the student now (unwinds the package)
    env.mark(name), env.note(text)         a named tick for the row, a line of text for the row

Returning from `run` without a handback is a handback at that tick. A package that keeps control until the episode
ends is tier B. Units: m, rad, s; world frame, quaternions wxyz.
"""

from __future__ import annotations

import numpy as np

from locomani.locoman import g1

MAX_NOTES = 50
MAX_NOTE_LEN = 500


def _yaw(q) -> float:
    w, x, y, z = (float(v) for v in q)
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


class TruthView:
    """Privileged ground truth of the env, read-only; every array is a copy."""

    def __init__(self, env, judge_ref, motor=None):
        self._env = env
        self._judge = judge_ref  # () -> the episode's current judge
        self._motor = motor
        self._extent_cache: dict[int, np.ndarray] = {}

    def pelvis(self) -> dict:
        d, b = self._env.mjData, self._env.im.base_qpos
        quat = d.qpos[b + 3 : b + 7].copy()
        tilt, _roll = g1.pelvis_tilt_and_roll_deg(quat)
        return dict(pos=d.qpos[b : b + 3].copy(), quat=quat, yaw=_yaw(quat), tilt_deg=float(tilt))

    def wrist(self, side: str) -> dict:
        """The wrist_yaw_link pose and the palm point (where reach puts its target)."""
        env = self._env
        bid = env._lw_id if side == "left" else env._rw_id if side == "right" else None
        if bid is None:
            raise ValueError(f"side must be 'left' or 'right', not {side!r}")
        d = env.mjData
        rot = d.xmat[bid].reshape(3, 3).copy()
        out = dict(pos=d.xpos[bid].copy(), quat=d.xquat[bid].copy(), rot=rot)
        if self._motor is not None:
            out["palm"] = self._motor.palm(side)[0]
        return out

    def hand(self, side: str) -> float:
        """Measured closure of a hand in [0, 1] (0 open, 1 the closed pose)."""
        lc, rc = self._env.hand_closure()
        if side not in ("left", "right"):
            raise ValueError(f"side must be 'left' or 'right', not {side!r}")
        return float(lc if side == "left" else rc)

    def _extent(self, body: int) -> np.ndarray:
        """Half extents of a body's axis-aligned box in its own frame (boxes exact, other geoms by radius)."""
        if body not in self._extent_cache:
            m = self._env.mjModel
            lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
            for g in range(m.ngeom):
                if int(m.geom_bodyid[g]) != body:
                    continue
                size = m.geom_size[g]
                half = size.copy() if int(m.geom_type[g]) == 6 else np.full(3, float(m.geom_rbound[g]))  # 6: mjGEOM_BOX
                c = m.geom_pos[g]
                lo, hi = np.minimum(lo, c - half), np.maximum(hi, c + half)
            self._extent_cache[body] = (hi - lo) / 2 if np.isfinite(lo).all() else np.zeros(3)
        return self._extent_cache[body].copy()

    def objects(self) -> dict:
        """Every free body but the robot: {name: {pos, quat, half_extent}}."""
        env = self._env
        out = {}
        for name, a in env._free_bodies.items():
            body = env._bid(name)
            if body == env._pelvis_id:
                continue
            out[name] = dict(
                pos=env.mjData.qpos[a : a + 3].copy(),
                quat=env.mjData.qpos[a + 3 : a + 7].copy(),
                half_extent=self._extent(body),
            )
        return out

    def target(self) -> dict:
        """The task's primary object (what the task moves): name, kind, pos, quat, its start and its half extent."""
        t = self._env.truth()["primary_object"]
        out = dict(kind=t["kind"], names=list(t["names"]), pos=np.asarray(t.get("pos", t["value"]), float).copy(),
                   start=np.asarray(t["init_value"], float).copy())  # fmt: skip
        if "quat" in t:
            out["quat"] = np.asarray(t["quat"], float).copy()
        if t["kind"] == "body":
            out["half_extent"] = self._extent(self._env._bid(t["names"][0]))
        return out

    def progress(self) -> dict:
        """The judge's stages and score now: stage, total, normalized score, distance to goal (when the task has one)."""
        j = self._judge()
        r = j.r
        return dict(
            stage=int(j.completed_steps),
            total=int(j.total_steps),
            score=float(r.get("normalized_score", 0.0)),
            dist_to_goal=None if r.get("dist_to_goal_xy") is None else float(r["dist_to_goal_xy"]),
            stages=[dict(s) for s in r.get("step_results", [])],
        )

    def goal(self) -> np.ndarray:
        """Where the task wants its primary object (world xyz); a stub lift goal is the box raised `lift_height`.
        Tasks without a position goal return the object's current position."""
        env = self._env
        tgt = self.target()
        if env.split == "stub":
            if env.task_id == "Stub/lift_box":
                return tgt["start"] + np.array([0.0, 0.0, env.stub.lift_height])
            return self.pelvis()["pos"]
        task = env.truth().get("task", {})
        for key in ("goal_pos", "target_pos", "goal"):
            v = task.get(key)
            if v is not None and np.asarray(v).size >= 2:
                return np.asarray(v, float).reshape(-1)[:3].copy()
        return tgt["pos"]


class Facade:
    """The package's `env`. `session` is the takeover session (ticks, marks, notes, handback)."""

    def __init__(self, session, motor, view, blocks, *, task: str, instruction: str, K: dict | None = None):
        self._session = session
        self.K = dict(K or {})
        self.task = task
        self.instruction = instruction
        self.me = motor
        self.view = view
        self.blocks = blocks

    @property
    def t(self) -> int:
        return int(self._session.t)

    @property
    def tick(self) -> int:
        return int(self._session.tick)

    def handback(self, reason: str = "") -> None:
        self._session.request_handback(str(reason)[:MAX_NOTE_LEN])

    def mark(self, name: str) -> None:
        self._session.marks[str(name)[:60]] = int(self._session.tick)

    def note(self, text: str) -> None:
        if len(self._session.notes) < MAX_NOTES:
            self._session.notes.append(str(text)[:MAX_NOTE_LEN])
