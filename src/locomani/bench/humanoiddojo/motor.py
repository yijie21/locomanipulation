"""Nine whole-body bimanual SONIC primitives for HumanoidDojo warehouse box-carrying.

Exposes `env.me.{walk_to, turn, sidestep, posture, reach, grip, release, squeeze, hold}` over
78D SONIC+Dex3 actions (64D SONIC motion token + 7D left Dex3 + 7D right Dex3), routing every
action window through `IntentSelector` so fallback ticks are transparently counted.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from locomani.bench.humanoiddojo.config import ACTION_DIM, ACTION_HORIZON, TOKEN_DIM, TeacherConfig
from locomani.bench.humanoiddojo.env import HAND_OPEN, LEFT_HAND_CLOSED, RIGHT_HAND_CLOSED
from locomani.bench.humanoiddojo.math_utils import minjerk, rot_z, wrap_angle
from locomani.bench.humanoiddojo.planner import (
    FPS,
    MODE_IDLE,
    MODE_OBJECT_CARRYING,
    MODE_SLOW_WALK,
    MODE_SQUAT,
    PlannedMotion,
    SonicPlannerEncoder,
)

SIDES = ("left", "right")


@dataclass
class Outcome:
    ok: bool
    why: str = ""
    t0: int = 0
    t1: int = 0
    info: dict = field(default_factory=dict)

    def __iter__(self):
        return iter((self.ok, self.info))


def _hand_pose(side: str, closure: float) -> np.ndarray:
    c = float(np.clip(closure, 0.0, 1.0))
    closed = LEFT_HAND_CLOSED if side == "left" else RIGHT_HAND_CLOSED
    return ((1.0 - c) * HAND_OPEN + c * closed).astype(np.float32)


def _body29_from_env(env: Any) -> np.ndarray:
    """Read 29 body joints in MuJoCo order (preferring `env.body29()`, fallback for mock envs)."""
    if hasattr(env, "body29"):
        return np.asarray(env.body29(), dtype=np.float64).reshape(29)
    s = np.asarray(env.state43(), dtype=np.float64).reshape(43)
    return np.concatenate([s[0:22], s[29:36]], axis=0)


class HumanoidDojoMotor:
    """Task-agnostic 9-primitive motor facade over SONIC + whole-body IK + IntentSelector."""

    def __init__(
        self,
        env: Any,
        planner: SonicPlannerEncoder,
        cfg: TeacherConfig,
        *,
        step_cb: Callable[[np.ndarray, bool], None],
        intent: Any = None,
        ik_solver: Any = None,
    ):
        self.env = env
        self.planner = planner
        self.cfg = cfg
        self._step_cb = step_cb
        self.intent = intent
        self._ik = ik_solver
        self.ticks = 0
        self._l_closure = float(env.view.hand("left")["closure"])
        self._r_closure = float(env.view.hand("right")["closure"])
        self._squeeze_inward = 0.0
        self._hold_q29 = _body29_from_env(env)
        self.calls: list[dict] = []

    def _current_hand14(self) -> np.ndarray:
        return np.concatenate([_hand_pose("left", self._l_closure), _hand_pose("right", self._r_closure)], axis=0)

    def _execute_plan_window(self, plan: PlannedMotion, start_cursor: int, length: int, hand_seq: np.ndarray) -> None:
        idx = 0
        while idx < length:
            w = min(int(self.cfg.decide_every), ACTION_HORIZON, length - idx)
            pelvis = self.env.view.pelvis()
            toks = self.planner.encode_window(plan, start_cursor + idx, w, pelvis["quat"])
            intended = np.concatenate([toks, hand_seq[idx : idx + w]], axis=1).astype(np.float32)
            chosen = None
            if self.intent is not None:
                chosen, _ = self.intent.decide(intended, t=self.ticks)
            if chosen is not None:
                for k in range(w):
                    self._step_cb(chosen[k], False)
                    self.ticks += 1
            else:
                for k in range(w):
                    q_live = self.env.view.pelvis()["quat"]
                    tok = self.planner.encode_frame(plan, start_cursor + idx + k, q_live, playing=True)
                    act = np.concatenate([tok, hand_seq[idx + k]], axis=0).astype(np.float32)
                    self._step_cb(act, True)
                    self.ticks += 1
            idx += w

    def _record(self, name: str, t0: int, ok: bool, why: str = "", **info) -> Outcome:
        out = Outcome(ok=ok, why=why, t0=t0, t1=self.ticks, info=info)
        self.calls.append({"name": name, "ok": ok, "why": why, "t0": t0, "t1": self.ticks, "info": info})
        return out

    def hold(self, seconds: float = 0.5) -> Outcome:
        t0 = self.ticks
        n = max(1, int(round(float(seconds) * FPS)))
        pelvis = self.env.view.pelvis()
        plan = self.planner.make_hold_plan(
            base_quat=pelvis["quat"], q_src_mj=self._hold_q29, q_dst_mj=self._hold_q29,
            root_z=float(pelvis["pos"][2]), duration_s=max(0.3, float(seconds) + 0.2), blend_s=0.1,
        )
        hands = np.tile(self._current_hand14()[None, :], (n, 1))
        self._execute_plan_window(plan, 0, n, hands)
        return self._record("hold", t0, True, seconds=float(seconds))

    def _ramp_hand(self, side: str, target_closure: float, seconds: float) -> Outcome:
        t0 = self.ticks
        n = max(1, int(round(float(seconds) * FPS)))
        l0, r0 = self._l_closure, self._r_closure
        l1 = float(target_closure) if side in ("left", "both") else l0
        r1 = float(target_closure) if side in ("right", "both") else r0
        pelvis = self.env.view.pelvis()
        plan = self.planner.make_hold_plan(
            base_quat=pelvis["quat"], q_src_mj=self._hold_q29, q_dst_mj=self._hold_q29,
            root_z=float(pelvis["pos"][2]), duration_s=max(0.3, float(seconds) + 0.2), blend_s=0.1,
        )
        hands = np.zeros((n, 14), dtype=np.float32)
        for i in range(n):
            u = minjerk((i + 1) / n)
            hands[i, :7] = _hand_pose("left", l0 + u * (l1 - l0))
            hands[i, 7:] = _hand_pose("right", r0 + u * (r1 - r0))
        self._execute_plan_window(plan, 0, n, hands)
        self._l_closure, self._r_closure = l1, r1
        return self._record("hand_ramp", t0, True, side=side, closure=float(target_closure))

    def grip(self, side: str = "both", closure: float = 0.85, seconds: float = 0.35) -> Outcome:
        return self._ramp_hand(side, closure, seconds)

    def release(self, side: str = "both", seconds: float = 0.35) -> Outcome:
        self._squeeze_inward = 0.0
        return self._ramp_hand(side, 0.0, seconds)

    def walk_to(
        self,
        xy: tuple[float, float] | np.ndarray,
        yaw: float | None = None,
        *,
        speed: float = 0.30,
        tol_m: float = 0.08,
        yaw_tol: float = 0.12,
        timeout_s: float = 8.0,
        carry: bool = False,
    ) -> Outcome:
        t0 = self.ticks
        goal_xy = np.asarray(xy, dtype=np.float64).reshape(2)
        max_ticks = max(1, int(round(float(timeout_s) * FPS)))
        replan = max(25, int(self.cfg.replan_every))
        walk_mode = MODE_OBJECT_CARRYING if carry else MODE_SLOW_WALK
        prev_ctx: np.ndarray | None = None
        while self.ticks - t0 < max_ticks:
            pelvis = self.env.view.pelvis()
            diff = goal_xy - pelvis["pos"][:2]
            dist = float(np.linalg.norm(diff))
            yaw_err = 0.0 if yaw is None else wrap_angle(float(yaw) - pelvis["yaw"])
            if dist <= tol_m and abs(yaw_err) <= yaw_tol:
                self._hold_q29[:12] = _body29_from_env(self.env)[:12]
                return self._record("walk_to", t0, True, dist=round(dist, 3), yaw_err=round(yaw_err, 3))
            if dist > tol_m:
                world_dir = diff / max(dist, 1e-6)
                local_dir = rot_z(-pelvis["yaw"]) @ np.array([world_dir[0], world_dir[1], 0.0])
                raw_face = wrap_angle((np.arctan2(diff[1], diff[0]) if yaw is None else float(yaw)) - pelvis["yaw"])
                face_delta = float(np.clip(raw_face, -0.75, 0.75))
                if yaw is None and abs(raw_face) > 0.70:
                    local_dir = np.array([0.0, 0.0, 0.0])
                    mode, vel = MODE_IDLE, 0.0
                else:
                    mode, vel = walk_mode, float(min(speed, max(0.30, dist * 1.0)))
            else:
                local_dir = np.array([0.0, 0.0, 0.0])
                face_delta = float(np.clip(yaw_err, -0.75, 0.75))
                mode, vel = MODE_IDLE, 0.0
            plan = self.planner.plan_locomotion(
                base_quat=pelvis["quat"], body_q_mj=self._hold_q29, pelvis_z=float(pelvis["pos"][2]),
                mode=mode, target_vel=vel, move_dir_local=tuple(local_dir), face_yaw_delta_rad=face_delta,
                hold_upper_body=True, seed=1000 + self.ticks, context=prev_ctx,
            )
            step_n = min(replan, max_ticks - (self.ticks - t0), max(1, plan.num_frames - 6))
            hands = np.tile(self._current_hand14()[None, :], (step_n, 1))
            self._execute_plan_window(plan, 0, step_n, hands)
            prev_ctx = self.planner.extract_context(plan, step_n) if hasattr(self.planner, "extract_context") else None
        pelvis = self.env.view.pelvis()
        self._hold_q29[:12] = _body29_from_env(self.env)[:12]
        dist = float(np.linalg.norm(goal_xy - pelvis["pos"][:2]))
        return self._record("walk_to", t0, False, "timeout", dist=round(dist, 3))

    def turn(self, yaw: float, *, yaw_tol: float = 0.10, timeout_s: float = 5.0) -> Outcome:
        pelvis = self.env.view.pelvis()
        return self.walk_to(pelvis["pos"][:2], yaw=yaw, tol_m=0.5, yaw_tol=yaw_tol, timeout_s=timeout_s)

    def sidestep(self, left_m: float, fwd_m: float = 0.0, *, speed: float = 0.24, timeout_s: float = 5.0) -> Outcome:
        pelvis = self.env.view.pelvis()
        delta = rot_z(pelvis["yaw"]) @ np.array([float(fwd_m), float(left_m), 0.0])
        return self.walk_to(pelvis["pos"][:2] + delta[:2], yaw=pelvis["yaw"], speed=speed, timeout_s=timeout_s)

    def posture(self, z: float | None = None, pitch: float = 0.0, *, seconds: float = 0.8) -> Outcome:
        t0 = self.ticks
        pelvis = self.env.view.pelvis()
        n = max(1, int(round(float(seconds) * FPS)))
        q_dst = self._hold_q29.copy()
        q_dst[14] = float(np.clip(pitch, -0.35, 0.45))  # waist_pitch_joint
        target_z = float(pelvis["pos"][2]) if z is None else float(np.clip(z, 0.50, 0.80))
        if z is not None and target_z < pelvis["pos"][2] - 0.05:
            plan = self.planner.plan_locomotion(
                base_quat=pelvis["quat"], body_q_mj=q_dst, pelvis_z=target_z,
                mode=MODE_SQUAT, target_vel=0.0, hold_upper_body=True, seed=2000 + self.ticks,
            )
            n = min(n, plan.num_frames)
        else:
            plan = self.planner.make_hold_plan(
                base_quat=pelvis["quat"], q_src_mj=self._hold_q29, q_dst_mj=q_dst,
                root_z=target_z, duration_s=max(0.3, float(seconds)), blend_s=float(seconds),
            )
        hands = np.tile(self._current_hand14()[None, :], (n, 1))
        self._execute_plan_window(plan, 0, n, hands)
        self._hold_q29 = q_dst
        return self._record("posture", t0, True, z=round(target_z, 3), pitch=round(float(pitch), 3))

    def _solve_arm_target(
        self,
        targets: dict[str, np.ndarray],
        orientations: dict[str, np.ndarray | None],
        *,
        use_waist: bool = False,
        waist_pitch: float | None = None,
    ) -> np.ndarray:
        q_seed = self._hold_q29.copy()
        if waist_pitch is not None:
            q_seed[12:15] = [0.0, 0.0, float(np.clip(waist_pitch, -0.20, 0.35))]
        if self._ik is not None:
            pelvis = self.env.view.pelvis()
            try:
                return np.asarray(
                    self._ik(pelvis, q_seed, targets, orientations, use_waist=bool(use_waist)),
                    dtype=np.float64,
                ).reshape(29)
            except TypeError:
                try:
                    return np.asarray(self._ik(pelvis, q_seed, targets, orientations), dtype=np.float64).reshape(29)
                except TypeError:
                    return np.asarray(self._ik(q_seed, targets, orientations), dtype=np.float64).reshape(29)
        return q_seed

    def reach(
        self,
        side: str,
        pos: np.ndarray | dict[str, np.ndarray],
        rot: np.ndarray | dict[str, np.ndarray | None] | None = None,
        *,
        seconds: float = 0.8,
        tol_m: float = 0.04,
        use_waist: bool = False,
        waist_pitch: float | None = None,
    ) -> Outcome:
        t0 = self.ticks
        if side == "both":
            targets = {s: np.asarray(pos[s], dtype=np.float64).reshape(3) for s in SIDES}
            rots = {s: (rot[s] if isinstance(rot, dict) else rot) for s in SIDES}
        else:
            if side not in SIDES:
                raise ValueError(f"side must be 'left', 'right', or 'both', got {side!r}")
            targets = {side: np.asarray(pos, dtype=np.float64).reshape(3)}
            rots = {side: rot if isinstance(rot, np.ndarray) else None}
        q_dst = self._solve_arm_target(targets, rots, use_waist=use_waist, waist_pitch=waist_pitch)
        n = max(1, int(round(float(seconds) * FPS)))
        pelvis = self.env.view.pelvis()
        plan = self.planner.make_hold_plan(
            base_quat=pelvis["quat"], q_src_mj=self._hold_q29, q_dst_mj=q_dst,
            root_z=float(pelvis["pos"][2]), duration_s=max(0.3, float(seconds)), blend_s=float(seconds),
        )
        hands = np.tile(self._current_hand14()[None, :], (n, 1))
        self._execute_plan_window(plan, 0, n, hands)
        self._hold_q29 = q_dst
        errs = {s: float(np.linalg.norm(self.env.view.wrist(s)["palm"] - p)) for s, p in targets.items()}
        max_err = max(errs.values())
        return self._record("reach", t0, max_err <= tol_m, "" if max_err <= tol_m else "miss", max_err_m=round(max_err, 4))

    def squeeze(self, inward_m: float = 0.04, seconds: float = 0.45) -> Outcome:
        """Push both palms inward symmetrically for handleless cardboard box carrying."""
        t0 = self.ticks
        pelvis = self.env.view.pelvis()
        y_left = rot_z(pelvis["yaw"]) @ np.array([0.0, 1.0, 0.0])
        lp = self.env.view.wrist("left")["palm"] - float(inward_m) * y_left
        rp = self.env.view.wrist("right")["palm"] + float(inward_m) * y_left
        self._squeeze_inward = float(inward_m)
        out = self.reach("both", {"left": lp, "right": rp}, seconds=seconds, tol_m=0.06)
        return self._record("squeeze", t0, out.ok, out.why, inward_m=float(inward_m), **out.info)
