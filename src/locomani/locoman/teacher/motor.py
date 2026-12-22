"""The teacher's motor layer on SONIC v1.1: the main motor's nine primitives and `arms_home` over a kinematic
reference.

`LocomanMotor` keeps a whole-body reference (a `PlannedMotion` and a cursor, plus the two hand closures). Each
primitive replaces that reference and steps the episode at 50 Hz until it is done or times out, returning an
`Outcome(ok, why, t0, t1, info)`; the next primitive starts from where the robot actually is. Nothing here knows a
task or a scene layout.

    walk_to(xy, yaw)      planner SLOW_WALK (mode 1) toward the goal, facing its travel direction or `yaw`; IDLE
                          (mode 0) to turn in place and to stop; arms held at the reference's upper body. Its outcome
                          splits the rest into `ahead_err_m` and `side_err_m`; a walk that steps on the spot for
                          `walk_stall_s` stands and ends (`stalled`)
    turn(yaw)             walk_to in place
    sidestep(left, fwd)   walk_to in the pelvis frame, heading kept
    posture(z, pitch)     pelvis height and torso lean by whole-body IK (feet planted) as a min-jerk joint trajectory,
                          or planner IDLE_SQUAT (mode 4) when `MotorConfig.squat == "planner"`; neither: stand up
    reach(side, pos, R)   palm point(s) along straight legs through `via`, whole-body IK at waypoints, min-jerk between
                          them; during the settle the target is re-solved shifted by the measured miss (`reach_corrections`);
                          `settle=` sets that wait per call (0: none)
                          Without `R` (and nothing held) the palm's orientation is free, the elbows fold to their own
                          limit and legs and waist stay at the reference unless the hands need them. With `R` from
                          elbows folded that far, the IK is anchored at the standing arms (`folded_start`)
    grip / release        hand closure ramps on action[64:66] (side "left", "right" or "both"); release ends a squeeze
    squeeze(inward, s)    both palm points pushed towards each other (an offset in the pelvis yaw frame that the
                          reference keeps through posture, hold and walk_to until release, or a reach without keep_squeeze)
    hold(seconds)         the reference as it is
    arms_home()           waist and arms back to the planner's standing upper body as a min-jerk joint trajectory (no
                          IK), hands opened: the posture a walk and a reach are known from. For arms the student left
                          raised: a walk holds the upper body it starts with, and a reach with a wrist rotation that
                          starts from folded arms bows the trunk instead of unfolding them. Needs room below the hands

Walking replans every `TeacherConfig.replan_every` ticks, except that a robot still standing on a walking plan keeps
it for `walk_start_s` (a plan made again before the first foot lifts starts the step over). With
`MotorConfig.context_frames` (default) the planner's
context is the last 4 measured frames at its 30 Hz spacing (pelvis position, orientation, 29 joints) expressed in the
heading of the oldest one, whose quaternion re-aligns the output; the new plan's frame 0 is that frame, so the robot is
at frame 5 now. Without it the legacy static context (4 identical frames, identity quaternion) is used and the plan
starts at frame 0. Measured on the stub (5 s at 0.34 m/s, mode 1): every 10 ticks 0.88 m legacy vs 1.75 m with
context, every 25 ticks 1.33 m vs 1.81 m.

Tokens: every tick needs a 64-D token. At each decision (every `decide_every` ticks, cut short at a walk replan or a
new reference) the motor encodes its reference for the coming ticks and asks `intent` (an `intent.IntentSelector`) to
pick a student sample; when there is none or it refuses, the reference is encoded tick by tick from the live pelvis
orientation (fallback tokens, Q7 C) with the motor's hand closures.

IK runs on the env's own MjModel (a private MjData, indices from joint names) through `EnvIK`, an `ArmIK` built on a
loaded model; the palm point is the mean of the thumb_0 / middle_0 / index_0 bodies in the wrist frame.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from locomani.locoman import g1
from locomani.locoman.planner import PlannedMotion
from locomani.locoman.teacher.config import MotorConfig, TeacherConfig

SIDES = ("left", "right")
MODE_IDLE, MODE_SLOW_WALK, MODE_SQUAT = 0, 1, 4
FPS = 50
FINGER_BODIES = ("thumb_0", "middle_0", "index_0")
DEFAULT_PALM = (0.11, 0.0, 0.0)
CONTEXT_START = 5  # 3 planner frames at 30 Hz = 5 ticks at 50 Hz: where "now" is in a context-started plan
ARM_PRIOR = 0.008  # per rad: WholeBodyIK's own posture weight, kept for the arms (the trunk gets trunk_weight)
ELBOWS = np.array([18, 25])  # the two elbows among the 29 body joints


@dataclass
class Outcome:
    ok: bool
    why: str = ""
    t0: int = 0  # motor ticks (= teacher ticks since takeover)
    t1: int = 0
    info: dict = field(default_factory=dict)

    def __iter__(self):  # `ok, info = me.walk_to(...)`
        return iter((self.ok, self.info))


def minjerk(u: float) -> float:
    u = float(np.clip(u, 0.0, 1.0))
    return u * u * u * (10 - 15 * u + 6 * u * u)


def wrap(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)


def yaw_of(q) -> float:
    w, x, y, z = (float(v) for v in q)
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rot_y(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def quat_of(m) -> np.ndarray:
    from locomani.primitives.arm_ik import _mat2quat

    return g1.quat_normalize(np.asarray(_mat2quat(np.asarray(m)), dtype=np.float64))


def mat_of(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in g1.quat_normalize(q))
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def expmap(v) -> np.ndarray:
    a = float(np.linalg.norm(v))
    if a < 1e-9:
        return np.eye(3)
    k = np.asarray(v, float) / a
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(a) * kx + (1 - np.cos(a)) * (kx @ kx)


def rotvec(m) -> np.ndarray:
    from locomani.primitives.whole_body_ik import rotvec as _rv

    return _rv(np.asarray(m))


def sides_of(side: str) -> tuple[str, ...]:
    if side == "both":
        return SIDES
    if side not in SIDES:
        raise ValueError(f"side must be 'left', 'right' or 'both', not {side!r}")
    return (side,)


def make_envik(model):
    """An `ArmIK` on an already loaded MjModel (the env's), with its own MjData; joints found by name."""
    import mujoco

    from locomani.primitives.arm_ik import ArmIK

    class EnvIK(ArmIK):
        def __init__(self, m):  # noqa: D401 - ArmIK.__init__ loads a file; this one adopts a model
            self._mj = mujoco
            self.model = m
            self.data = mujoco.MjData(m)
            self.jids = [int(m.joint(n).id) for n in g1.BODY_JOINTS]
            self.qadr = np.array([m.jnt_qposadr[j] for j in self.jids])
            self.dadr = np.array([m.jnt_dofadr[j] for j in self.jids])
            pelvis = int(m.body(g1.PELVIS_BODY).id)
            free = [
                j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE and m.jnt_bodyid[j] == pelvis
            ]
            if not free:
                raise KeyError("no free joint on the pelvis")
            self.base_qadr = int(m.jnt_qposadr[free[0]])
            self.palm_bid = {s: int(m.body(g1.WRIST_BODIES[s]).id) for s in SIDES}
            self.lo = np.array([m.jnt_range[j][0] for j in self.jids])
            self.hi = np.array([m.jnt_range[j][1] for j in self.jids])

    return EnvIK(model)


def palm_offset(model, data) -> np.ndarray:
    """The palm point in the wrist_yaw_link frame: the mean of the finger base bodies (left hand; mirrored right)."""
    try:
        w = int(model.body(g1.WRIST_BODIES["left"]).id)
        rot = data.xmat[w].reshape(3, 3)
        pts = [rot.T @ (data.xpos[int(model.body(f"left_hand_{n}_link").id)] - data.xpos[w]) for n in FINGER_BODIES]
        off = np.mean(pts, axis=0)
        off[1] = 0.0  # the hand is symmetric about the wrist's x-z plane up to a millimetre
        return off
    except KeyError:
        return np.asarray(DEFAULT_PALM, dtype=np.float64)


class Ramp:
    """A hand closure command: v0 at motor tick k0, linear to v1 at k1, v1 after."""

    def __init__(self, v0: float, v1: float = None, k0: int = 0, k1: int = 0):
        self.v0, self.v1 = float(v0), float(v0 if v1 is None else v1)
        self.k0, self.k1 = int(k0), int(k1)

    def __call__(self, k: int) -> float:
        if k >= self.k1 or self.k1 <= self.k0:
            return self.v1 if k >= self.k0 else self.v0
        u = (k - self.k0) / (self.k1 - self.k0)
        return self.v0 + (self.v1 - self.v0) * float(np.clip(u, 0.0, 1.0))


class SimpleStepper:
    """A stepper for running the motor outside a takeover (smoke, probes): env.step and per-kind tick counts."""

    def __init__(self, env):
        self.env = env
        self.t = 0
        self.kinds: dict[str, int] = {}
        self.fell_at = None
        self.tilt_max = 0.0
        self._fresh = True

    def obs(self):
        if not self._fresh:
            self.env._last_obs = self.env.get_gr00t_obs()
            self._fresh = True
        return self.env._last_obs

    def step(self, action, kind: str, mask=None) -> None:
        _obs, info, _done, outcome = self.env.step(np.asarray(action, np.float32), render_obs=False)
        self._fresh = False
        self.t += 1
        self.kinds[kind] = self.kinds.get(kind, 0) + 1
        self.tilt_max = max(self.tilt_max, float(info["pelvis_tilt_deg"]))
        if outcome == "fall_down" and self.fell_at is None:
            self.fell_at = self.t


class LocomanMotor:
    """The ten primitives on one env. `step(action, kind, mask=None)` advances the episode one tick (the takeover
    session's stepper; `SimpleStepper(env).step` outside a takeover); `intent` picks student samples (None: always
    encode); `planner` is a `PlannerEncoder` (default: the env's boot planner, whose active plan this changes)."""

    def __init__(
        self,
        env,
        intent=None,
        cfg: TeacherConfig | None = None,
        *,
        step=None,
        planner=None,
        hands: tuple[float, float] | None = None,
    ):
        self.env = env
        self.cfg = cfg or TeacherConfig()
        self.mc: MotorConfig = self.cfg.motor
        self.intent = intent
        self.stepper = SimpleStepper(env) if step is None else None
        self._step = self.stepper.step if step is None else step
        self.pe = planner if planner is not None else env._boot_planner
        self.perm = np.asarray(self.pe.mujoco_to_isaaclab, dtype=np.int64)
        self.inv = np.argsort(self.perm)
        m, d = env.mjModel, env.mjData
        self.m, self.d, self.im = m, d, env.im
        self.ik = make_envik(m)
        self.offset = palm_offset(m, d)
        self._wrist = {"left": env._lw_id, "right": env._rw_id}
        self.k = 0  # motor ticks
        h = (env.last_lhc, env.last_rhc) if hands is None else hands
        self.hand = {s: Ramp(float(v)) for s, v in zip(SIDES, h, strict=True)}
        self.squeeze_off: dict[str, np.ndarray] = {}
        self.hist: deque = deque([self._frame()] * 8, maxlen=12)
        self.window: deque = deque()
        self._next_change: int | None = None
        self.calls: list[dict] = []
        self.squat_z: float | None = None
        self.stand_z = float(np.clip(d.qpos[self.im.base_qpos + 2], 0.70, 0.80))
        self.plan: PlannedMotion = None
        self.cursor = 0
        self.resync()

    # -- measured state ----------------------------------------------------------------------------------------------
    def speed(self) -> float:
        """Horizontal pelvis speed (m/s) over the last 10 ticks of the history."""
        if len(self.hist) < 2:
            return 0.0
        n = min(10, len(self.hist) - 1)
        return float(np.linalg.norm(self.hist[-1][0][:2] - self.hist[-1 - n][0][:2]) * FPS / n)

    def _frame(self):
        d, b = self.d, self.im.base_qpos
        return d.qpos[b : b + 3].copy(), d.qpos[b + 3 : b + 7].copy(), d.qpos[self.im.body_qpos].copy()

    def pelvis(self):
        b = self.im.base_qpos
        return self.d.qpos[b : b + 3].copy(), self.d.qpos[b + 3 : b + 7].copy()

    def yaw(self) -> float:
        return yaw_of(self.pelvis()[1])

    def joints(self) -> np.ndarray:
        return self.d.qpos[self.im.body_qpos].copy()

    def palm(self, side: str):
        """Measured palm point (world) and wrist rotation."""
        w = self._wrist[side]
        rot = self.d.xmat[w].reshape(3, 3).copy()
        return self.d.xpos[w] + rot @ self.offset, rot

    def _base_quat(self) -> np.ndarray:
        return self.pelvis()[1]

    # -- reference ---------------------------------------------------------------------------------------------------
    def ref_frame(self, cursor: int | None = None):
        """(pos, quat, q_mj29) of the reference at `cursor` (default: now; past the end, the last frame)."""
        c = min(self.cursor if cursor is None else int(cursor), self.plan.num_frames - 1)
        return self.plan.pos[c].copy(), self.plan.quat_world[c].copy(), self.plan.q_isaac[c][self.inv].copy()

    def _set_plan(self, plan: PlannedMotion, cursor: int = 0, next_change: int | None = None) -> None:
        self.plan, self.cursor = plan, int(cursor)
        self.window.clear()
        self._next_change = next_change

    def _static(self, quat, joints, pos=None) -> PlannedMotion:
        p = self.pelvis()[0] if pos is None else np.asarray(pos, float)
        return PlannedMotion.from_mujoco(np.tile(p, (2, 1)), np.tile(quat, (2, 1)), np.tile(joints, (2, 1)))

    def resync(self) -> None:
        """Hold where the robot is: measured joints, measured heading upright (after a block moved the robot)."""
        pos, quat = self.pelvis()
        self._set_plan(self._static(g1.calc_heading_quat(quat), self.joints(), pos))

    def hands_at(self, k: int) -> np.ndarray:
        return np.array([self.hand[s](k) for s in SIDES], dtype=np.float32)

    def preview(self, n: int) -> np.ndarray:
        """(n, 66) intended actions for the next n ticks: the reference encoded from the current pelvis orientation."""
        bq = self._base_quat()
        out = np.zeros((n, 66), dtype=np.float32)
        for i in range(n):
            out[i, :64] = self.pe.encode_window(self.plan, self.cursor + i, bq)
            out[i, 64:] = self.hands_at(self.k + i)
        return out

    def live_action(self, ahead: int = 0) -> np.ndarray:
        bq = self._base_quat()
        tok = self.pe.encode_window(self.plan, self.cursor + ahead, bq)
        return np.r_[tok, self.hands_at(self.k + ahead)].astype(np.float32)

    # -- ticking -----------------------------------------------------------------------------------------------------
    def _decide(self) -> None:
        w = self.cfg.decide_every
        if self._next_change is not None and self._next_change > self.k:
            w = min(w, self._next_change - self.k)
        w = max(1, w)
        choice = None
        if self.intent is not None:
            choice = self.intent.decide(self.preview(w), t=self.k)
        if choice is None:
            self.window.extend([(None, "fallback")] * w)
        else:
            self.window.extend((np.asarray(a, np.float32), "sampled") for a in choice[:w])

    def tick(self) -> None:
        if not self.window:
            self._decide()
        action, kind = self.window.popleft()
        if action is None:
            action = self.live_action()
        self._step(action, kind)
        self.cursor += 1
        self.k += 1
        self.hist.append(self._frame())

    def run_actions(self, actions, kind: str = "block", masks=None) -> None:
        """Execute given actions (a block's), then hold where the robot ends up."""
        self.window.clear()
        for i, a in enumerate(np.asarray(actions, np.float32)):
            self._step(a, kind, None if masks is None else masks[i])
            self.cursor += 1
            self.k += 1
            self.hist.append(self._frame())
        h = np.asarray(actions[-1][64:], dtype=float) if len(actions) else self.hands_at(self.k)
        self.hand = {s: Ramp(float(v)) for s, v in zip(SIDES, h, strict=True)}
        self.resync()

    def _run(self, name: str, args: dict, update, timeout_ticks: int) -> Outcome:
        t0 = self.k
        tilt = 0.0
        out = None
        while out is None:
            out = update(self.k - t0)
            if out is not None:
                break
            if self.k - t0 >= timeout_ticks:
                out = Outcome(False, f"{name}: timeout after {timeout_ticks} ticks")
                break
            self.tick()
            tilt = max(tilt, g1.pelvis_tilt_and_roll_deg(self._base_quat())[0])
        out.t0, out.t1 = t0, self.k
        out.info.setdefault("tilt_max_deg", round(tilt, 1))
        out.info.setdefault("fell", bool(self.env.check_fall()[0]))
        self.calls.append(
            dict(name=name, args=_plain(args), ok=out.ok, why=out.why, t0=t0, t1=self.k, info=_plain(out.info))
        )
        return out

    # -- walking -----------------------------------------------------------------------------------------------------
    def _context(self):
        hist = list(self.hist)

        def at(back: float):
            i = len(hist) - 1 - back
            i0 = max(int(np.floor(i)), 0)
            i1 = max(min(i0 + 1, len(hist) - 1), 0)
            w = float(i - np.floor(i)) if i >= 0 else 0.0
            p = (1 - w) * hist[i0][0] + w * hist[i1][0]
            q = g1.quat_slerp(hist[i0][1], hist[i1][1], w)
            j = (1 - w) * hist[i0][2] + w * hist[i1][2]
            return p, q, j

        frames = [at((3 - n) * FPS / 30.0) for n in range(4)]
        p0, q0, _ = frames[0]
        h0 = g1.calc_heading_quat(q0)
        hinv = g1.quat_conj(h0)
        yaw0 = yaw_of(h0)
        rt = rot_z(-yaw0)[:2, :2]
        ctx = np.zeros((4, 36))
        for n, (p, q, j) in enumerate(frames):
            ctx[n, :2] = rt @ (p[:2] - p0[:2])
            ctx[n, 2] = p[2]
            ctx[n, 3:7] = g1.quat_mul(hinv, q)
            ctx[n, 7:] = j
        return ctx, q0

    def _replan(self, mode: int, vel: float, goal_xy, want_yaw: float, next_change: int | None) -> None:
        """A planner plan toward `goal_xy` (None: in place) facing `want_yaw` (world), arms held at the reference."""
        q_in = self.joints()
        q_in[12:] = self.ref_frame()[2][12:]
        z = float(self.pelvis()[0][2]) if self.squat_z is None else self.squat_z
        if self.mc.context_frames:
            ctx, q0 = self._context()
            base, cursor = q0, CONTEXT_START
        else:
            ctx, base, cursor = None, self._base_quat(), 0
        yaw0 = yaw_of(base)
        p = self.pelvis()[0][:2]
        move = (1.0, 0.0, 0.0)
        if goal_xy is not None:
            local = rot_z(-yaw0)[:2, :2] @ (np.asarray(goal_xy, float) - p)
            if np.linalg.norm(local) > 1e-6:
                move = (float(local[0]), float(local[1]), 0.0)
        plan = self.pe.plan_locomotion(
            base_quat=base,
            body_q_mujoco=q_in,
            current_pelvis_z=z,
            mode=mode,
            target_vel=float(vel),
            move_dir_local=move,
            face_yaw_delta_rad=wrap(want_yaw - yaw0),
            hold_upper_body=True,
            context=ctx,
        )
        self._set_plan(plan, cursor, next_change)

    def _walk_plan(self, st: dict, goal, d, cy: float, want: float, speed: float) -> None:
        """walk_to's next plan from its state `st`: stand near the goal, else walk on towards `goal`.
        `d`: the goal from the pelvis (world xy), `cy` the pelvis yaw, `want` the facing to reach."""
        mc, cfg = self.mc, self.cfg
        err, dist = wrap(want - cy), float(np.linalg.norm(d))
        # the tracker delivers ~70 % of a facing change and ignores a few degrees: integrate the residual
        small = abs(err) < mc.yaw_i_band
        st["yaw_i"] = float(np.clip(st["yaw_i"] + mc.yaw_ki * err, -mc.yaw_i_max, mc.yaw_i_max)) if small else 0.0
        cmd = want + st["yaw_i"]
        nxt = self.k + cfg.replan_every
        local = rot_z(-cy)[:2, :2] @ d
        # a facing change is made while walking, also a large one to a goal behind: turned out standing first, a
        # robot holding a box drifts ~10 cm and is left with a sideways rest it cannot step (BC1, 20 roots,
        # 2026-12-20: carry walks there 7 of 11 turning first, 10 of 12 turning on the way; stance walks the same)
        st["walk"] = not st["near"]
        if not st["walk"]:
            self._replan(MODE_IDLE, 0.0, None, cmd, nxt)
            return
        # sideways the planner needs a larger command to step at all (stub: 0.1 m/s right did not move)
        side = st["side"] = bool(abs(local[1]) > abs(local[0]))
        if st["shuffle"] is None:
            st["shuffle"] = side
        lo, gain = (mc.side_min_speed, mc.side_gain) if side else (mc.walk_min_speed, mc.walk_gain)
        vel = float(np.clip(gain * dist, lo, max(speed, lo)))
        self._replan(MODE_SLOW_WALK, vel, goal, cmd, nxt)

    def walk_to(self, xy, yaw: float | None = None, *, speed: float | None = None, face: str = "auto") -> Outcome:
        """Walk the pelvis to `xy` (world; extra entries ignored) and turn to `yaw` (world, rad; None: the walk's
        own heading). face "auto": a walk longer than face_travel_min_m faces its travel direction until close,
        "fixed": keeps the heading it starts with (or `yaw`).

        ok: the pelvis ends within 2.5 x stop_tolerance of `xy` (12.5 cm). info: `pos_err_m` and its two parts in the
        frame of the facing asked for, `ahead_err_m` (positive: the goal is still ahead) and `side_err_m` (positive:
        the goal is to the left), `yaw_err_deg`, `walked_m`, `stalled`; a walk that times out carries them too.
        A rest ahead or behind can be walked off (stub: 10 cm either way ends within 2 cm). A sideways rest under about
        12 cm cannot: the planner's sideways stride is 0.25 to 0.3 m, its slower plans and its specific root target move
        the root in the plan and not the robot (stub, 5 to 13 cm, 2026-12-21). Reaches take world targets and absorb it.

        `stalled`: on walking plans neither the rest (by walk_stall_m) nor the facing (by walk_stall_rad) changed for
        walk_stall_s: the robot steps on the spot. Within the 12.5 cm it then turns and settles where it is; farther
        off it stands at once and the walk ends not ok ("stalled ... from the goal") with the ticks it would have
        spent there. A robot that moves, also the wrong way, is not stalled: a walk backwards on the stub drifts 10 cm
        forward for 2 s and then arrives."""
        mc, cfg = self.mc, self.cfg
        goal = np.asarray(xy, dtype=float).reshape(-1)[:2]
        speed = float(np.clip(speed or mc.walk_speed, mc.walk_min_speed, 0.8))
        p0 = self.pelvis()[0][:2]
        yaw0 = self.yaw()
        dist0 = float(np.linalg.norm(goal - p0))
        end_yaw = yaw0 if yaw is None else float(yaw)
        travel = face == "auto" and dist0 > mc.face_travel_min_m
        turn = abs(wrap(end_yaw - yaw0)) + (np.pi / 2 if travel else 0.0)
        timeout = int(FPS * (dist0 / speed + turn / 0.6 + mc.walk_timeout_s + mc.settle_s))
        st = {"settle": None, "last": None, "near": False, "yaw_i": 0.0, "side": False, "walk": False}
        st["shuffle"] = None  # whether the walk set off sideways (decided by its first walking plan)
        st["mark"] = None  # (tick, distance, facing error, which facing) when the rest or the facing last changed
        st["stalled"] = False
        stall = int(FPS * mc.walk_stall_s)
        ce, se = float(np.cos(end_yaw)), float(np.sin(end_yaw))

        def rest(p, cy) -> dict:
            d = goal - p[:2]
            return dict(
                goal=[round(float(v), 3) for v in goal],
                pos_err_m=round(float(np.linalg.norm(d)), 3),
                ahead_err_m=round(float(ce * d[0] + se * d[1]), 3),
                side_err_m=round(float(ce * d[1] - se * d[0]), 3),
                yaw_err_deg=round(float(np.degrees(wrap(end_yaw - cy))), 1),
                walked_m=round(float(np.linalg.norm(p[:2] - p0)), 3),
                stalled=st["stalled"],
            )

        def update(t):
            p, q = self.pelvis()
            cy = yaw_of(q)
            d = goal - p[:2]
            dist = float(np.linalg.norm(d))
            if t >= timeout:  # here and not in `_run`, for the rest in the outcome
                return Outcome(False, f"walk_to: timeout after {timeout} ticks", info=rest(p, cy))
            if st["settle"] is not None:
                if t >= st["settle"]:
                    ok = dist <= 2.5 * mc.stop_tolerance  # the near band; the robot may drift while it settles
                    why = "" if ok else f"{'stalled' if st['stalled'] else 'ended'} {dist:.2f} m from the goal"
                    return Outcome(ok, why, info=rest(p, cy))
                return None
            # hysteresis: stepping to turn moves the pelvis a few cm; it is near until it leaves 2.5x the tolerance
            # the planner stops a few steps late: switch to standing earlier the faster the pelvis moves. A walk that
            # set off sideways runs a stride past its goal (stub, 0.15 to 0.25 m to the side: 13 to 17 cm off without
            # a lead, 4 to 8 cm with side_lead_s); one that ends sideways after walking a curve stops short with any
            lead = mc.side_lead_s if st["shuffle"] else 0.0 if st["side"] else mc.stop_lead_s
            enter = mc.stop_tolerance + lead * self.speed()
            st["near"] = dist < (max(2.5 * mc.stop_tolerance, enter) if st["near"] else enter)
            want = float(np.arctan2(d[1], d[0])) if travel and dist > 0.25 else end_yaw
            if st["near"] and abs(wrap(end_yaw - cy)) < mc.yaw_tolerance:
                st["settle"] = t + int(FPS * mc.settle_s)
                self._replan(MODE_IDLE, 0.0, None, end_yaw + st["yaw_i"], None)
                return None
            # a walk that steps on the spot: a sideways rest smaller than the stride, or a robot that cannot get going
            # (BC1, 136 recorded walks, 2026-12-21: 10 would have ended here, 7 of them walks that failed 150 to 340
            # ticks later; of the other 3 two stood 10 and 12 cm off, one 14 cm off)
            if st["near"] or not stall:
                st["mark"] = None
            else:
                facing = bool(travel and dist > 0.25)
                yerr = abs(wrap(want - cy))
                m = st["mark"]
                moved = m is None or abs(dist - m[1]) > mc.walk_stall_m or abs(yerr - m[2]) > mc.walk_stall_rad
                if moved or m[3] != facing:
                    st["mark"] = (t, dist, yerr, facing)
                elif t - m[0] >= stall:
                    st["stalled"], st["mark"] = True, None
                    if dist > 2.5 * mc.stop_tolerance:
                        st["settle"] = t + int(FPS * mc.settle_s)
                        self._replan(MODE_IDLE, 0.0, None, cy, None)
                        return None
                    st["near"], st["last"] = True, t  # as near as it gets: turn and settle here
                    self._walk_plan(st, goal, d, cy, want, speed)
                    return None
            due = st["last"] is None or t - st["last"] >= cfg.replan_every
            # a walking plan made again before the first foot leaves the ground starts over and the robot never steps
            # (stub, arms held forward, goal 0.26 m diagonally: 258 ticks on the spot with a plan every 25 ticks, there
            # in 77 with one every 50): a robot that stands on a walking plan keeps it for walk_start_s
            if (
                due
                and st["walk"]
                and t - st["last"] < int(FPS * mc.walk_start_s)
                and self.speed() < mc.walk_start_speed
            ):
                due = False
            if due:
                st["last"] = t
                self._walk_plan(st, goal, d, cy, want, speed)
            return None

        out = self._run("walk_to", dict(xy=goal, yaw=yaw, speed=speed, face=face), update, timeout)
        if st["settle"] is None:  # gave up while walking: stand, or the next primitive starts on a walking reference
            self._replan(MODE_IDLE, 0.0, None, self.yaw(), None)
        return out

    def turn(self, yaw: float) -> Outcome:
        return self.walk_to(self.pelvis()[0][:2], yaw, face="fixed")

    def sidestep(self, left: float = 0.0, forward: float = 0.0) -> Outcome:
        """Move the pelvis `left` (and `forward`) metres in its own frame, keeping the heading."""
        yaw = self.yaw()
        goal = self.pelvis()[0][:2] + rot_z(yaw)[:2, :2] @ np.array([forward, left], dtype=float)
        return self.walk_to(goal, yaw, face="fixed")

    # -- whole-body IK -----------------------------------------------------------------------------------------------
    def _solver(self, pelvis_height_target=None, free: bool = False, stand_arms: bool = False):
        """A whole-body IK anchored at the measured state, seeded with the reference's joints. `free`: for a reach
        that leaves the palms' orientation open (`_free_prior`), the elbows may fold past a right angle.
        `stand_arms`: anchored at the measured legs and waist and the planner's standing arms: the posture the IK
        stays near and the centre of mass it balances around are those of hanging arms (`reach`)."""
        from locomani.primitives.whole_body_ik import WholeBodyIK

        pos, quat = self.pelvis()
        mc = self.mc
        fold = dict(elbow_min_deg=mc.elbow_min_deg) if free else {}
        joints = self.joints()
        if stand_arms:
            joints[15:] = self.pe.default_angles[15:]
        solver = WholeBodyIK(
            self.ik,
            dict(joints=joints, pelvis=dict(pos=pos, quat=quat)),
            mc,
            tool_offset=tuple(self.offset),
            knee_max=mc.knee_max,
            pelvis_forward_max=mc.pelvis_forward_max,
            pelvis_height_target=pelvis_height_target,
            jacobian="analytic",
            **fold,
        )
        if pelvis_height_target is not None:
            solver.hi[2] = max(solver.hi[2], pelvis_height_target + 0.01)
        x = solver.initial.copy()
        x[4:] = self.ref_frame()[2]
        solver.seed = np.clip(x, solver.lo, solver.hi)
        return solver

    def _free_prior(self) -> dict:
        """`solve` arguments of a reach that leaves the palms' orientation open (hands pulled back to the body): legs
        and waist stay at the reference unless the hands need them, and the arms lean toward the planner's standing
        arms. With the trunk as free as the arms such a reach twists the waist by more than 1 rad, leans back and
        squats, postures SONIC stumbles on; toward the posture they start in, arms held forward come back with locked
        elbows and wrists. Only for that reach: with palms held to a rotation the stiff trunk costs the far arm its
        way (BC1, 2026-12-20: a hug reach 0.5 m to the side put the shoulder at -2.9 rad and ended 15 cm off; with
        the IK's own prior the waist turns 0.3 rad and it ends 4 to 6 cm off)."""
        weights = np.full(29, ARM_PRIOR)
        weights[:15] = self.mc.trunk_weight
        posture = self.ref_frame()[2]
        posture[15:] = self.pe.default_angles[15:]
        return dict(posture=posture, posture_weights=weights)

    def _ref_palms(self, solver) -> dict:
        """Palm points (world) and wrist rotations of the reference joints placed at the measured pelvis."""
        x = solver.initial.copy()
        x[4:] = self.ref_frame()[2]
        pts = solver.tools(x)
        d = self.ik.data
        return {s: (pts[i].copy(), d.xmat[self.ik.palm_bid[s]].reshape(3, 3).copy()) for i, s in enumerate(SIDES)}

    def _blend_plan(self, frames: list, durations: list[float]) -> tuple[PlannedMotion, int]:
        """A 50 Hz reference through `frames` [(pos, quat, q29)], min-jerk per leg; returns (plan, ticks)."""
        pos, quat, q = [frames[0][0]], [frames[0][1]], [frames[0][2]]
        for (pa, qa, ja), (pb, qb, jb), dur in zip(frames[:-1], frames[1:], durations, strict=True):
            n = max(1, int(round(dur * FPS)))
            for i in range(1, n + 1):
                s = minjerk(i / n)
                pos.append(pa + s * (pb - pa))
                quat.append(g1.quat_slerp(qa, qb, s))
                q.append(ja + s * (jb - ja))
        return PlannedMotion.from_mujoco(np.array(pos), np.array(quat), np.array(q)), len(q) - 1

    def _posture_goal(self, target_z, torso_pitch):
        solver = self._solver(pelvis_height_target=target_z)
        palms = self._ref_palms(solver)
        dz = 0.0 if target_z is None else float(target_z) - float(self.pelvis()[0][2])
        targets = np.array([palms[s][0] + [0.0, 0.0, dz] for s in SIDES])
        rots = np.array([palms[s][1] for s in SIDES])
        torso = rot_z(self.yaw()) @ rot_y(0.0 if torso_pitch is None else float(torso_pitch))
        solver.hand_weights = np.array([0.05, 0.05])
        pose = solver.solve(targets, rots, torso_rotation=torso, hand_rotation_weight=self.mc.rotation_weight)
        return (np.asarray(pose.position, float), quat_of(pose.rotation), pose.joints.copy()), pose

    def torso_pitch(self) -> float:
        """Forward lean of the torso (rad) in the pelvis heading frame."""
        r = self.d.xmat[int(self.m.body("torso_link").id)].reshape(3, 3)
        yaw = self.yaw()
        return float(np.arctan2(r[0, 2] * np.cos(yaw) + r[1, 2] * np.sin(yaw), r[2, 2]))

    def posture(self, pelvis_z: float | None = None, torso_pitch: float | None = None, *, seconds: float | None = None):
        """Lower the pelvis to `pelvis_z` (m) and/or lean the torso by `torso_pitch` (rad, forward positive), feet
        planted, hands riding along at low IK weight. Neither: stand back up (the height the motor started at).
        SONIC delivers about 60 % of a commanded height change (stub: reference 0.643 m, pelvis 0.695 m), so the
        settle re-solves with the reference shifted by the measured miss (`reach_corrections` times)."""
        mc = self.mc
        seconds = float(seconds or mc.posture_seconds)
        stand = pelvis_z is None and torso_pitch is None
        target_z = self.stand_z if stand else pelvis_z
        if mc.squat == "planner" and torso_pitch is None:
            return self._posture_planner(target_z, seconds, stand)
        goal, pose = self._posture_goal(target_z, torso_pitch)
        plan, ticks = self._blend_plan([self.ref_frame(), goal], [seconds])
        self._set_plan(plan)
        settle = int(FPS * 0.5)
        st = {"end": ticks, "corr": 0, "goal": goal, "pose": pose, "cmd": target_z}

        def update(t):
            if t < st["end"] + 15:
                return None
            z = float(self.pelvis()[0][2])
            miss = None if target_z is None else float(target_z) - z
            if miss is not None and abs(miss) > 0.02 and st["corr"] < mc.reach_corrections:
                st["corr"] += 1
                st["cmd"] = float(np.clip(st["cmd"] + miss, mc.pelvis_height_min + 0.02, 0.80))
                st["goal"], st["pose"] = self._posture_goal(st["cmd"], torso_pitch)
                p2, n2 = self._blend_plan([self.ref_frame(), st["goal"]], [0.6])
                self._set_plan(p2)
                st["end"] = t + n2
                return None
            if t < st["end"] + settle:
                return None
            return Outcome(
                True,
                info=dict(
                    pelvis_z=round(z, 3),
                    pelvis_z_cmd=None if target_z is None else round(float(target_z), 3),
                    pelvis_z_ref=round(float(st["goal"][0][2]), 3),
                    torso_pitch_deg=round(float(np.degrees(self.torso_pitch())), 1),
                    torso_pitch_cmd_deg=None if torso_pitch is None else round(float(np.degrees(torso_pitch)), 1),
                    ik_hand_err_cm=[round(100 * float(e), 2) for e in st["pose"].hand_errors],
                    corrections=st["corr"],
                    mode="ik",
                ),
            )

        out = self._run("posture", dict(pelvis_z=pelvis_z, torso_pitch=torso_pitch, seconds=seconds), update,
                        ticks + settle + mc.reach_corrections * 50 + 40)  # fmt: skip
        self.squat_z = None if stand or target_z is None else float(self.pelvis()[0][2])
        return out

    def _posture_planner(self, target_z, seconds: float, stand: bool) -> Outcome:
        """Pelvis height by planner IDLE_SQUAT (mode 4; heights 0.52-0.79) or IDLE (standing back up)."""
        cfg = self.cfg
        self.squat_z = None if stand else float(np.clip(target_z, 0.52, 0.79))
        cy = self.yaw()
        st = {"last": None}
        ticks = int(FPS * (seconds + 0.5))

        def update(t):
            if t >= ticks:
                z = float(self.pelvis()[0][2])
                return Outcome(
                    True,
                    info=dict(pelvis_z=round(z, 3), pelvis_z_cmd=round(float(target_z), 3), mode="planner"),
                )
            if st["last"] is None or t - st["last"] >= cfg.replan_every:
                st["last"] = t
                mode = MODE_IDLE if stand else MODE_SQUAT
                self._replan(mode, 0.0, None, cy, self.k + cfg.replan_every)
            return None

        return self._run("posture", dict(pelvis_z=target_z, seconds=seconds, squat="planner"), update, ticks + 10)

    def arms_home(self, *, seconds: float | None = None) -> Outcome:
        """Waist and both arms back to the planner's standing upper body (hanging arms, upright waist) and the hands
        open, as one min-jerk joint trajectory: no IK, the legs and the pelvis reference stay as they are. Ends a
        squeeze, so not with something in the hands. `seconds` defaults to the largest joint swing at
        `arms_home_speed`, at least `arms_home_min_s`. ok: every arm joint within `arms_home_tol` of standing.

        The hanging palm points are 0.19 m ahead of the pelvis and 0.10 m below it: hands that start above a
        table whose edge is nearer than about 0.4 m come down onto its top and stay there (ok False, `arm_err_joint`
        names the joint that is farthest off).

        Measured on BC1 (2026-12-21, the 11 strict roots where the student left its arms raised over the table; the
        hug reach with a wrist rotation, after the walk to the stance): after `arms_home` the trunk bows 10 deg and
        the palms end 3.0 cm off (medians, 8 of 10 within 5 cm), against 25 deg and 6.6 cm (3 of 7) after a free reach
        that pulls the palms back to the chest; the IK keeps the joints near where they start. Over two runs the
        hands ended on the table top 11 times of 22 (pelvis 0.27-0.38 m from its edge, a wrist 16-41 deg off); the
        reach after those ended within 5 cm 8 times of 11, after the others 8 of 9."""
        mc = self.mc
        pos, quat, q = self.ref_frame()
        goal = q.copy()
        goal[12:] = self.pe.default_angles[12:]
        swing = float(np.max(np.abs(goal - q)))
        seconds = float(seconds or max(mc.arms_home_min_s, swing / mc.arms_home_speed))
        plan, ticks = self._blend_plan([(pos, quat, q), (pos, quat, goal)], [seconds])
        self._set_plan(plan)
        self.squeeze_off.clear()
        self._ramp(SIDES, 0.0, min(seconds, 0.5))
        settle = int(FPS * mc.reach_settle_s)

        def update(t):
            if t < ticks + 10:
                return None
            err = np.abs(self.joints()[12:] - goal[12:])
            arms = float(np.max(err[3:]))
            if arms > mc.arms_home_tol and t < ticks + settle:
                return None
            ok = arms <= mc.arms_home_tol
            worst = g1.BODY_JOINTS[15 + int(np.argmax(err[3:]))]
            return Outcome(
                ok,
                "" if ok else f"{worst} {np.degrees(arms):.0f} deg off (an arm against something?)",
                info=dict(
                    arm_err_deg=round(float(np.degrees(arms)), 1),
                    arm_err_joint=worst,
                    waist_err_deg=round(float(np.degrees(np.max(err[:3]))), 1),
                    swing_deg=round(float(np.degrees(swing)), 1),
                ),
            )

        return self._run("arms_home", dict(seconds=seconds), update, ticks + settle + 5)

    def reach(
        self,
        side: str,
        pos,
        rot=None,
        *,
        via=(),
        speed: float | None = None,
        keep_squeeze: bool = False,
        settle: float | None = None,
    ) -> Outcome:
        """Move `side`'s palm point to `pos` (world) with wrist rotation `rot` (3x3 world) through the points `via`,
        straight legs at `speed`, whole-body IK at waypoints reach_step_m apart, feet planted. `rot` None leaves the
        palm's orientation to the arm (with `keep_squeeze` it keeps the reference's: the hands hold something).
        side "both": `pos`, `rot` and each via point are (left, right) pairs. The other hand keeps its place (IK
        weight 0.3). A reach ends the moved hands' squeeze unless `keep_squeeze`. info `folded_start`: a reach with
        `rot` that began with an elbow folded past its own limit and was solved as from standing arms.
        `settle`: seconds after the last leg in which the reach waits for the palms and re-solves for their miss
        (None: `reach_settle_s`); 0 ends it with its last leg. BC1, 2026-12-21, box in the hands: at the lowering 0
        saved 35 ticks and all 9 roots were still placed; at the lift it left the box low and the carry walk after it
        stuck at 2 of 9 roots, while 1.2 s there (two corrections) made that walk shorter at 3 of 3."""
        mc = self.mc
        sides = sides_of(side)
        # a palm told only where to go is not held to the rotation it starts with: from hanging arms to chest height
        # that rotation costs a 27 deg bow and a palm 13 cm off (stub, 2026-12-20)
        free = rot is None and not keep_squeeze
        solver = self._solver(free=free)
        # elbows folded past what this solver allows (after a free reach pulled the palms to the chest): the IK stays
        # near the posture it is anchored at and balances around that posture's centre of mass, so from there it
        # bows the trunk where from hanging arms it unfolds the arms. The start is not a posture this reach can hold
        # anyway: anchor at standing arms. Seeding the solver with them instead changes nothing. BC1 hug reach after
        # a tuck (2026-12-21, 7 reaches each, medians): tilt 25 -> 14 deg, more than 20 deg 5 -> 2 times, palms
        # 6.6 -> 5.2 cm off, within 5 cm 3 times both (after `arms_home`: 10.5 deg, never, 3.0 cm, 8 of 10)
        folded = (
            not free and not keep_squeeze and bool(np.any(self.ref_frame()[2][ELBOWS] < solver.lo[4 + ELBOWS] - 1e-3))
        )
        if folded:
            solver = self._solver(stand_arms=True)
        cur = self._ref_palms(solver)
        if side == "both":
            goal_p = {s: np.asarray(pos[i], float) for i, s in enumerate(SIDES)}
            goal_r = {s: cur[s][1] if rot is None else np.asarray(rot[i], float) for i, s in enumerate(SIDES)}
            legs = [{s: np.asarray(v[i], float) for i, s in enumerate(SIDES)} for v in via]
        else:
            goal_p = {side: np.asarray(pos, float)}
            goal_r = {side: cur[side][1] if rot is None else np.asarray(rot, float)}
            legs = [{side: np.asarray(v, float)} for v in via]
        points = [{s: cur[s][0] for s in sides}, *legs, goal_p]
        weights = np.array([1.0 if s in sides else 0.3 for s in SIDES])
        solver.hand_weights = weights
        turn = [0.0 if free and s in sides else mc.rotation_weight for s in SIDES]
        prior = dict(self._free_prior() if free else {}, hand_rotation_weight=turn)
        frames, durations, errs = [self.ref_frame()], [], []
        for leg, (a, b) in enumerate(zip(points[:-1], points[1:], strict=True)):
            length = max(float(np.linalg.norm(b[s] - a[s])) for s in sides)
            n = max(1, int(np.ceil(length / mc.reach_step_m)))
            dur = max(mc.reach_min_s, length / float(speed or mc.reach_speed))
            for k in range(1, n + 1):
                u = k / n
                tp, tr = [], []
                for s in SIDES:
                    if s in sides:
                        tp.append(a[s] + u * (b[s] - a[s]))
                        frac = u if leg == 0 else 1.0
                        tr.append(cur[s][1] @ expmap(frac * rotvec(cur[s][1].T @ goal_r[s])))
                    else:
                        tp.append(cur[s][0])
                        tr.append(cur[s][1])
                pose = solver.solve(np.array(tp), np.array(tr), **prior)
                frames.append((np.asarray(pose.position, float), quat_of(pose.rotation), pose.joints.copy()))
                durations.append(dur / n)
                errs.append(float(max(pose.hand_errors[SIDES.index(s)] for s in sides)))
        plan, ticks = self._blend_plan(frames, durations)
        self._set_plan(plan)
        for s in sides:
            if not keep_squeeze:
                self.squeeze_off.pop(s, None)
        settle = int(FPS * (mc.reach_settle_s if settle is None else max(0.0, float(settle))))
        st = {"corr": 0, "shift": {s: np.zeros(3) for s in sides}, "end": ticks, "solver": solver}

        def miss():
            return {s: goal_p[s] - self.palm(s)[0] for s in sides}

        def update(t):
            if t < st["end"]:
                return None
            m = miss()
            err = max(float(np.linalg.norm(v)) for v in m.values())
            done_early = t >= st["end"] + 15 and err <= mc.reach_tolerance
            if done_early or t >= ticks + settle:
                att = max(float(np.degrees(np.linalg.norm(rotvec(goal_r[s] @ self.palm(s)[1].T)))) for s in sides)
                ok = err <= 2 * mc.reach_tolerance
                return Outcome(
                    ok,
                    "" if ok else f"palm {100 * err:.1f} cm off",
                    info=dict(
                        palm_err_cm=round(100 * err, 2),
                        attitude_err_deg=None if free else round(att, 1),
                        ik_err_cm=round(100 * max(errs), 2),
                        corrections=st["corr"],
                        legs=len(points) - 1,
                        folded_start=folded,
                    ),
                )
            if st["corr"] < mc.reach_corrections and t >= st["end"] + 15 and err > mc.reach_tolerance:
                st["corr"] += 1
                sv = self._solver(free=free)
                sv.hand_weights = weights
                now = self._ref_palms(sv)
                tp, tr = [], []
                for s in SIDES:
                    if s in sides:
                        st["shift"][s] = np.clip(st["shift"][s] + m[s], -0.06, 0.06)
                        tp.append(goal_p[s] + st["shift"][s])
                        tr.append(goal_r[s])
                    else:
                        tp.append(now[s][0])
                        tr.append(now[s][1])
                pose = sv.solve(np.array(tp), np.array(tr), **prior)
                goal = (np.asarray(pose.position, float), quat_of(pose.rotation), pose.joints.copy())
                p2, n2 = self._blend_plan([self.ref_frame(), goal], [0.4])
                self._set_plan(p2)
                st["end"] = t + n2
            return None

        args = dict(side=side, pos=pos, rot=None if rot is None else "R", via=len(via), speed=speed)
        return self._run("reach", args, update, ticks + settle + 10)

    # -- hands -------------------------------------------------------------------------------------------------------
    def _ramp(self, sides, target: float, seconds: float) -> int:
        n = max(1, int(round(seconds * FPS)))
        for s in sides:
            self.hand[s] = Ramp(self.hand[s](self.k), float(target), self.k, self.k + n)
        self.window.clear()
        return n

    def grip(self, side: str, *, seconds: float | None = None, target: float | None = None) -> Outcome:
        """Close `side`'s hand (or both) to `target` closure (default 1.0) over `seconds`."""
        mc = self.mc
        sides = sides_of(side)
        n = self._ramp(sides, 1.0 if target is None else float(np.clip(target, 0.0, 1.0)), seconds or mc.grip_seconds)
        hold = int(FPS * mc.grip_hold_s)

        def update(t):
            if t < n + hold:
                return None
            lc, rc = self.env.hand_closure()
            got = {"left": lc, "right": rc}
            return Outcome(
                True, info=dict(closure={s: round(got[s], 3) for s in sides}, cmd=round(self.hand[sides[0]](self.k), 3))
            )

        return self._run("grip", dict(side=side, seconds=seconds, target=target), update, n + hold + 5)

    def release(self, side: str, *, seconds: float = 0.5) -> Outcome:
        """Open `side`'s hand (or both) over `seconds`; ends that hand's squeeze (its palm moves back out)."""
        sides = sides_of(side)
        n = self._ramp(sides, 0.0, seconds)
        squeezed = [s for s in sides if s in self.squeeze_off]
        if squeezed:
            solver = self._solver()
            cur = self._ref_palms(solver)
            ry = rot_z(self.yaw())
            tp = np.array([cur[s][0] - (ry @ self.squeeze_off[s] if s in squeezed else 0.0) for s in SIDES])
            tr = np.array([cur[s][1] for s in SIDES])
            pose = solver.solve(tp, tr, hand_rotation_weight=self.mc.rotation_weight)
            goal = (np.asarray(pose.position, float), quat_of(pose.rotation), pose.joints.copy())
            plan, _ = self._blend_plan([self.ref_frame(), goal], [max(seconds, 0.4)])
            self._set_plan(plan)
            for s in squeezed:
                self.squeeze_off.pop(s)
        wait = max(n, int(FPS * max(seconds, 0.4))) + 10

        def update(t):
            if t < wait:
                return None
            lc, rc = self.env.hand_closure()
            got = {"left": lc, "right": rc}
            return Outcome(True, info=dict(closure={s: round(got[s], 3) for s in sides}, unsqueezed=squeezed))

        return self._run("release", dict(side=side, seconds=seconds), update, wait + 5)

    def squeeze(self, inward_m: float = 0.03, seconds: float = 1.0) -> Outcome:
        """Push both palm points `inward_m` towards each other (horizontal, pelvis yaw frame) and keep the offset."""
        solver = self._solver()
        cur = self._ref_palms(solver)
        u = cur["right"][0] - cur["left"][0]
        u[2] = 0.0
        u /= max(float(np.linalg.norm(u)), 1e-6)
        off = {"left": float(inward_m) * u, "right": -float(inward_m) * u}
        ry = rot_z(self.yaw())
        for s in SIDES:
            self.squeeze_off[s] = self.squeeze_off.get(s, np.zeros(3)) + ry.T @ off[s]
        tp = np.array([cur[s][0] + off[s] for s in SIDES])
        tr = np.array([cur[s][1] for s in SIDES])
        pose = solver.solve(tp, tr, hand_rotation_weight=self.mc.rotation_weight)
        goal = (np.asarray(pose.position, float), quat_of(pose.rotation), pose.joints.copy())
        plan, ticks = self._blend_plan([self.ref_frame(), goal], [float(seconds)])
        self._set_plan(plan)
        gap0 = float(np.linalg.norm(self.palm("left")[0] - self.palm("right")[0]))
        wait = ticks + 10

        def update(t):
            if t < wait:
                return None
            gap = float(np.linalg.norm(self.palm("left")[0] - self.palm("right")[0]))
            return Outcome(
                True,
                info=dict(
                    palm_gap_before_m=round(gap0, 3),
                    palm_gap_after_m=round(gap, 3),
                    palm_gap_cmd_m=round(gap0 - 2 * float(inward_m), 3),
                    ik_hand_err_cm=[round(100 * float(e), 2) for e in pose.hand_errors],
                ),
            )

        return self._run("squeeze", dict(inward_m=inward_m, seconds=seconds), update, wait + 5)

    def hold(self, seconds: float) -> Outcome:
        n = max(0, int(round(float(seconds) * FPS)))
        p0 = self.pelvis()[0]

        def update(t):
            if t < n:
                return None
            return Outcome(True, info=dict(drift_m=round(float(np.linalg.norm(self.pelvis()[0][:2] - p0[:2])), 3)))

        return self._run("hold", dict(seconds=seconds), update, n + 1)


def _plain(x):
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return np.round(x.astype(float), 4).tolist()
    if isinstance(x, np.floating | np.integer):
        return x.item()
    return x
