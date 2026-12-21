"""Low reach geometry with planted feet, COM support and a shallow pelvis posture.

The result is a geometric reference, not a guarantee that SONIC will track it.
All robot joint limits come from the loaded model; no object pose is altered.

`jacobian="numeric"` (the default) lets scipy difference the residual: about 34 residual calls per solver iteration,
~70% of a ScaleBFM warehouse round (profile, 2026-10-15). `jacobian="analytic"` builds the same residual's Jacobian
from MuJoCo's body Jacobians and computes rotation vectors without scipy's validity checks; it converges to the
same solutions up to solver tolerance, so rounds are not bit-identical to numeric ones.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from locomani.primitives.arm_ik import ArmIK

JACOBIANS = ("numeric", "analytic")


def rotvec(m) -> np.ndarray:
    """Rotation vector of a rotation matrix, as scipy's `as_rotvec`, without its checks (near pi it falls back)."""
    v = np.array([m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1]])
    c = 0.5 * (m[0, 0] + m[1, 1] + m[2, 2] - 1.0)
    if c < -0.99:  # the antisymmetric part loses the axis near pi
        return Rotation.from_matrix(m).as_rotvec()
    s = 0.5 * np.sqrt(v @ v)
    return 0.5 * v * (np.arctan2(s, c) / s if s > 1e-12 else 1.0)


def log_jacobian(phi) -> np.ndarray:
    """d rotvec(R) / d(world-frame rotation of R) at rotvec phi: the inverse left Jacobian of SO(3)."""
    theta = np.sqrt(phi @ phi)
    k = np.array([[0.0, -phi[2], phi[1]], [phi[2], 0.0, -phi[0]], [-phi[1], phi[0], 0.0]])
    coef = 1.0 / 12.0 if theta < 1e-6 else 1.0 / theta**2 - (1.0 + np.cos(theta)) / (2.0 * theta * np.sin(theta))
    return np.eye(3) - 0.5 * k + coef * (k @ k)


@dataclass(frozen=True)
class WholeBodyPose:
    joints: np.ndarray
    position: np.ndarray
    rotation: np.ndarray
    hand_errors: np.ndarray
    foot_errors: np.ndarray
    com_shift: np.ndarray
    com_shift_max: float = 0.015

    @property
    def reachable(self):
        return (
            max(self.hand_errors) < 0.02
            and max(self.foot_errors) < 0.005
            and np.linalg.norm(self.com_shift) < self.com_shift_max
        )


class WholeBodyIK:
    """A fixed support problem, reusable for admission and continuous paired motion."""

    def __init__(
        self,
        ik: ArmIK,
        state,
        config,
        *,
        tool_offset,
        joint_limits=None,
        hand_weights=(1.0, 1.0),
        com_weight=5.0,
        com_shift_max=0.015,
        com_free_radius=0.0,
        knee_max=0.85,
        pelvis_forward_max=0.20,
        pelvis_height_target=None,
        elbow_min_deg=5.0,
        base_range=None,  # (dxy, dz, dpitch): keep the virtual base within this of the measured pelvis pose
        jacobian="numeric",  # numeric | analytic (module doc)
    ):
        if jacobian not in JACOBIANS:
            raise ValueError(f"jacobian must be one of {JACOBIANS}, not {jacobian!r}")
        self.jacobian = jacobian
        self.ik = ik
        self.hand_weights = np.asarray(hand_weights, dtype=float)
        if not np.isfinite(com_weight) or com_weight <= 0:
            raise ValueError("COM weight must be positive and finite")
        self.com_weight = float(com_weight)
        # Support envelope. com_shift_max is the admission threshold; com_free_radius
        # is a dead band in the residual inside which the horizontal COM is not pulled
        # back to its initial position at all (0 keeps the historical linear pull).
        # Knee flexion and forward pelvis travel are capped explicitly.
        for name, value in (
            ("com_shift_max", com_shift_max),
            ("knee_max", knee_max),
            ("pelvis_forward_max", pelvis_forward_max),
        ):
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if not np.isfinite(com_free_radius) or com_free_radius < 0:
            raise ValueError("com_free_radius must be finite and nonnegative")
        self.com_shift_max, self.com_free_radius = float(com_shift_max), float(com_free_radius)
        self.knee_max, self.pelvis_forward_max = float(knee_max), float(pelvis_forward_max)
        # The height residual pulls the pelvis toward this value; None keeps the initial height,
        # a lower value asks the solver to crouch (the streamed leg reference is what delivers it).
        if pelvis_height_target is not None and (not np.isfinite(pelvis_height_target) or pelvis_height_target <= 0):
            raise ValueError("pelvis_height_target must be positive and finite")
        self.pelvis_height_target = pelvis_height_target
        if (
            self.hand_weights.shape != (2,)
            or not np.isfinite(self.hand_weights).all()
            or np.any(self.hand_weights <= 0)
        ):
            raise ValueError("hand weights must be two positive finite values")
        self.q0 = np.asarray(state["joints"], dtype=float)
        self.base0 = np.asarray(state["pelvis"]["pos"], dtype=float)
        rot0 = Rotation.from_quat(np.asarray(state["pelvis"]["quat"])[[1, 2, 3, 0]]).as_matrix()
        pitch0 = Rotation.from_matrix(rot0).as_euler("xyz")[1]
        self.heading = rot0 @ Rotation.from_euler("y", -pitch0).as_matrix()
        m, d, mj = ik.model, ik.data, ik._mj
        self.feet = [m.body(f"{side}_ankle_roll_link").id for side in ("left", "right")]
        self.hands = [ik.palm_bid[side] for side in ("left", "right")]
        self.pelvis = m.body("pelvis").id
        self.torso = m.body("torso_link").id
        base_dof = int(m.jnt_dofadr[int(np.flatnonzero(m.jnt_qposadr == ik.base_qadr)[0])])
        # x = (base xyz, base pitch, 29 joints) as MuJoCo dofs: the free joint's world-frame translation, its rotation
        # about the base's own y axis (`put` applies the pitch in the base frame) and the joints' dofs
        self.columns = np.r_[base_dof + np.arange(3), base_dof + 4, ik.dadr]
        self.offset = np.asarray(tool_offset)
        d.qpos[:] = m.qpos0
        self.initial = np.r_[self.base0, pitch0, self.q0]
        self.put(self.initial)
        self.feet_pos = d.xpos[self.feet].copy()
        self.feet_rot = d.xmat[self.feet].reshape(2, 3, 3).copy()
        self.com0 = d.subtree_com[self.pelvis, :2].copy()
        ranges = m.jnt_range[ik.jids].copy()
        ranges[14, 1] = min(ranges[14, 1], config.waist_pitch_max)
        ranges[[3, 9], 0] = 0.05
        ranges[[3, 9], 1] = np.minimum(ranges[[3, 9], 1], self.knee_max)
        ranges[[18, 25], 0] = np.maximum(ranges[[18, 25], 0], np.radians(elbow_min_deg))
        if joint_limits is not None:
            ranges[:, 0] = np.maximum(ranges[:, 0], joint_limits[0])
            ranges[:, 1] = np.minimum(ranges[:, 1], joint_limits[1])
        if config.waist_dofs == "pitch":
            ranges[12:14] = [-1e-9, 1e-9]
        self.lo = np.r_[self.base0[:2] - [0.3, 0.15], config.pelvis_height_min, min(0, pitch0), ranges[:, 0]]
        self.hi = np.r_[
            self.base0[:2] + [self.pelvis_forward_max, 0.15],
            max(self.base0[2] + 0.02, config.pelvis_height_min + 0.01),
            config.pelvis_pitch_max,
            ranges[:, 1],
        ]
        self.base_range = None if base_range is None else tuple(float(v) for v in base_range)
        if self.base_range is not None:
            # The closed loop's solutions counted on base motion (forward 20 cm, lateral 15 cm, pitch 0.7 rad) that
            # the tracking controller delivers only in part: FK of the commanded joints at the measured pelvis
            # missed the target by 4 cm while the solver's own residual was 0.9 cm (2026-10-10). Freeze the base so
            # the commanded joints alone place the hand; `anchor` re-centres it on the measured pelvis each tick.
            self._freeze_base(self.base0, pitch0)
        self.seed = self.initial.copy()
        self.seed[3] = 0.3
        self.seed[4 + np.array([0, 6])] -= 0.3
        self.seed[18] = min(0.45, config.waist_pitch_max)
        self.seed = np.clip(self.seed, self.lo, self.hi)
        self.last_diagnostics = {}

    def _freeze_base(self, pos, pitch):
        dxy, dz, dpitch = self.base_range
        self.lo[:4] = [pos[0] - dxy, pos[1] - dxy, pos[2] - dz, pitch - dpitch]
        self.hi[:4] = [pos[0] + dxy, pos[1] + dxy, pos[2] + dz, pitch + dpitch]

    def anchor(self, pos, quat_wxyz, joints):
        """Re-centre the virtual base on the measured pelvis pose and the legs on the measured leg joints, and take
        the feet and the COM reference from there (the support gates then measure only what the solver itself
        moves, not the controller's drift since construction). Returns the state x to continue from."""
        rot = Rotation.from_quat(np.asarray(quat_wxyz)[[1, 2, 3, 0]]).as_matrix()
        pitch = Rotation.from_matrix(rot).as_euler("xyz")[1]
        self.heading = rot @ Rotation.from_euler("y", -pitch).as_matrix()
        self.base0 = np.asarray(pos, dtype=float).copy()
        if self.base_range is not None:
            self._freeze_base(self.base0, pitch)
        x = np.r_[self.base0, pitch, np.asarray(joints, dtype=float)]
        self.put(x)
        d = self.ik.data
        self.feet_pos = d.xpos[self.feet].copy()
        self.feet_rot = d.xmat[self.feet].reshape(2, 3, 3).copy()
        self.com0 = d.subtree_com[self.pelvis, :2].copy()
        return x

    def put(self, x):
        ik = self.ik
        base = self.heading @ Rotation.from_euler("y", x[3]).as_matrix()
        ik.data.qpos[ik.base_qadr : ik.base_qadr + 3] = x[:3]
        ik.data.qpos[ik.base_qadr + 3 : ik.base_qadr + 7] = Rotation.from_matrix(base).as_quat()[[3, 0, 1, 2]]
        ik.data.qpos[ik.qadr] = x[4:]
        ik._mj.mj_kinematics(ik.model, ik.data)
        ik._mj.mj_comPos(ik.model, ik.data)
        return base

    def tools(self, x):
        self.put(x)
        d = self.ik.data
        return np.array([d.xpos[b] + d.xmat[b].reshape(3, 3) @ self.offset for b in self.hands])

    def _com_pull(self, com_shift):
        """The horizontal COM residual before its weight. Inside the free disc only a tenth of the pull remains, so
        the solver spends COM margin when the hands need it and otherwise stays central."""
        if self.com_free_radius > 0:
            com_norm = np.linalg.norm(com_shift)
            com_shift = com_shift * (
                (0.1 * min(com_norm, self.com_free_radius) + max(0.0, com_norm - self.com_free_radius))
                / max(com_norm, 1e-9)
            )
        return com_shift

    def _com_pull_jacobian(self, com_shift) -> np.ndarray:
        """d `_com_pull` / d com_shift (2 x 2)."""
        if self.com_free_radius <= 0:
            return np.eye(2)
        n, r = max(float(np.linalg.norm(com_shift)), 1e-9), self.com_free_radius
        h, dh = 0.1 * min(n, r) + max(0.0, n - r), (0.1 if n < r else 1.0)
        return h / n * np.eye(2) + np.outer(com_shift, com_shift) * (dh / n - h / n**2) / n

    def solve(
        self,
        positions,
        rotations,
        *,
        seed=None,
        bounds=None,
        posture=None,
        posture_weights=None,
        continuity_reference=None,
        continuity_dt=None,
        continuity_weight=0.0,
        torso_rotation=None,
        iterations=120,
        hand_rotation_weight=0.6,
    ):
        """`hand_rotation_weight` scales the hand orientation residual (rad) against position (10 per metre):
        at 0.6, 1 cm of hand position costs about as much as 10 degrees of hand orientation. A pair gives one
        weight per hand (left, right); 0 leaves that hand's orientation to the posture prior."""
        d = self.ik.data
        positions, rotations = np.asarray(positions), np.asarray(rotations)
        rotation_weights = np.broadcast_to(np.asarray(hand_rotation_weight, dtype=float), (2,))
        if not np.isfinite(rotation_weights).all() or np.any(rotation_weights < 0):
            raise ValueError("hand_rotation_weight must be finite and nonnegative")
        prior = self.q0 if posture is None else posture
        if posture_weights is None:
            posture_scale = 0.008 if posture is None else 0.04
        else:
            posture_scale = np.asarray(posture_weights, dtype=float)
            if posture_scale.shape != (29,) or not np.isfinite(posture_scale).all() or np.any(posture_scale < 0):
                raise ValueError("posture_weights must contain 29 finite nonnegative values")
        if not np.isfinite(continuity_weight) or continuity_weight < 0:
            raise ValueError("continuity_weight must be finite and nonnegative")
        if continuity_weight > 0:
            continuity_reference = np.asarray(continuity_reference, dtype=float)
            if continuity_reference.shape != (33,) or not np.isfinite(continuity_reference).all():
                raise ValueError("continuity_reference must contain 33 finite values")
            if continuity_dt is None or not np.isfinite(continuity_dt) or continuity_dt <= 0:
                raise ValueError("continuity_dt must be positive and finite")

        analytic = self.jacobian == "analytic"
        rv = rotvec if analytic else (lambda m: Rotation.from_matrix(m).as_rotvec())

        def residual(x):
            points = self.tools(x)
            foot_rot = np.concatenate([rv(d.xmat[b].reshape(3, 3) @ r.T) for b, r in zip(self.feet, self.feet_rot)])
            hand_rot = np.concatenate([rv(d.xmat[b].reshape(3, 3) @ r.T) for b, r in zip(self.hands, rotations)])
            continuity = (
                np.empty(0)
                if continuity_weight == 0
                else continuity_weight * (x - continuity_reference) / continuity_dt
            )
            com_shift = self._com_pull(d.subtree_com[self.pelvis, :2] - self.com0)
            return np.r_[
                20 * (d.xpos[self.feet] - self.feet_pos).ravel(),
                3 * foot_rot,
                10 * ((points - positions) * self.hand_weights[:, None]).ravel(),
                np.repeat(rotation_weights, 3) * hand_rot * np.repeat(self.hand_weights, 3),
                self.com_weight * com_shift,
                posture_scale * (x[4:] - prior),
                0.3 * (x[2] - (self.base0[2] if self.pelvis_height_target is None else self.pelvis_height_target)),
                np.zeros(3)
                if torso_rotation is None
                else 1.5 * rv(d.xmat[self.torso].reshape(3, 3) @ torso_rotation.T),
                continuity,
            ]

        def jacobian(x):
            """The residual's rows above, d/dx, from MuJoCo's Jacobians at x (analytic mode)."""
            m, mj, cols = self.ik.model, self.ik._mj, self.columns
            self.put(x)
            jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))

            def rot_rows(body, reference, weight):
                mj.mj_jacBody(m, d, jp, jr, body)
                return weight * log_jacobian(rotvec(d.xmat[body].reshape(3, 3) @ reference.T)) @ jr[:, cols]

            foot_p = []
            for b in self.feet:
                mj.mj_jacBody(m, d, jp, jr, b)
                foot_p.append(20 * jp[:, cols])
            foot_r = [rot_rows(b, r, 3.0) for b, r in zip(self.feet, self.feet_rot)]
            hand_p = []
            for b, w in zip(self.hands, self.hand_weights):
                mj.mj_jac(m, d, jp, jr, d.xpos[b] + d.xmat[b].reshape(3, 3) @ self.offset, b)
                hand_p.append(10 * w * jp[:, cols])
            hand_r = [
                rot_rows(b, r, rw * w)
                for b, r, rw, w in zip(self.hands, rotations, rotation_weights, self.hand_weights)
            ]
            jc = np.zeros((3, m.nv))
            mj.mj_jacSubtreeCom(m, d, jc, self.pelvis)
            com = self.com_weight * self._com_pull_jacobian(d.subtree_com[self.pelvis, :2] - self.com0) @ jc[:2, cols]
            posture = np.zeros((29, 33))
            posture[:, 4:] = np.diag(np.broadcast_to(posture_scale, (29,)))
            height = np.zeros((1, 33))
            height[0, 2] = 0.3
            torso = np.zeros((3, 33)) if torso_rotation is None else rot_rows(self.torso, torso_rotation, 1.5)
            continuity = np.zeros((0, 33)) if continuity_weight == 0 else continuity_weight / continuity_dt * np.eye(33)
            return np.vstack([*foot_p, *foot_r, *hand_p, *hand_r, com, posture, height, torso, continuity])

        lo, hi = (self.lo, self.hi) if bounds is None else bounds
        x0 = np.clip(self.seed if seed is None else seed, lo, hi)
        result = least_squares(
            residual,
            x0,
            jac=jacobian if analytic else "2-point",
            bounds=(lo, hi),
            max_nfev=iterations,
            ftol=1e-6,
            xtol=1e-6,
            gtol=1e-6,
        )
        self.seed = result.x.copy()
        continuity_velocity_error = (
            0.0 if continuity_weight == 0 else float(np.max(np.abs((result.x - continuity_reference) / continuity_dt)))
        )
        self.last_diagnostics = dict(
            continuity_weight=float(continuity_weight),
            continuity_velocity_error=continuity_velocity_error,
            posture_residual_norm=float(np.linalg.norm(np.asarray(posture_scale) * (result.x[4:] - prior))),
        )
        rotation = self.put(result.x)
        return WholeBodyPose(
            result.x[4:].copy(),
            result.x[:3].copy(),
            rotation,
            np.linalg.norm(self.tools(result.x) - positions, axis=1),
            np.linalg.norm(d.xpos[self.feet] - self.feet_pos, axis=1),
            d.subtree_com[self.pelvis, :2].copy() - self.com0,
            self.com_shift_max,
        )


def plan_low_reach(
    ik: ArmIK,
    state,
    positions,
    rotations,
    config,
    *,
    tool_offset,
    joint_limits=None,
):
    """Solve from observed feet, hands and pelvis; minimize lowering and posture change."""
    return WholeBodyIK(
        ik,
        state,
        config,
        tool_offset=tool_offset,
        joint_limits=joint_limits,
    ).solve(positions, rotations)
