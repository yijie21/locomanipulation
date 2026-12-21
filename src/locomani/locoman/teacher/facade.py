"""What a teacher skill package sees: the `Facade` (`env` in the package) and its privileged `TruthView`.

    env.K, env.task, env.instruction       the package's parameters (the bed sets K), the task id and its prompt
    env.t, env.tick                        ticks since takeover, the episode's 50 Hz tick
    env.me                                 the ten primitives (`motor.LocomanMotor`): walk_to, turn, sidestep, posture,
                                           reach, arms_home, grip, release, squeeze, hold; each returns an Outcome
                                           (ok, info)
    env.view                               simulator truth (decision Q3 A): pelvis, wrist, hand, objects, target
                                           (origin, middle and half sizes of the object), progress, region (where the
                                           task wants the object: the surface's centre, normal, outline and the free
                                           height above it), goal (where the object's origin has to be to rest there),
                                           support (what the object stood on at the start)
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
from locomani.locoman.judge import region_surface, resting_shift
from locomani.locoman.teacher.motor import mat_of

MAX_NOTES = 50
MAX_NOTE_LEN = 500
SUPPORT_RAY_LIFT = 0.02  # m above the object's start position, where `support` starts to look down


def _yaw(q) -> float:
    w, x, y, z = (float(v) for v in q)
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def _hull(points) -> np.ndarray:
    """Convex hull of 2-D points, counter-clockwise (monotone chain)."""
    pts = sorted({(round(float(x), 9), round(float(y), 9)) for x, y in points})
    if len(pts) < 3:
        return np.array(pts, dtype=np.float64).reshape(-1, 2)

    def half(seq):
        out = []
        for p in seq:
            while (
                len(out) >= 2
                and (out[-1][0] - out[-2][0]) * (p[1] - out[-2][1]) - (out[-1][1] - out[-2][1]) * (p[0] - out[-2][0])
                <= 0
            ):
                out.pop()
            out.append(p)
        return out[:-1]

    return np.array(half(pts) + half(pts[::-1]), dtype=np.float64)


def _ray_geom(model, data, geom: int, point, direction) -> float:
    """Distance along a ray to one geom, whatever its colour (-1: missed, or a geom type without a ray test)."""
    import mujoco

    kind, T = int(model.geom_type[geom]), mujoco.mjtGeom
    if kind == int(T.mjGEOM_MESH):
        return float(mujoco.mj_rayMesh(model, data, geom, point, direction))
    if kind == int(T.mjGEOM_HFIELD):
        return float(mujoco.mj_rayHfield(model, data, geom, point, direction))
    simple = (T.mjGEOM_PLANE, T.mjGEOM_SPHERE, T.mjGEOM_CAPSULE, T.mjGEOM_ELLIPSOID, T.mjGEOM_CYLINDER, T.mjGEOM_BOX)
    if kind in {int(k) for k in simple}:
        pos, mat, size = data.geom_xpos[geom], data.geom_xmat[geom], model.geom_size[geom]
        return float(mujoco.mju_rayGeom(pos, mat, size, point, direction, kind))
    return -1.0


class TruthView:
    """Privileged ground truth of the env, read-only; every array is a copy."""

    def __init__(self, env, judge_ref, motor=None):
        self._env = env
        self._judge = judge_ref  # () -> the episode's current judge
        self._motor = motor
        self._box_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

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

    def _box(self, body: int) -> tuple[np.ndarray, np.ndarray]:
        """(middle, half extents) of a body's axis-aligned box in its own frame, over each geom's own bounding box
        (exact for a box, and for a mesh as tight as its box in the geom's frame)."""
        if body not in self._box_cache:
            m = self._env.mjModel
            lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
            signs = 2.0 * np.array(list(np.ndindex(2, 2, 2))) - 1.0
            for g in range(m.ngeom):
                if int(m.geom_bodyid[g]) != body:
                    continue
                c, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
                pts = m.geom_pos[g] + (c + h * signs) @ mat_of(m.geom_quat[g]).T
                lo, hi = np.minimum(lo, pts.min(0)), np.maximum(hi, pts.max(0))
            found = bool(np.isfinite(lo).all())
            self._box_cache[body] = ((lo + hi) / 2, (hi - lo) / 2) if found else (np.zeros(3), np.zeros(3))
        mid, half = self._box_cache[body]
        return mid.copy(), half.copy()

    def _shape(self, body: int) -> dict:
        """`half_extent` and `center` (the middle of the body's box, world, now) of a body."""
        d = self._env.mjData
        mid, half = self._box(body)
        return dict(half_extent=half, center=d.xpos[body] + d.xmat[body].reshape(3, 3) @ mid)

    def objects(self) -> dict:
        """Every free body but the robot: {name: {pos, quat, half_extent, center}}. `pos` is the body's origin, which
        need not be its middle; `center` is the middle of its box."""
        env = self._env
        out = {}
        for name, a in env._free_bodies.items():
            body = env._bid(name)
            if body == env._pelvis_id:
                continue
            out[name] = dict(
                pos=env.mjData.qpos[a : a + 3].copy(), quat=env.mjData.qpos[a + 3 : a + 7].copy(), **self._shape(body)
            )
        return out

    def target(self) -> dict:
        """The task's primary object (what the task moves): name, kind, pos, quat, its start, its half extent and
        `center`, the middle of its box (world). `pos` is the body's origin, which need not be its middle (BC3's box
        has it in its bottom face)."""
        t = self._env.truth()["primary_object"]
        out = dict(kind=t["kind"], names=list(t["names"]), pos=np.asarray(t.get("pos", t["value"]), float).copy(),
                   start=np.asarray(t["init_value"], float).copy())  # fmt: skip
        if "quat" in t:
            out["quat"] = np.asarray(t["quat"], float).copy()
        if t["kind"] == "body":
            out.update(self._shape(self._env._bid(t["names"][0])))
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

    def _placement(self):
        """The judge's placement predicate for the primary object (the task's first one when none names it); None for
        a task that places nothing."""
        env = self._env
        preds = self._judge().placements(env)
        if not preds:
            return None
        t, weld = env.truth()["primary_object"], env.mjModel.body_weldid
        root = int(weld[env._bid(t["names"][0])]) if t["kind"] == "body" else -1  # the judge may name a welded body
        return next((p for p in preds if int(weld[int(p.object.body)]) == root), preds[0])

    def _solid_hit(self, point, direction, welds=(0,)) -> tuple[float | None, int]:
        """The nearest solid geom along a ray among the bodies welded to `welds` (0: the world, what is fixed):
        (distance, geom id), or (None, -1)."""
        m, d = self._env.mjModel, self._env.mjData
        best, hit = None, -1
        # mj_ray does not see a geom drawn with alpha 0, and the scenes' collision geoms are: each one is tested
        for g in range(m.ngeom):
            if int(m.body_weldid[int(m.geom_bodyid[g])]) not in welds or not (
                m.geom_contype[g] or m.geom_conaffinity[g]
            ):
                continue  # it moves, or it is only drawn
            dist = _ray_geom(m, d, g, point, direction)
            if dist >= 0 and (best is None or dist < best):
                best, hit = dist, g
        return best, hit

    def region(self) -> dict | None:
        """Where the task wants its primary object placed, from the judge's own placement check; None for a task that
        places nothing. `name`: the body that carries the surface (the hand truck, a shelf, the table). `center`:
        the middle of the surface (world xyz), at the height of its highest point (the middle of a tilted board is
        lower). `up`: its unit normal. `corners`: its outline ((n, 3) world, counter-clockwise from above); the
        object's centre has to end inside it. `ceiling`: free height above the middle of the surface (m): the judge's
        own limit, else up to the first solid geom above that is fixed or part of the same body; None: open.
        `release`: whether the hands have to let go. The surface moves with its body: read it again after the body
        may have moved. A floor region has no outline (`center`, `corners` and `ceiling` None)."""
        pred = self._placement()
        if pred is None:
            return None
        env = self._env
        out = region_surface(env.mjData, pred)
        if out["ceiling"] is None and out["center"] is not None:
            welds = (0, int(env.mjModel.body_weldid[int(pred.region.body)]))
            out["ceiling"] = self._solid_hit(out["center"] + 1e-3 * out["up"], out["up"], welds)[0]
        return out

    def support(self) -> dict | None:
        """What the primary object stood on at the start of the episode: the first fixed, solid geom straight below
        its start position (from SUPPORT_RAY_LIFT above it: an origin in the object's bottom face lies in the surface
        itself). `name`: its body (its own name on the world body). `top`: the height of the surface there (world z).
        `corners`: the outline of that geom's bounding box seen from above ((n, 3) world at `top`, counter-clockwise;
        None for a plane, the floor). None for an object that is no body or has nothing fixed below it."""
        import mujoco

        env = self._env
        t = env.truth()["primary_object"]
        if t["kind"] != "body":
            return None
        m, d = env.mjModel, env.mjData
        start = np.asarray(t["init_value"], dtype=np.float64)[:3] + [0.0, 0.0, SUPPORT_RAY_LIFT]
        drop, g = self._solid_hit(start, np.array([0.0, 0.0, -1.0]))
        if g < 0:
            return None
        body = int(m.geom_bodyid[g])
        out = dict(name=m.body(body).name if body else m.geom(g).name, top=float(start[2] - drop), corners=None)
        if int(m.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_PLANE):
            c, h = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
            rot = d.geom_xmat[g].reshape(3, 3)
            signs = 2.0 * np.array(list(np.ndindex(2, 2, 2))) - 1.0
            pts = d.geom_xpos[g] + (c + h * signs) @ rot.T
            out["corners"] = np.array([[x, y, out["top"]] for x, y in _hull(pts[:, :2])])
        return out

    def goal(self) -> np.ndarray:
        """Where the primary object's origin (`target()["pos"]`, world xyz) has to be for the object, turned as it is
        now, to rest in the middle of `region()`: the middle of its bounding box over the surface's centre, its lowest
        point at the surface's height. A stub lift goal is the box raised `lift_height`. Tasks without a position
        goal return the object's current position."""
        env = self._env
        tgt = self.target()
        if env.split == "stub":
            if env.task_id == "Stub/lift_box":
                return tgt["start"] + np.array([0.0, 0.0, env.stub.lift_height])
            return self.pelvis()["pos"]
        pred = self._placement() if tgt["kind"] == "body" else None
        shift = None if pred is None else resting_shift(env.mjData, pred)
        if shift is not None:
            return tgt["pos"][:3] + shift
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
