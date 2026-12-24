"""What a solo teacher package sees: the `SoloFacade` (`env` in the package) and its privileged `SoloView`.

    env.K, env.task, env.instruction       the package's parameters (the bed sets K), the task id and its prompt
    env.t, env.tick                        ticks since takeover, the episode's 50 Hz tick
    env.me                                 the ten primitives (`teacher.motor.LocomanMotor`): walk_to, turn, sidestep,
                                           posture, reach, arms_home, grip, release, squeeze, hold; each returns an
                                           Outcome (ok, info)
    env.view                               simulator truth, read only: the handback mode's view (pelvis, wrist, hand,
                                           objects, target, progress, region, goal, support) and four more:
                                             obstacles(around=None, radius=1.0)  the solid things near a point
                                             contacts()                          who touches the object, and what
                                                                                 the robot touches
                                             checks()                            the strict judge's checks, now
                                             failure()                           how the student failed here
    env.blocks                             the four legacy blocks (`teacher.blocks.Blocks`): resample, residual,
                                           tangent_steer, hand_timing (they execute a student sample)
    env.mark(name), env.note(text)         a named tick for the row, a line of text for the row

There is no `env.handback`: the package finishes the task itself. Returning from `run` ends the package's control; the
harness then holds the motor's reference until the judge stops the episode (takeover.py). Units: m, rad, s; world
frame, quaternions wxyz. The view reads the simulator and writes nothing to it.
"""

from __future__ import annotations

import numpy as np

from locomani.locoman.judge import PLACED_HOLD_TICKS
from locomani.locoman.solo.failure import ContactReader
from locomani.locoman.teacher.facade import MAX_NOTE_LEN, MAX_NOTES, TruthView

MAX_OBSTACLES = 40
GEOM_KINDS = ("plane", "hfield", "sphere", "capsule", "ellipsoid", "cylinder", "box", "mesh")  # mjtGeom 0..7
PLANE = 0


def _plain(x):
    """A copy with plain Python values (the record came from JSON or from numpy)."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x


class SoloView(TruthView):
    """`TruthView` and the solo mode's four additions; every array is a copy, nothing is written to the simulator."""

    def __init__(
        self, env, judge_ref, motor=None, *, failure: dict | None = None, contacts: ContactReader | None = None
    ):
        super().__init__(env, judge_ref, motor)
        self._failure = _plain(dict(failure or {}))
        self._contacts = contacts if contacts is not None else ContactReader(env)

    def obstacles(self, around=None, radius: float = 1.0) -> list:
        """The solid geoms within `radius` m of `around` (world xyz; default: the middle of `region()`, else the
        object) that are neither the robot's nor the object's, nearest first, at most MAX_OBSTACLES; planes (the
        floor) are left out. Each: `name` (the geom's, else its body's), `body`, `kind` (box, mesh, cylinder, ...),
        `center` (world xyz of its bounding box, now), `half_extent` (of that box, along its own axes), `rot` (3x3,
        its axes in the world), `fixed` (welded to the world: it does not move when pushed), `dist` (m from `around`
        to its bounding sphere; 0 inside). A shelf's posts, a table's top and legs and a hand truck's boards are
        geoms of their bodies: read them here before a reach or a carry passes them."""
        env = self._env
        m, d, c = env.mjModel, env.mjData, self._contacts
        if around is None:
            region = self.region()
            around = region["center"] if region is not None and region["center"] is not None else self.target()["pos"]
        p = np.asarray(around, dtype=np.float64).reshape(-1)[:3]
        solid = (np.asarray(m.geom_contype) != 0) | (np.asarray(m.geom_conaffinity) != 0)
        keep = solid & ~c.robot & ~c.box_geoms & (np.asarray(m.geom_type) != PLANE)
        ids = np.flatnonzero(keep)
        if not ids.size:
            return []
        gap = np.maximum(np.linalg.norm(d.geom_xpos[ids] - p, axis=1) - np.asarray(m.geom_rbound)[ids], 0.0)
        out = []
        for g, dist in sorted(
            zip(ids[gap <= float(radius)], gap[gap <= float(radius)], strict=True), key=lambda x: x[1]
        ):
            g = int(g)
            body = int(m.geom_bodyid[g])
            rot = np.array(d.geom_xmat[g], dtype=np.float64).reshape(3, 3)
            kind = int(m.geom_type[g])
            out.append(
                dict(
                    name=str(m.geom(g).name or m.body(body).name),
                    body=str(m.body(body).name),
                    kind=GEOM_KINDS[kind] if 0 <= kind < len(GEOM_KINDS) else str(kind),
                    center=d.geom_xpos[g] + rot @ m.geom_aabb[g][:3],
                    half_extent=np.array(m.geom_aabb[g][3:], dtype=np.float64),
                    rot=rot,
                    fixed=int(m.body_weldid[body]) == 0,
                    dist=round(float(dist), 4),
                )
            )
            if len(out) >= MAX_OBSTACLES:
                break
        return out

    def contacts(self) -> dict:
        """Active contacts now, by the official checker's rule (within 2 mm). `hands`: {left, right} whether that hand
        touches the object; `robot`: any part of the robot touches it; `support`: something else does; `on`: the
        names of what else it touches (the table, a shelf board, the hand truck, the floor); `robot_touches`: what
        the robot touches besides the object, its feet's contacts left out (a wrist on a shelf post, a thigh on the
        table). All False and empty for a task whose object is no body."""
        return self._contacts.read(self._env)

    def checks(self) -> dict | None:
        """The strict judge's state now, or None when the episode is judged by the official check alone. `official`:
        the task's own check has passed; `placed_ticks`: ticks in a row with every check true, `need` of them make
        the success; `checks`: the last tick's checks on the object's placement (valid, supported, centered,
        released, still, upright; {} before the first tick); `failing`: the names that are False."""
        j = self._judge()
        if not hasattr(j, "placed_ticks"):
            return None
        rows = list(getattr(j, "checks", None) or [])
        mine: dict = {}
        if rows:
            preds, pred = j.placements(self._env), self._placement()
            idx = next((i for i, p in enumerate(preds) if p is pred), 0)
            mine = {str(k): bool(v) for k, v in rows[min(idx, len(rows) - 1)].items()}
        return dict(
            official=bool(j.official_done),
            placed_ticks=int(j.placed_ticks),
            need=int(PLACED_HOLD_TICKS),
            checks=mine,
            failing=sorted(k for k, v in mine.items() if not v),
        )

    def failure(self) -> dict:
        """How the student failed from this root (failure.py's record: `class`, the ticks of the first touch, the
        lift, a drop and the official success, where the object ended, the checks that failed); {} when the root
        carries none. A fresh copy."""
        return _plain(self._failure)


class SoloFacade:
    """The solo package's `env`: the handback facade without `handback`."""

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

    def mark(self, name: str) -> None:
        self._session.marks[str(name)[:60]] = int(self._session.tick)

    def note(self, text: str) -> None:
        if len(self._session.notes) < MAX_NOTES:
            self._session.notes.append(str(text)[:MAX_NOTE_LEN])
