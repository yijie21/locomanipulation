"""How a student's episode failed, read from simulator truth: the tracker and the five classes of the solo mode.

`FailureTracker(env)` watches one episode: `update(env, judge)` after every tick (it also fits `rollout.run_student`'s
`monitor=`: it never raises an alert), `record(env)` at the end. It reads the task's primary object (a body: the box)
and its contacts the way the official checker does (`ContactReader`: an active contact within 2 mm; the robot is the
pelvis and what hangs on it, a hand is a wrist_yaw link and what hangs on it):

    touch_tick     first tick the robot touched the object
    lift_tick      first tick of CARRY_TICKS ticks in a row with the object touching the robot and nothing else
    loss ticks     after the lift, the first tick of every LOST_TICKS ticks in a row without the robot touching it
    official_tick  first tick the task's own check passed (PlacedJudge.official_done; any other judge: its success)
    drop_tick      the first loss that the official success did not follow within DROP_GRACE ticks: the object left
                   the robot somewhere else than the target
    max_rise_m, box_start, box_end, box_moved_m, target_gap_m (the object's origin to the middle of the target
    surface, horizontal, at the end), held_at_end, the judge's stop, stage and, under PlacedJudge, the placed checks
    that failed at the last tick

`classify(record)` gives the first class that holds (CLASSES; STUDENT_OK for an episode that ended in success):

    fell            the robot fell
    never_lifted    the object never left its support in the robot's hands
    dropped         lifted, then it left the robot away from the target (`drop_tick`)
    not_placed      the task's own check passed and PlacedJudge's did not: at the target, not placed
    not_at_target   lifted and held, never at the target in time

A task whose primary object is no body (the stub's stand task) has no lift: its record's `lifted` is None and its class
is `fell` or `not_at_target`.
"""

from __future__ import annotations

import numpy as np

CLASSES = ("fell", "never_lifted", "dropped", "not_placed", "not_at_target")
STUDENT_OK = "student_ok"
CARRY_TICKS = 10  # ticks in a row carried (the robot and nothing else touches the object) that make a lift
LOST_TICKS = 5  # ticks in a row without a robot contact that make a loss
DROP_GRACE = 50  # ticks after a loss within which the official success makes it a release at the target, not a drop
CONTACT_DIST = 0.002  # m, the official `contact` primitive's limit
SIDES = ("left", "right")


def _descendants(model, body: int) -> np.ndarray:
    """A mask over the bodies: `body` and everything below it in the kinematic tree."""
    mask = np.zeros(model.nbody, bool)
    mask[body] = True
    for b in range(1, model.nbody):  # a body's parent has a smaller id
        mask[b] |= mask[int(model.body_parentid[b])]
    return mask


class ContactReader:
    """Who touches the task's primary object now. `box` is None for a task whose primary object is no body."""

    def __init__(self, env) -> None:
        m = env.mjModel
        geom_body = np.asarray(m.geom_bodyid)
        solid = (np.asarray(m.geom_contype) != 0) | (np.asarray(m.geom_conaffinity) != 0)
        self.robot = _descendants(m, int(env._pelvis_id))[geom_body] & solid
        self.hand = {
            s: _descendants(m, int(b))[geom_body] & solid for s, b in zip(SIDES, (env._lw_id, env._rw_id), strict=True)
        }
        feet = np.zeros(m.nbody, bool)
        for s in SIDES:
            try:
                feet |= _descendants(m, int(env._bid(f"{s}_ankle_pitch_link")))
            except Exception:  # noqa: BLE001 - a model without that link has no feet to leave out
                pass
        self.feet = feet[geom_body]
        primary = env.truth()["primary_object"]
        self.box = int(env._bid(primary["names"][0])) if primary["kind"] == "body" else None
        weld = np.asarray(m.body_weldid)
        self.box_geoms = (
            (weld[geom_body] == weld[self.box]) & solid if self.box is not None else np.zeros(m.ngeom, bool)
        )

    def pairs(self, env) -> tuple[np.ndarray, np.ndarray]:
        """The geoms of every active contact, as two arrays."""
        d = env.mjData
        if not d.ncon:
            return np.zeros(0, np.int64), np.zeros(0, np.int64)
        c = d.contact
        live = (np.asarray(c.efc_address) >= 0) & (np.asarray(c.dist) <= CONTACT_DIST)
        return np.asarray(c.geom1)[live].astype(np.int64), np.asarray(c.geom2)[live].astype(np.int64)

    def box_touch(self, env) -> np.ndarray:
        """The geoms that touch the object now."""
        a, b = self.pairs(env)
        ia, ib = self.box_geoms[a], self.box_geoms[b]
        return np.where(ia, b, a)[ia ^ ib]

    def name(self, env, geom: int) -> str:
        """A geom's body by name (its own name on the world body)."""
        m = env.mjModel
        body = int(m.geom_bodyid[geom])
        return str(m.body(body).name if body else m.geom(int(geom)).name) or f"geom{int(geom)}"

    def read(self, env) -> dict:
        """hands {left, right}, robot (any part of it), support (anything else) on the object; `on`: what else it
        touches, by name; `robot_touches`: what the robot touches besides the object, the feet's contacts left out."""
        other = self.box_touch(env)
        a, b = self.pairs(env)
        ra, rb = self.robot[a], self.robot[b]
        mine, theirs = np.where(ra, a, b)[ra ^ rb], np.where(ra, b, a)[ra ^ rb]
        keep = ~self.feet[mine] & ~self.box_geoms[theirs]
        return dict(
            hands={s: bool(self.hand[s][other].any()) for s in SIDES},
            robot=bool(self.robot[other].any()),
            support=bool((~self.robot[other]).any()),
            on=sorted({self.name(env, g) for g in other[~self.robot[other]]}),
            robot_touches=sorted({self.name(env, g) for g in theirs[keep]}),
        )


def _xyz(v) -> list[float]:
    return [round(float(x), 4) for x in np.asarray(v, dtype=float).reshape(-1)[:3]]


class FailureTracker:
    """One episode's object events (module doc). Build it on the episode's env; `update` after every tick."""

    def __init__(self, env) -> None:
        self.contacts = ContactReader(env)
        self.box = self.contacts.box
        self.judge = None
        self.ticks = 0
        self.touch_tick: int | None = None
        self.lift_tick: int | None = None
        self.official_tick: int | None = None
        self.losses: list[int] = []
        self.carry_ticks = 0
        self.max_rise = 0.0
        self.held = False
        self._carry = self._lost = 0
        self._start: np.ndarray | None = None

    def _official(self, judge) -> bool:
        done = getattr(judge, "official_done", None)
        return bool(judge.r.get("success")) if done is None else bool(done)

    def update(self, env, judge) -> dict:
        """One tick. Returns the monitor's dict (never an alert), so the tracker can be `run_student`'s monitor."""
        self.judge = judge
        self.ticks += 1
        tick = int(env.step_50hz)
        if self.official_tick is None and self._official(judge):
            self.official_tick = tick
        if self.box is not None:
            if self._start is None:
                self._start = np.asarray(env.truth()["primary_object"]["init_value"], dtype=float)[:3].copy()
            other = self.contacts.box_touch(env)
            robot = bool(self.contacts.robot[other].any())
            carried = robot and not bool((~self.contacts.robot[other]).any())
            self.held = robot
            if robot and self.touch_tick is None:
                self.touch_tick = tick
            self.carry_ticks += carried
            self._carry = self._carry + 1 if carried else 0
            if self.lift_tick is None and self._carry >= CARRY_TICKS:
                self.lift_tick = tick - CARRY_TICKS + 1
            self._lost = 0 if robot else self._lost + 1
            if self.lift_tick is not None and self._lost == LOST_TICKS:
                self.losses.append(tick - LOST_TICKS + 1)
            self.max_rise = max(self.max_rise, float(env.mjData.xpos[self.box][2] - self._start[2]))
        return {"alert": False, "reason": None}

    def _target_gap(self, env) -> float | None:
        """Horizontal distance from the object's origin to the middle of the target surface, when the task has one."""
        try:
            from locomani.locoman.judge import region_surface

            preds = self.judge.placements(env)
            weld = env.mjModel.body_weldid  # the judge may name a body welded to the primary object
            pred = next((p for p in preds if int(weld[int(p.object.body)]) == int(weld[self.box])), None)
            pred = pred if pred is not None else (preds[0] if preds else None)
            center = region_surface(env.mjData, pred)["center"] if pred is not None else None
            if center is None:
                return None
            return round(float(np.linalg.norm(env.mjData.xpos[self.box][:2] - np.asarray(center)[:2])), 4)
        except Exception:  # noqa: BLE001 - a judge without placement predicates has no target surface
            return None

    def record(self, env) -> dict:
        """The episode's record, with its `class` (module doc). Plain JSON values."""
        j = self.judge
        stop = (None if j is None else j.stop) or "max_ticks"
        fell = stop == "robot_fell" or bool(env.check_fall()[0])
        drop = next((t for t in self.losses if self.official_tick is None or self.official_tick > t + DROP_GRACE), None)
        out: dict = dict(
            stop=str(stop),
            end_tick=int(env.step_50hz),
            seen_ticks=int(self.ticks),
            stage=int(getattr(j, "completed_steps", 0)),
            stages=int(getattr(j, "total_steps", 1)),
            fell=bool(fell),
            official_tick=self.official_tick,
            placed_ticks=int(getattr(j, "placed_ticks", 0) or 0),
            failing_checks=sorted({k for c in (getattr(j, "checks", None) or []) for k, v in c.items() if not v}),
            lifted=None,
        )
        if self.box is not None:
            start = self._start if self._start is not None else np.asarray(env.mjData.xpos[self.box], dtype=float)
            end = np.asarray(env.mjData.xpos[self.box], dtype=float)
            out.update(
                lifted=self.lift_tick is not None,
                touch_tick=self.touch_tick,
                lift_tick=self.lift_tick,
                carry_ticks=int(self.carry_ticks),
                loss_ticks=[int(t) for t in self.losses[:5]],
                drop_tick=drop,
                held_at_end=bool(self.held),
                max_rise_m=round(float(self.max_rise), 4),
                box_start=_xyz(start),
                box_end=_xyz(end),
                box_moved_m=round(float(np.linalg.norm(end - start)), 4),
                target_gap_m=self._target_gap(env),
            )
        out["class"] = classify(out)
        return out


def classify(record: dict) -> str:
    """The first class of CLASSES that holds for a record (module doc); STUDENT_OK when the episode succeeded."""
    if record.get("stop") == "success":
        return STUDENT_OK
    if record.get("fell") or record.get("stop") == "robot_fell":
        return "fell"
    if record.get("lifted") is not None:
        if not record["lifted"]:
            return "never_lifted"
        if record.get("drop_tick") is not None:
            return "dropped"
    return "not_placed" if record.get("official_tick") is not None else "not_at_target"


def counts(records) -> dict:
    """{class: n} over records (or their class names), every class of CLASSES present, STUDENT_OK and "unknown" last
    when they occur."""
    out = dict.fromkeys(CLASSES, 0)
    for r in records:
        c = r if isinstance(r, str) else (r or {}).get("class")
        c = c if c in CLASSES or c == STUDENT_OK else "unknown"
        out[c] = out.get(c, 0) + 1
    return out
