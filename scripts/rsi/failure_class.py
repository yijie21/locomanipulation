"""TODO 33.15 (docs/handoff/scene-rsi-strategy-plan-20261021.md §3.5): every round's failure class and its events,
computed by code from the 50 Hz trace and the object's geometry, written into the round record
(`rec["failure_class"]`, `rec["events"]`; scene_round.run_round). A Reviewer reads the classes instead of re-deriving
them from curves, and looks hard only at "other" and at rounds whose events disagree with their class.

Events (seconds of simulated time; distances cm), from the trace first -- motor primitives, wrists, the jaw command,
the finger joints, the object's pose -- so skills that name their steps differently still classify. Two numbers come
from the motor layer's own outcomes in the round's steps, whatever the step is called: a walk's `stop_err_cm` and a
reach's `jaw_err_cm` (the measured jaw centre against its target; the trace has no reach targets).

Classes, in this order: ok; no_plan; time_limit; fell_walk (fell before the first reach) / fell; walk_off (the stance
walk stopped > WALK_OFF_CM off); pinch_reach / side_reach (the last reach before the grip ended > REACH_MISS_CM off;
pinch when the wrist points down at the grip); too_wide (graspability: the section across the jaw's closing axis at
the grip does not fit, and the object was pushed or tipped before the grip or the jaw closed on nothing); knocked
(moved > MOVED_CM or tipped > TILT_DEG before the grip); slip (gripped, then not held); miss_near (the jaw closed on
nothing near the object); other. Rounds without a trace classify from their steps alone (`events.source` "steps").
A two-hand object takes the two-hand set instead (`_classify_bimanual`). A pack round (the goal puts the object in a
container; `classify(..., goal=)`) with a trace takes the put-in's set (`_classify_pack`): in_but_not_lifted,
pick_failed, carry_dropped, stuck_on_rim, missed_opening; the object's own class stays in `events.pick_class`. A
place round (the goal also lets the object go, `released(X)`; TODO 62) ends in the container as in_not_released,
container_moved or in_not_settled, by the predicate that failed, instead of in_but_not_lifted. Its
progress stage (`stage(rec, events)`, 0-4) is what the gate compares on a pack family (gso_pack_all.md D15).

    from failure_class import classify      # scripts/rsi on sys.path
    cls, events = classify(rec, arrays, world, key, goal=task.goal)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from locomani.tasks.scene import graspability as G  # noqa: E402

WALK_OFF_CM = 5.0
REACH_MISS_CM = 5.0
REACH_GAP_CM = 8.0  # no reach outcome in the steps: the wrist reference this far ahead of the wrist counts as a miss
MOVED_CM = 2.0
TILT_DEG = 15.0
EMPTY_CM = 0.5  # a jaw opening below this after the grip closed on nothing
SETTLE_T = 1.5  # the object's reference pose: after the round's settle hold
GRIP_OPEN = 0.0245  # runtime.GRIP_OPEN: the jaw command while open
CLOSE_DROP = 0.004  # a command this far below open is a close
OFF = np.array([0.1515, 0.0, 0.0])  # runtime.OFF: wrist frame -> jaw centre
FLANK_M = (
    0.039  # a finger's outer flank from the jaw axis at finger joint 0 (robot.xml); plus the joint value when open
)
WRISTS = ("left_wrist_yaw_link", "right_wrist_yaw_link")
SIDES = ("left", "right")
FK_STRIDE = 5


def _quat_mat(q) -> np.ndarray:
    return G._quat_mat(q)


class FK:
    """Wrist poses from a trace row (pelvis xyz + quat, the 29 joints in MUJOCO_JOINT_NAMES order, as Motor.joints
    writes them), on a private MjData of `model` (the scene's or robot.xml)."""

    def __init__(self, model):
        import mujoco

        from locomani.primitives.g1_joints import MUJOCO_JOINT_NAMES

        self.mj = mujoco
        self.m, self.d = model, mujoco.MjData(model)
        self.qadr = np.array([model.jnt_qposadr[model.joint(n).id] for n in MUJOCO_JOINT_NAMES])
        self.bid = [model.body(n).id for n in WRISTS]

    def __call__(self, robot, joints) -> list[tuple[np.ndarray, np.ndarray]]:
        self.d.qpos[:3], self.d.qpos[3:7], self.d.qpos[self.qadr] = robot[:3], robot[3:7], joints
        self.mj.mj_kinematics(self.m, self.d)
        return [(self.d.xpos[b].copy(), self.d.xmat[b].reshape(3, 3).copy()) for b in self.bid]


def fk_of(world) -> FK | None:
    """The world's FK, made once and kept on it (a SceneWorld's scene model, or a StaticScene's `fk`)."""
    if world is None:
        return None
    fk = getattr(world, "fk", None) or getattr(world, "_failure_fk", None)
    if fk is None and hasattr(world, "sim"):
        fk = FK(world.sim.m)
        world._failure_fk = fk
    return fk


class _At:
    """A world whose object poses are the trace's at one moment (graspability reads `object_pose`)."""

    def __init__(self, world, poses: dict):
        self.meta, self._w, self._p = world.meta, world, poses
        if hasattr(world, "sim"):
            self.sim = world.sim
        else:
            self.m = world.m

    def object_pose(self, key):
        return self._p[key] if key in self._p else self._w.object_pose(key)


def _arrays(arrays) -> dict | None:
    if arrays is None:
        return None
    keys = arrays.files if hasattr(arrays, "files") else list(arrays.keys())
    return {k: np.asarray(arrays[k]) for k in keys}


def _tilt(q0, q1) -> float:
    z0, z1 = _quat_mat(q0)[:, 2], _quat_mat(q1)[:, 2]
    return float(np.degrees(np.arccos(np.clip(z0 @ z1, -1.0, 1.0))))


def _last_before(steps: list[dict], t: float | None, field: str) -> dict | None:
    """The last step that carries `field` and started before `t` (any step name)."""
    cand = [s for s in steps if s.get(field) is not None and (t is None or s.get("t0", 0.0) <= t + 1e-6)]
    return cand[-1] if cand else None


def _first_reach_t(steps: list[dict]) -> float | None:
    s = next((s for s in steps if s.get("jaw_err_cm") is not None), None)
    return None if s is None else float(s.get("t0", 0.0))


def _segments(names: np.ndarray, want: str) -> list[tuple[int, int]]:
    """[i0, i1) runs of frames whose primitive is `want`."""
    on = names == want
    out, i = [], 0
    while i < len(on):
        if on[i]:
            j = i
            while j < len(on) and on[j]:
                j += 1
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


def trace_events(rec: dict, z: dict, world, key: str) -> dict:
    t = z["t"].astype(float)
    names = z["primitives"][z["primitive"]] if len(z["primitives"]) else np.array([""] * len(t))
    ev: dict = dict(source="trace")
    body = world.meta["objects"][key]["body"] if world is not None and key in world.meta["objects"] else None
    obj = z.get(f"obj_{body}") if body is not None else None
    jaw = z["jaw"]
    closing = np.nonzero(jaw.min(1) < GRIP_OPEN - CLOSE_DROP)[0]
    gi = int(closing[0]) if len(closing) else None
    side = int(np.argmin(jaw[gi])) if gi is not None else 1
    ev["grip_t"] = None if gi is None else round(float(t[gi]), 2)
    ev["grip_side"] = SIDES[side]
    end = gi if gi is not None else len(t)
    walks = [s for s in _segments(names, "walk_to") if s[0] < end]
    reaches = [s for s in _segments(names, "reach") if s[0] < end]
    ev["walk_end_t"] = round(float(t[walks[-1][1] - 1]), 2) if walks else None
    ev["last_reach_end_t"] = round(float(t[reaches[-1][1] - 1]), 2) if reaches else None
    if gi is not None:
        after = [s for s in _segments(names, "reach") if s[0] > gi]
        ev["lift_t"] = round(float(t[after[0][0]]), 2) if after else None
        k = min(len(t) - 1, int(np.searchsorted(t, t[gi] + 1.0)))
        f = z["fingers"][k, 2 * side : 2 * side + 2]
        ev["opening_at_grip_cm"] = round(float(2 * (np.mean(f) + 0.023) * 100), 2)
    if reaches:
        i0, i1 = reaches[-1][0], reaches[-1][1] - 1
        w, r = z["wrists"][:, side], z["ref_wrists"][:, side]
        cmd = float(np.linalg.norm(r[i1] - r[i0]))
        ev["reach_track_ratio"] = round(float(np.linalg.norm(w[i1] - w[i0])) / cmd, 3) if cmd > 0.02 else None
        ev["reach_gap_cm"] = round(float(np.linalg.norm(r[i1] - w[i1]) * 100), 2)
    fk = fk_of(world)
    if obj is not None:
        s0 = min(len(t) - 1, int(np.searchsorted(t, SETTLE_T)))
        p0, q0 = obj[s0, :3], obj[s0, 3:7]
        d = np.linalg.norm(obj[:, :3] - p0, axis=1)
        d[:s0] = 0.0
        moved = np.nonzero(d > MOVED_CM / 100)[0]
        ev["obj_first_move_t"] = round(float(t[moved[0]]), 2) if len(moved) else None
        ev["obj_tilt_end_deg"] = round(_tilt(q0, obj[-1, 3:7]), 1)
        ev["obj_dz_end_cm"] = round(float((obj[-1, 2] - p0[2]) * 100), 2)
        pre = (gi if gi is not None else len(t)) - 1
        ev["obj_moved_before_grip_cm"] = round(float(d[: pre + 1].max() * 100), 2) if pre >= s0 else 0.0
        ev["obj_tilt_before_grip_deg"] = round(_tilt(q0, obj[max(pre, s0), 3:7]), 1)
        if len(moved):
            i = int(moved[0])
            dist = {"body": float(np.linalg.norm(z["robot"][i, :2] - obj[i, :2]))}
            if fk is not None:
                for s, (pw, Rw) in zip(SIDES, fk(z["robot"][i], z["joints"][i]), strict=True):
                    dist[f"{s}_hand"] = float(np.linalg.norm(pw + Rw @ OFF - obj[i, :3]))
            else:
                for j, s in enumerate(SIDES):
                    dist[f"{s}_hand"] = float(np.linalg.norm(z["wrists"][i, j] - obj[i, :3])) - 0.15
            hands = {k: v for k, v in dist.items() if k.endswith("hand")}
            hk = min(hands, key=hands.get)
            ev["obj_first_move_by"] = hk if hands[hk] < 0.12 else ("body" if dist["body"] < 0.6 else "other")
            ev["obj_first_move_dist_cm"] = {k: round(v * 100, 1) for k, v in dist.items()}
        if fk is not None:
            lo = walks[-1][1] - 1 if walks else 0
            hi = min(len(t), (gi if gi is not None else len(t) - 1) + 26)
            best = np.inf
            for i in range(lo, hi, FK_STRIDE):
                pw, Rw = fk(z["robot"][i], z["joints"][i])[side]
                best = min(best, float(np.linalg.norm(pw + Rw @ OFF - obj[i, :3])))
            ev["min_jaw_obj_cm"] = round(best * 100, 2) if np.isfinite(best) else None
            if gi is not None:
                pw, Rw = fk(z["robot"][gi], z["joints"][gi])[side]
                ev["jaw_obj_at_grip_cm"] = round(float(np.linalg.norm(pw + Rw @ OFF - obj[gi, :3])) * 100, 2)
                ev["pinch"] = bool(Rw[2, 0] < -0.7)
                cax = Rw[:2, 1]
                if np.linalg.norm(cax) > 0.3:
                    ref = reaches[-1][0] if reaches else max(s0, gi - 50)
                    at = _At(world, {key: (obj[ref, :3].astype(float), obj[ref, 3:7].astype(float))})
                    fit = G.fit_axis(at, key, cax)
                    ev["fit"] = {k: fit[k] for k in ("verdict", "width_m", "margin_m", "z")}
    return ev


def steps_events(rec: dict, world, key: str) -> dict:
    """What a record without a trace still tells: the grip's opening, the reach and walk errors, the approach's fit."""
    steps = rec.get("steps") or []
    ev: dict = dict(source="steps")
    grip = next((s for s in steps if s.get("opening_cm") is not None), None)
    if grip is not None:
        ev["grip_t"] = grip.get("t0")
        ev["opening_at_grip_cm"] = grip.get("opening_cm")
        ev["gripped_step"] = bool(grip.get("held"))
    st = next((s for s in steps if s.get("step") == "stance"), {})
    geom = next((s for s in steps if s.get("approach_deg") is not None), None)
    ev["pinch"] = bool(st.get("flat")) or any(s.get("step") == "descend" for s in steps)
    if world is not None and key in world.meta["objects"]:
        if ev["pinch"]:
            tp = G.top_pinch(world, key)
            if tp is not None:
                ev["fit"] = dict(verdict="fits" if tp["fits"] else "tight" if tp["margin_m"] >= 0 else "too_wide",
                                 width_m=tp["width_m"], margin_m=tp["margin_m"])  # fmt: skip
        elif geom is not None:
            fit = G.fit(world, key, np.radians(float(geom["approach_deg"])))
            ev["fit"] = {k: fit[k] for k in ("verdict", "width_m", "margin_m", "z")}
    return ev


HAND_ON_CM = 4.0  # a jaw centre this close to the box's surface at the hold counts as on it (TODO 38.11)
RISE_CM = 3.0  # the object this far above its settled height was lifted


def bimanual(world, key: str | None) -> bool:
    """A family object wider than a jaw (`bimanual`, or semantic.graspable "bimanual"): the two-hand classes apply."""
    o = (world.meta.get("objects", {}).get(key) if world is not None and key else None) or {}
    return bool(o.get("bimanual") or (o.get("semantic") or {}).get("graspable") == "bimanual")


def _box_surface_cm(p, pos, quat, box: dict) -> float:
    """Distance (cm) from a world point to the surface of an object's box (0 inside it)."""
    Rm = _quat_mat(quat)
    centre = np.asarray(pos, float) + Rm @ np.asarray(box.get("centre") or (0.0, 0.0, 0.0), float)
    local = Rm.T @ (np.asarray(p, float) - centre)
    outside = np.maximum(np.abs(local) - np.asarray(box["half_extent"], float), 0.0)
    return round(float(np.linalg.norm(outside)) * 100, 2)


def bimanual_events(z: dict, world, key: str, ev: dict) -> dict:
    """The two-hand hold's events (TODO 38.11): `hold_t` (the first `squeeze`, else the first jaw close, else the end of
    the last reach), each jaw centre's distance to the box's surface one second into the hold (`hand_box_cm`), how
    far the object moved or tipped before the hold, and the most it rose after it."""
    t = z["t"].astype(float)
    names = z["primitives"][z["primitive"]] if len(z["primitives"]) else np.array([""] * len(t))
    squeezes = _segments(names, "squeeze")
    reaches = _segments(names, "reach")
    if squeezes:
        hi = squeezes[0][0]
    elif ev.get("grip_t") is not None:
        hi = int(np.searchsorted(t, ev["grip_t"]))
    elif reaches:
        hi = reaches[-1][1] - 1
    else:
        hi = None
    ev["hold_t"] = None if hi is None else round(float(t[hi]), 2)
    body = world.meta["objects"][key]["body"] if world is not None and key in world.meta["objects"] else None
    obj = z.get(f"obj_{body}") if body is not None else None
    if obj is None:
        return ev
    s0 = min(len(t) - 1, int(np.searchsorted(t, SETTLE_T)))
    p0, q0 = obj[s0, :3], obj[s0, 3:7]
    rise = (obj[:, 2] - p0[2]) * 100
    if hi is None:
        ev["obj_rise_max_cm"] = round(float(rise[s0:].max()), 2)
        return ev
    pre = max(hi, s0)
    ev["obj_moved_before_hold_cm"] = round(float(np.linalg.norm(obj[s0 : pre + 1, :2] - p0[:2], axis=1).max()) * 100, 2)
    ev["obj_tilt_before_hold_deg"] = round(_tilt(q0, obj[pre, 3:7]), 1)
    ev["obj_rise_max_cm"] = round(float(rise[hi:].max()), 2)
    k = min(len(t) - 1, hi + 50)
    box = world.meta["objects"][key].get("box")
    fk = fk_of(world)
    if box:
        hands = {}
        for j, s in enumerate(SIDES):
            if fk is not None:
                pw, Rw = fk(z["robot"][k], z["joints"][k])[j]
                jaw = pw + Rw @ OFF
                flank = Rw[:, 1] * (FLANK_M + float(np.mean(z["fingers"][k, 2 * j : 2 * j + 2])))
                points = [jaw, jaw + flank, jaw - flank]  # the jaw centre and the two fingers' outer flanks (a hug)
            else:  # no robot model: the jaw centre is about OFF ahead of the wrist, towards the box's centre
                w = z["wrists"][k, j]
                d = obj[k, :3] + _quat_mat(obj[k, 3:7]) @ np.asarray(box.get("centre") or (0, 0, 0), float) - w
                points = [w + d / max(float(np.linalg.norm(d)), 1e-6) * float(np.linalg.norm(OFF))]
            hands[s] = min(_box_surface_cm(p, obj[k, :3], obj[k, 3:7], box) for p in points)
        ev["hand_box_cm"] = hands
    return ev


def _classify_bimanual(ev: dict, rec: dict | None = None) -> str:
    """The two-hand classes after the common ones (TODO 38.11): side_reach (neither hand got to the box),
    one_hand_short, knocked (the box moved or tipped before the hold), no_lift (both on it, it never rose), slip (it
    rose and was not held at the end), other. With a `lifted` goal and a judging window (TODO 38.19): tilted (the
    box's bottom more than the limit off level), dropped_hold (the whole goal held at some moment and then failed
    inside the window), low_lift (it rose, never to the clearance)."""
    rec = rec or {}
    why, judge = f"{rec.get('why') or ''}", rec.get("judge") or {}
    hands = ev.get("hand_box_cm")
    if hands is None:
        miss = ev.get("reach_err_cm") is not None and ev["reach_err_cm"] > REACH_MISS_CM
        return "side_reach" if miss or ev.get("hold_t") is None else "other"
    short = [s for s in SIDES if hands[s] > HAND_ON_CM]
    if len(short) == 2:
        return "side_reach"
    if len(short) == 1:
        return "one_hand_short"
    if (ev.get("obj_moved_before_hold_cm") or 0.0) > MOVED_CM or (ev.get("obj_tilt_before_hold_deg") or 0.0) > TILT_DEG:
        return "knocked"
    if (ev.get("obj_rise_max_cm") or 0.0) < RISE_CM:
        return "no_lift"
    if judge.get("ever_ok") and not judge.get("ok", True):
        return "dropped_hold"
    if "lifted(" in why and "tilted" in why:
        return "tilted"
    if "lifted(" in why and "lowest corner" in why:
        return "low_lift"
    return "slip"


PICKED_CM = 8.0  # the object this far above its settled height was picked (the one-hand pick's goal is 10 cm)
STAGE_STRIDE = 5  # the trace frames the progress stages sample (0.1 s at 50 Hz)
STAGES = ("none", "picked", "over_opening", "in_container", "goal")  # a pack round's progress, 0-4 (`stage`)
NEAR_OPENING_CM = 20.0  # last above the rim this close outside the opening: a put-in that missed, not a lost carry


def container_of(goal: list[str] | None, key: str | None, world) -> str | None:
    """The container a pack goal puts `key` in (`in(key, C)`, C an object of the scene file), else None."""
    if not goal or key is None or world is None:
        return None
    from locomani.scene_discovery.predicates import parse

    objs = world.meta.get("objects") or {}
    for g in goal:
        p = parse(g)
        if p.name == "in" and len(p.args) == 2 and p.args[0] == key and p.args[1] in objs:
            return p.args[1]
    return None


def place_goal(goal: list[str] | None, key: str | None) -> bool:
    """TODO 62 (user 2026-12-09): the goal lets `key` go (`released(key)`) -- the put-in is the whole task, the
    container is not lifted after it."""
    if not goal or key is None:
        return False
    from locomani.scene_discovery.predicates import parse

    return any(p.name == "released" and p.args[0] == key for p in map(parse, goal))


def _slice(z: dict, i0: int) -> dict:
    """The trace from frame `i0` on (per-frame arrays cut, the primitive name table kept)."""
    n = len(z["t"])
    return {k: (v[i0:] if k != "primitives" and getattr(v, "ndim", 0) and len(v) == n else v) for k, v in z.items()}


def pack_events(z: dict, world, key: str, box: str, ev: dict) -> dict:
    """The put-in's events (gso_pack.md D14), from the object's and the container's trace poses only, so the one-hand
    put-in (a `release`) and the two-hand one (the hug opens) read alike: `x_rise_max_cm` (above its settled height),
    `x_high_t` (the last moment its box's underside was above the rim, rotation ignored as the predicates do),
    `x_over_opening_cm` (there, how far the box centre was outside the container's inner footprint, 0 over it),
    `x_in_end` (the `in` predicate at the end), `x_high_end` (still above the rim at the end); for the progress stage
    (gso_pack_all.md D15) `x_over_opening_ever` (ever above the rim over the opening) and `x_in_ever` (ever in the
    container, the `in` predicate's box in the container's frame), sampled every STAGE_STRIDE frames."""
    from locomani.scene_discovery.predicates import compile_goal

    t, objs = z["t"].astype(float), world.meta["objects"]
    xo, co = z.get(f"obj_{objs[key]['body']}"), z.get(f"obj_{objs[box]['body']}")
    if xo is None or co is None:
        return ev
    xb, cb = objs[key].get("box") or {}, objs[box].get("box") or {}
    xc, xh = (np.asarray(xb.get(f) or (0.0, 0.0, 0.0), float) for f in ("centre", "half_extent"))
    cc, ch = (np.asarray(cb.get(f) or (0.0, 0.0, 0.0), float) for f in ("centre", "half_extent"))
    inner = ch[:2] - float(cb.get("wall", 0.01))
    s0 = min(len(t) - 1, int(np.searchsorted(t, SETTLE_T)))
    ev["x_rise_max_cm"] = round(float((xo[s0:, 2] - xo[s0, 2]).max()) * 100, 2)
    under = xo[:, 2] + xc[2] - xh[2]
    rim = co[:, 2] + cc[2] + ch[2]
    high = np.nonzero(under[s0:] >= rim[s0:])[0]
    i = s0 + int(high[-1]) if len(high) else None
    ev["x_high_t"] = None if i is None else round(float(t[i]), 2)

    def local_at(j: int) -> np.ndarray:
        """The object's box centre in the container's box frame at frame j."""
        Rc = _quat_mat(co[j, 3:7])
        return Rc.T @ (xo[j, :3] + _quat_mat(xo[j, 3:7]) @ xc - co[j, :3] - Rc @ cc)

    if i is not None:
        local = local_at(i)
        ev["x_over_opening_cm"] = round(float(np.linalg.norm(np.maximum(np.abs(local[:2]) - inner, 0.0))) * 100, 2)
    # the progress stages (gso_pack_all.md D15; `stage`): ever above the rim over the opening, ever in the container
    state = {"objects": {k: dict(pos=o[-1, :3].tolist(), quat=o[-1, 3:7].tolist()) for k, o in ((key, xo), (box, co))}}
    ev["x_in_end"] = bool(compile_goal([f"in({key}, {box})"], {"objects": objs, "surfaces": {}})(state)[0])
    over, inside = False, ev["x_in_end"]  # the end is a sampled moment too, judged by the predicate itself
    for j in (*range(s0, len(t), STAGE_STRIDE), len(t) - 1):
        lo = local_at(j)
        if not np.all(np.abs(lo[:2]) <= inner):
            continue
        over = over or bool(under[j] >= rim[j])
        inside = inside or bool(-ch[2] + float(cb.get("wall", 0.01)) - 0.01 <= lo[2] <= ch[2])
    ev["x_over_opening_ever"], ev["x_in_ever"] = over, inside
    ev["x_high_end"] = bool(under[-1] >= rim[-1])
    return ev


def stage(rec: dict, ev: dict) -> tuple[int, str]:
    """A pack round's progress (gso_pack_all.md D15, user 2026-11-07), by what it ever reached: 4 the goal held
    (`ok`); 3 the object was in the container at some moment; 2 it was above the rim over the opening; 1 it rose
    PICKED_CM; 0 none of these. The gate compares two versions of the skills start by start on this number
    (gate.stage_of): a round that put the object in and lost it lifting the carton still beats one that never picked
    it. A round without the pack events (no trace) is 4 or 0."""
    if rec.get("ok"):
        k = 4
    elif ev.get("x_in_ever"):
        k = 3
    elif ev.get("x_over_opening_ever"):
        k = 2
    elif (ev.get("x_rise_max_cm") or 0.0) >= PICKED_CM:
        k = 1
    else:
        k = 0
    return k, STAGES[k]


def _classify_pack(rec: dict, z: dict, world, key: str, box: str, ev: dict, place: bool = False) -> str:
    """The put-in's classes (gso_pack.md D14), after the common ones: in_but_not_lifted (the object ended in the
    container and the goal still failed: the container's lift, its two-hand class in `events.lift_class`), pick_failed
    (it never rose PICKED_CM: the pick's class is `events.pick_class`), carry_dropped (it rose and was lost before it was
    above the rim, or was last above it more than NEAR_OPENING_CM off the opening), stuck_on_rim (last above the rim
    over the opening and not in: on the rim or wedged in the opening), missed_opening (last above the rim beside the
    opening: let go, or still held, outside it). A `place` goal (`place_goal`, TODO 62) has no lift after the put-in:
    in the container and still failing is in_not_released (a hand is still on the object), container_moved (the
    container left its surface) or in_not_settled (in at the end, not through the judged window), read from the
    predicate the round's `why` names."""
    if "x_rise_max_cm" not in ev:  # classify() computes them before the common classes
        pack_events(z, world, key, box, ev)
    if "x_in_end" not in ev:
        return ev.get("pick_class") or "other"
    if ev["x_in_end"] and place:
        why = rec.get("why") or ""
        return (
            "in_not_released" if "released(" in why else "container_moved" if f"on({box}," in why else "in_not_settled"
        )
    if ev["x_in_end"]:
        i0 = int(np.searchsorted(z["t"], ev["x_high_t"])) + 1 if ev.get("x_high_t") is not None else 0
        lift = bimanual_events(_slice(z, min(i0, len(z["t"]) - 2)), world, box, {})
        ev["lift_class"] = _classify_bimanual(lift, rec)
        ev["lift_events"] = lift
        return "in_but_not_lifted"
    if ev["x_rise_max_cm"] < PICKED_CM:
        return "pick_failed"
    if ev.get("x_over_opening_cm") is None:
        return "carry_dropped"
    if ev["x_over_opening_cm"] == 0.0:
        return "stuck_on_rim"
    return "missed_opening" if ev["x_over_opening_cm"] <= NEAR_OPENING_CM else "carry_dropped"


def classify(rec: dict, arrays, world, key: str, goal: list[str] | None = None) -> tuple[str, dict]:
    """(failure class, events) of one round; see the module docstring. A bimanual object (`bimanual()`) takes the
    two-hand classes after the common ones (TODO 38.11, rules.md 35); a pack round (`goal` puts `key` in a container)
    the put-in's, with the object's own class kept as `events.pick_class` (gso_pack.md D14)."""
    steps = rec.get("steps") or []
    z = _arrays(arrays)
    two = bimanual(world, key)
    if z is not None and len(z.get("t", [])) > 1:
        ev = trace_events(rec, z, world, key)
        hint = steps_events(rec, None, key)
        ev.update({k: v for k, v in hint.items() if k not in ev and k != "source"})
        ev["pinch"] = bool(ev.get("pinch")) or hint["pinch"]  # a pinch whose wrist never pointed down is still one
        if two:
            bimanual_events(z, world, key, ev)
    else:
        ev = steps_events(rec, world, key)
    grip_t = ev.get("grip_t")
    walk = _last_before(steps, _first_reach_t(steps), "stop_err_cm")
    reach = _last_before(steps, grip_t, "jaw_err_cm") if grip_t is not None else _last_before(steps, None, "jaw_err_cm")
    ev["stop_err_cm"] = None if walk is None else walk.get("stop_err_cm")
    ev["reach_err_cm"] = None if reach is None else reach.get("jaw_err_cm")
    box = container_of(goal, key, world)
    traced = z is not None and len(z.get("t", [])) > 1
    if (
        box is not None and traced
    ):  # the put-in's events before the common classes: the stage of a fall or a time-out too
        pack_events(z, world, key, box, ev)
    why = f"{rec.get('why') or ''} {rec.get('plan_why') or ''} {rec.get('error') or ''}"
    if rec.get("ok"):
        return "ok", ev
    if "no skill covers" in why or "plan_for raised" in why:
        return "no_plan", ev
    if "episode time limit" in why:
        return "time_limit", ev
    if rec.get("fell"):
        first = _first_reach_t(steps)
        fall_t = rec.get("t_end")
        last = steps[-1].get("step") if steps else ""
        early = (first is None and last in ("walk", "settle", "stance", "turn", "door")) or (
            first is not None and fall_t is not None and fall_t < first
        )
        return ("fell_walk" if early or (first is None and ev.get("grip_t") is None and "walk" in last) else "fell"), ev
    cls = _classify_object(rec, ev, two)
    if box is not None and traced:
        ev["pick_class"] = cls
        return _classify_pack(rec, z, world, key, box, ev, place_goal(goal, key)), ev
    return cls, ev


def _classify_object(rec: dict, ev: dict, two: bool) -> str:
    """The task object's class after the common ones: walk_off, then the two-hand set or the one-hand set."""
    grip_t = ev.get("grip_t")
    if ev["stop_err_cm"] is not None and ev["stop_err_cm"] > WALK_OFF_CM:
        return "walk_off"
    if two:
        ev["judge"] = rec.get("judge")
        return _classify_bimanual(ev, rec)
    pushed = (ev.get("obj_moved_before_grip_cm") or 0.0) > MOVED_CM or (
        ev.get("obj_tilt_before_grip_deg") or 0.0
    ) > TILT_DEG
    empty = ev.get("opening_at_grip_cm") is not None and ev["opening_at_grip_cm"] < EMPTY_CM
    miss = ev["reach_err_cm"] is not None and ev["reach_err_cm"] > REACH_MISS_CM
    if ev["reach_err_cm"] is None and ev.get("reach_gap_cm") is not None:
        miss = ev["reach_gap_cm"] > REACH_GAP_CM
    if miss and not (pushed and ev.get("obj_first_move_t") is not None and grip_t is not None and ev["obj_first_move_t"] < grip_t
                     and (ev.get("fit") or {}).get("verdict") in ("tight", "too_wide")):  # fmt: skip
        return "pinch_reach" if ev.get("pinch") else "side_reach"
    fit_bad = (ev.get("fit") or {}).get("verdict") in ("tight", "too_wide")
    if fit_bad and (pushed or empty):
        return "too_wide"
    if pushed and (empty or grip_t is None):
        return "knocked"
    gripped = (ev.get("opening_at_grip_cm") or 0.0) >= EMPTY_CM or bool(ev.get("gripped_step"))
    if gripped and grip_t is not None:
        return "slip"
    if empty or grip_t is not None:
        return "miss_near"
    return "other"
