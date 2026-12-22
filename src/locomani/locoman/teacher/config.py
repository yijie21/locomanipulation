"""Teacher knobs: `TeacherConfig` (takeover, intent, handback, gate) with the motor's `MotorConfig` nested in it.

Frozen dataclasses with the `config_base` operations (`to_dict` / `from_dict` / `load` / `dump` / `with_overrides`,
dotted overrides such as `motor.walk_speed=0.3`). The contract fields come first; the fields after the
`# additions` line are additions with defaults (the root rule, the intent score, the motor).

`intent_tol` is a distance in token units: the root mean square over the window's ticks and the 64 token dimensions
of (student sample - intended token), plus `hand_weight` times the mean absolute hand-closure difference. Measured
on the stub (`smoke teacher`): a standing student (FakePolicy, noise 0.02) scores 0.047-0.073 against the intended
tokens of a slow walk and of the first ticks of a reach at the takeover root, 0.11-0.12 against walks from reset and
up to 0.26 late in a reach; a student whose samples are the intended actions plus 0.01 noise scores 0.009-0.010.
0.03 sits between the two, so a standing sample is not taken for a walk or a reach start. How far a trained
student's samples spread around a motion it can make is not measured yet: retune with its ledger scores.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from locomani.config_base import apply_overrides, config_dump, config_from_dict, config_load, config_to_dict

SCHEMA_VERSION = 1
SQUAT_MODES = ("ik", "planner")


@dataclass(frozen=True)
class MotorConfig:
    walk_speed: float = 0.34  # m/s, planner SLOW_WALK target (mode 1 spans 0.1-0.8)
    walk_min_speed: float = 0.30  # m/s, the slowest SLOW_WALK command (stub: 0.10-0.14 m/s did not step at all)
    walk_gain: float = 2.0  # 1/s, commanded speed = min(walk_speed, walk_gain * distance) near the goal
    side_min_speed: float = 0.4  # m/s, the same for a mostly sideways goal (slower commands barely step sideways)
    side_gain: float = 3.0  # 1/s
    stop_tolerance: float = 0.05  # m, a walk switches to standing (planner mode 0) within this of its goal
    stop_lead_s: float = 0.25  # s, plus this times the measured pelvis speed, forward walks (the planner stops late)
    side_lead_s: float = (
        0.3  # s, the same for a walk that sets off sideways (a sideways stride is 0.25-0.3 m and runs on)
    )
    yaw_tolerance: float = 0.07  # rad, a turn is done within this
    yaw_ki: float = 1.0  # per replan: a yaw error below yaw_i_band is added to the facing command (integral)
    yaw_i_band: float = 0.35  # rad
    yaw_i_max: float = 0.35  # rad, cap of the integral
    face_travel_min_m: float = 0.40  # a walk longer than this faces its travel direction, then turns to `yaw`
    walk_start_s: float = 1.0  # s, a walking plan the robot still stands on is kept this long before the next one
    walk_start_speed: float = 0.1  # m/s, the pelvis speed below which the robot counts as standing on it
    walk_timeout_s: float = 4.0  # s added to distance / speed before a walk gives up
    # s on walking plans with the rest unchanged by walk_stall_m and the facing by walk_stall_rad before a walk stands
    # and ends as stalled (0: never). Unchanged, not "no closer": a stub walk backwards drifts 10 cm forward for 2 s
    # before it arrives. At 1.5 s and 4 cm it would have cut BC1 walks that got there 24 to 36 ticks later
    walk_stall_s: float = 2.0
    walk_stall_m: float = 0.03
    walk_stall_rad: float = 0.15
    settle_s: float = 0.4  # s of standing after a walk or turn
    context_frames: bool = True  # replan from the last 4 measured frames (False: the legacy static context)
    posture_seconds: float = 2.0  # s of a posture change
    squat: str = field(default="ik", metadata={"choices": SQUAT_MODES})  # pelvis height by whole-body IK or mode 4
    reach_speed: float = 0.15  # m/s palm point along a reach leg
    reach_min_s: float = 0.6  # shortest leg (s)
    reach_step_m: float = 0.03  # IK waypoint spacing along a leg
    # s after the last leg before the reach ends anyway (`reach(settle=...)` overrides it per call). 1.2 leaves room
    # for both corrections; on BC1 the second one rescued no more roots (3 of 3 both ways) and cost up to 98 ticks
    # a rescue (2026-12-21)
    reach_settle_s: float = 0.5
    reach_tolerance: float = 0.015  # m palm-point error that ends the settle early (and makes the reach ok at 2x)
    reach_corrections: int = 2  # re-solves with the target shifted by the measured miss during the settle
    rotation_weight: float = 0.3  # WholeBodyIK hand_rotation_weight (rad against 10 per metre)
    arms_home_speed: float = 1.5  # rad/s, the fastest joint of arms_home (waist and arms back to standing)
    arms_home_min_s: float = 0.8  # s, its shortest duration
    arms_home_tol: float = 0.15  # rad, the largest arm joint error that still counts as home
    grip_seconds: float = 0.8  # hand closure ramp
    grip_hold_s: float = 0.2  # s after the ramp before grip returns
    # whole-body IK support envelope (names of the main motor's MotorConfig)
    waist_pitch_max: float = 0.52
    waist_dofs: str = "all"
    pelvis_height_min: float = 0.45
    pelvis_pitch_max: float = 0.60
    knee_max: float = 1.5
    pelvis_forward_max: float = 0.12
    elbow_min_deg: float = -60.0  # the elbows' lower limit in a reach without a palm rotation (the joint's own: with
    # WholeBodyIK's default 5 the forearm stops at a right angle and a hand comes back to the body only by the trunk)
    trunk_weight: float = (
        0.05  # per rad, the same reach keeps legs and waist at the reference unless the hands need them
    )

    def to_dict(self) -> dict:
        return config_to_dict(self, SCHEMA_VERSION)

    @classmethod
    def from_dict(cls, data: dict) -> MotorConfig:
        return config_from_dict(cls, data, SCHEMA_VERSION)


@dataclass(frozen=True)
class TeacherConfig:
    # student chunks sampled per intent decision; 8 until 2026-12-22 (the action head runs once per sample: 0.24 s a
    # decision at 8, 0.14 s at 4). Sample i's noise depends on (ep_seed, decision, i) only: these 4 are the first 4 of 8
    n_samples: int = 4
    decide_every: int = 10  # ticks per intent decision (the student's exec_steps)
    intent_tol: float = 0.03  # accept the closest sample within this distance (module doc), else fall back
    verify_rollout: bool = False  # roll the chosen sample and the encoded tokens out from a snapshot and compare
    replan_every: int = 25  # ticks between walking replans
    # teacher budget, 40 s; reaching it is a forced handback. 600 until 2026-12-21: a whole BC1 flow (walk to the box,
    # squeeze, lift, carry, set down, release) took 603-806 ticks, and the strict pools' roots leave 840 (bc1), 1790
    # (bc3) and 290-690 (bc6) ticks of the episode. No episode of the three is longer, so its clock ends a takeover first
    max_teacher_ticks: int = 2000
    handback_grace: int = 80  # student ticks after handback before a risk / physical stop may end the episode
    handback_label_ticks: int = 40  # the first student ticks after handback are labelled handback
    taper_ticks: int = 5  # crossfade at takeover and at handback
    # additions
    hand_weight: float = 0.5  # weight of the hand-closure distance in the intent score
    verify_tol: float = 0.05  # m, verify_rollout: largest pelvis / wrist gap between the two rollouts
    risk_hi: float = 0.65  # handback stop: risk >= max(risk_hi, start risk + risk_jump) after the grace
    risk_jump: float = 0.15
    root_rewind: int = 80  # privileged root rule: alert or stall tick minus this
    root_min_tick: int = 20
    root_min_tail: int = 40  # a root keeps at least this many ticks before the episode end
    stall_ticks: int = 250  # privileged root rule: no judge progress for this long counts as a stall
    gate_learn_tol: float = 0.05  # gate: candidate learn_loss may exceed the incumbent's by this (relative)
    gate_sign_p: float = 0.10  # gate: one-sided sign-test p needed for a paired win
    motor: MotorConfig = field(default_factory=MotorConfig)

    def __post_init__(self) -> None:
        if self.n_samples < 1 or self.decide_every < 1 or self.replan_every < 1:
            raise ValueError("n_samples, decide_every and replan_every must be >= 1")
        if self.taper_ticks < 0 or self.handback_label_ticks < 0 or self.handback_grace < 0:
            raise ValueError("taper_ticks, handback_label_ticks and handback_grace must be >= 0")
        if self.max_teacher_ticks < 1:
            raise ValueError("max_teacher_ticks must be >= 1")

    def to_dict(self) -> dict:
        return config_to_dict(self, SCHEMA_VERSION)

    @classmethod
    def from_dict(cls, data: dict) -> TeacherConfig:
        return config_from_dict(cls, data, SCHEMA_VERSION)

    @classmethod
    def load(cls, path) -> TeacherConfig:
        return config_load(cls, path)

    def dump(self, path) -> None:
        config_dump(self, path)

    def with_overrides(self, overrides: list[str]) -> TeacherConfig:
        return apply_overrides(self, overrides)
