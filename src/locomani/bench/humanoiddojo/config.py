"""Configuration, task registry, and disjoint pool definitions for HumanoidDojo-Main box-carrying.

No simulator or neural framework imports here (enforced by scripts/lint_repository.py).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from locomani.config_base import apply_overrides, config_dump, config_from_dict, config_load, config_to_dict

SCHEMA_VERSION = 1

ACTION_DIM = 78  # 64D SONIC motion token + 7D left Dex3 + 7D right Dex3
TOKEN_DIM = 64
HAND_DIM = 7
STATE_DIM = 43
ACTION_HORIZON = 16
CONTROL_HZ = 50
PHYSICS_SUBSTEPS = 10  # 500 Hz physics / 50 Hz control

# Exact 43D joint order required by official HumanoidDojo pi05_model.json & collect_trial.py
PI05_STATE_JOINT_NAMES: tuple[str, ...] = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "left_hand_index_0_joint", "left_hand_index_1_joint",
    "left_hand_middle_0_joint", "left_hand_middle_1_joint",
    "left_hand_thumb_0_joint", "left_hand_thumb_1_joint", "left_hand_thumb_2_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
    "right_hand_index_0_joint", "right_hand_index_1_joint",
    "right_hand_middle_0_joint", "right_hand_middle_1_joint",
    "right_hand_thumb_0_joint", "right_hand_thumb_1_joint", "right_hand_thumb_2_joint",
)

# Public HumanoidDojo-Main factory and retail tasks -> runtime metadata
TASKS: dict[str, dict] = {
    "I05": {
        "internal_task": "I04",
        "scene": "factory",
        "box_body": "F09",
        "target_body": "F03",
        "target_kind": "conveyor",
        "surface_z": 0.75,
        "goal_offset": (0.0, 0.0, 0.0),
        "phase_count": 3,
        "prompt": (
            "Use both arms to carry the cardboard box from the shelf without using the handles. "
            "Place it on the conveyor belt and release it once it is stably supported."
        ),
    },
    "I06": {
        "internal_task": "I05",
        "scene": "factory",
        "box_body": "F10",
        "target_body": "F04",
        "target_kind": "shelf_slot",
        "surface_z": 0.75,
        "goal_offset": (0.0, 0.0, 0.0),
        "phase_count": 4,
        "prompt": (
            "Use both arms to lift the medium cardboard box from the right side of the conveyor belt "
            "without using the handles. Place it in the reserved slot on the second shelf of the "
            "right-hand rack and release it once it is stably supported."
        ),
    },
    "I07": {
        "internal_task": "I07",
        "scene": "factory",
        "box_body": "PALLET_upper_S21_0_6",
        "target_body": "F02",
        "target_kind": "shelf",
        "surface_z": 0.75,
        "goal_offset": (0.0, 0.0, 0.0),
        "phase_count": 3,
        "prompt": (
            "Use both arms to lift the medium cardboard box from the pallet stack, carry it to the "
            "shelf, and place it on the shelf without using the box handles."
        ),
    },
    "I10": {
        "internal_task": "I10",
        "scene": "factory",
        "box_body": "PALLET_upper_S21_1_15",
        "target_body": "S21_1_15",
        "target_kind": "pallet_slot",
        "surface_z": 0.544,
        "goal_offset": (0.0, 0.10, 0.0),  # +10 cm outward toward upper pallet edge in top view
        "phase_count": 3,
        "prompt": (
            "Use both arms to lift the medium cardboard box from the far left end of the conveyor, "
            "carry it to the designated empty top-layer slot at the upper-right of the pallet stack, "
            "shifted 10 cm outward toward the upper edge of the pallet in the top view, and release it securely."
        ),
    },
    "R03": {
        "internal_task": "R01",
        "scene": "retail",
        "box_body": "R09",
        "target_body": "R08",
        "target_kind": "basket",
        "surface_z": 0.908,
        "goal_offset": (0.0, 0.0, 0.0),
        "phase_count": 3,
        "prompt": (
            "Pick up the boxed product from the counter, place it inside the nearby shopping basket, and release it."
        ),
    },
    "R04": {
        "internal_task": "R02",
        "scene": "retail",
        "box_body": "R21",
        "target_body": "R13",
        "target_kind": "basket",
        "surface_z": 0.768,
        "goal_offset": (0.0, 0.0, 0.0),
        "phase_count": 3,
        "prompt": (
            "Pick up the bottled drink from the shelf, place it inside the nearby shopping basket, and release it."
        ),
    },
    "R05": {
        "internal_task": "R04",
        "scene": "retail",
        "box_body": "R20",
        "target_body": "retail_c252",
        "target_kind": "counter",
        "surface_z": 0.910,
        "goal_offset": (0.0, 0.0, 0.0),
        "phase_count": 3,
        "prompt": (
            "Pick up the designated boxed product from the shelf near the checkout counter, "
            "place it stably on the checkout counter, and release it."
        ),
    },
}

# Disjoint pools (never collide with official blind evaluation split 'E')
POOLS: dict[str, tuple[int, int]] = {
    "P": (0, 60),     # diagnostic / RSI evolution pool
    "A": (100, 60),   # acceptance / gate pool
    "S": (200, 60),   # sealed verification pool
}
VALID_POOLS = tuple(POOLS.keys())
REFUSED_POOLS = ("E", "eval", "eval_official", "official")


def deterministic_seed(tag: str, *parts: object) -> int:
    """Stable 63-bit positive integer seed from explicit stringable parts."""
    payload = "|".join([tag, *(str(p) for p in parts)]).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def check_pool_letter(letter: str) -> str:
    """Validate pool letter and refuse official evaluation splits."""
    if letter in REFUSED_POOLS or letter not in POOLS:
        raise ValueError(f"Pool {letter!r} refused; allowed pools are {VALID_POOLS}")
    return letter


def check_task_id(public_task: str) -> str:
    """Validate public HumanoidDojo task ID."""
    if public_task not in TASKS:
        raise ValueError(f"Unknown HumanoidDojo box task {public_task!r}; expected one of {sorted(TASKS)}")
    return public_task


@dataclass(frozen=True)
class HumanoidDojoConfig:
    """Paths and runtime contract for HumanoidDojo-Main evaluation and RSI pools."""

    benchmark_root: str = "HumanoidDojo-Benchmark"
    eval_home: str = "eval_home"
    eval_config: str = "eval_home/evaluation-config.json"
    planner_onnx: str = "checkpoints/sonic/low_latency/g1/planner_sonic.onnx"
    policy_socket: str = "/tmp/humanoiddojo_pi05_policy.sock"
    render_socket: str = "/tmp/humanoiddojo_isaac_render.sock"
    pool_dir: str = "rsi_pools"
    student_label: str = "pi05_factory_box_s0"
    exec_steps: int = 10          # 50 Hz ticks executed per policy chunk (official HumanoidDojo contract)
    max_control_steps: int = 9000 # 180.0 s at 50 Hz (official HumanoidDojo deadline)
    render: bool = True           # False for fast physics-only teacher unit checks
    onnx_threads: int = 2
    socket_timeout_s: float = 120.0

    def to_dict(self) -> dict:
        return config_to_dict(self, SCHEMA_VERSION)

    @classmethod
    def from_dict(cls, data: dict) -> HumanoidDojoConfig:
        return config_from_dict(cls, data, SCHEMA_VERSION)

    @classmethod
    def load(cls, path) -> HumanoidDojoConfig:
        return config_load(cls, path)

    def dump(self, path) -> None:
        config_dump(self, path)

    def with_overrides(self, overrides: list[str]) -> HumanoidDojoConfig:
        return apply_overrides(self, overrides)


@dataclass(frozen=True)
class TeacherConfig:
    """Takeover, IntentSelector, handback, and gate thresholds."""

    n_samples: int = 8              # N parallel action-expert samples per KV-cached VLM encode
    intent_tol: float = 0.25        # calibrated on 64D SONIC RMS + hand_weight * 14D hand MAE
    hand_weight: float = 1.0
    decide_every: int = 10          # 50 Hz ticks between IntentSelector queries
    replan_every: int = 10          # 50 Hz ticks between planner_sonic walk replans
    taper_ticks: int = 5            # crossfade ticks ONLY when teacher_ticks > 0
    max_teacher_ticks: int = 3500   # 70 s teacher budget before forced handback (long warehouse carry)
    root_rewind: int = 50           # 1.0 s before detected failure/stall
    root_min_tick: int = 20
    root_min_tail: int = 30
    stall_ticks: int = 250          # 5.0 s without phase/progress gain triggers stall root
    handback_label_ticks: int = 20  # ticks after handback labelled 'handback'
    handback_grace: int = 25        # ticks after handback before physical stop check
    fall_pelvis_m: float = 0.35     # matches official HumanoidDojo fall_pelvis_m=0.35 (fixes locoman-henry 0.50 bug)
    fall_up_cos: float = 0.65       # matches official HumanoidDojo fall_up_cos=0.65
    tier_b_cap: float = 0.30        # max share of Tier-B (no-handback) rescues
    fallback_cap: float = 0.20      # max share of directly encoded fallback tokens (zero bypasses)
    learn_tol: float = 0.05         # max relative increase in pi05 flow-matching learn_loss
    gate_sign_p: float = 0.05       # paired one-sided sign-test p threshold
    verify_rollout: bool = False
    verify_tol_m: float = 0.08
    snap_fsq_grid: bool = True      # snap crossfaded SONIC tokens to 1/16 FSQ grid

    def to_dict(self) -> dict:
        return config_to_dict(self, SCHEMA_VERSION)

    @classmethod
    def from_dict(cls, data: dict) -> TeacherConfig:
        return config_from_dict(cls, data, SCHEMA_VERSION)

    def with_overrides(self, overrides: list[str]) -> TeacherConfig:
        return apply_overrides(self, overrides)
