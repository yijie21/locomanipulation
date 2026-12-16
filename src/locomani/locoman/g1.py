"""G1 + Dex3 constants for LocoMan: joint layout, hand closure, camera, quaternion helpers, SONIC parameters.

Ported from the orphan branch `locoman` (`code/locoman_sonic_env.py`). The numeric constants and quaternion helpers
are kept verbatim: the planner encoder and the env's reset settle depend on them bit for bit.

Index arrays. The legacy code hard-coded the layout of LocoMan's `scene_43dof.xml`: the robot's free joint first,
then 43 hinges in tree order (legs 12, waist 3, left arm 7, left hand 7, right arm 7, right hand 7), one torque motor
per hinge in the same order, each hand as [thumb_0, thumb_1, thumb_2, middle_0, middle_1, index_0, index_1].
`index_map(model)` derives the same arrays from joint names, so the env runs on any scene with those joint names
(the stub's `g1_29dof_with_hand.xml` lists actuators body-first and orders the right hand thumb/index/middle), and
`index_map(model, expect_legacy=True)` refuses a LocoMan scene whose layout differs from the legacy constants.

Dex3 closure. `LH_CLOSED_MJ` / `RH_CLOSED_MJ` and `HAND_KP` / `HAND_KD` are the legacy env's (the 70k baseline was
measured with them). The official eval's `HAND_CLOSED` differs (thumb 1.05/1.75, fingers 1.57/1.75) and is not used.

SONIC parameters (`default_angles`, `kps`, `kds`, `g1_action_scale`, the two permutations) are read from
`policy_parameters.hpp` by the official `load_parameters`. The official eval package is imported under a private
package name (`official_module`); see that function for why a plain import does not work.
"""

from __future__ import annotations

import hashlib
import importlib.abc
import importlib.machinery
import importlib.util
import re
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from locomani.primitives.g1_joints import MUJOCO_JOINT_NAMES
from locomani.primitives.g1_joints import MUJOCO_TO_ISAACLAB as _M2I

# --- the legacy scene_43dof.xml layout (code/locoman_sonic_env.py) -------------------------------------------------
BODY29_ACT_IDX = np.array(list(range(0, 22)) + list(range(29, 36)), dtype=np.int64)
BODY29_QPOS_IDX = 7 + BODY29_ACT_IDX
BODY29_QVEL_IDX = 6 + BODY29_ACT_IDX
LH_ACT_IDX = np.arange(22, 29, dtype=np.int64)
RH_ACT_IDX = np.arange(36, 43, dtype=np.int64)
LH_QPOS_IDX = 7 + LH_ACT_IDX
RH_QPOS_IDX = 7 + RH_ACT_IDX
LH_QVEL_IDX = 6 + LH_ACT_IDX
RH_QVEL_IDX = 6 + RH_ACT_IDX

# MuJoCo hand order [thumb_0..2, middle_0..1, index_0..1] -> LocoMan state order [index_0..1, middle_0..1, thumb_0..2]
HAND_MJ_TO_STATE = np.array([5, 6, 3, 4, 0, 1, 2], dtype=np.int64)
HAND_FINGERS = ("thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1")
HAND_STATE_FINGERS = tuple(HAND_FINGERS[i] for i in HAND_MJ_TO_STATE)

# Closed Dex3 finger targets in HAND_FINGERS order (legacy env; not the official eval's HAND_CLOSED)
LH_CLOSED_MJ = np.array([0.0, 0.48, 1.45, -1.50, -1.70, -1.50, -1.70], dtype=np.float64)
RH_CLOSED_MJ = np.array([0.0, -0.48, -1.45, 1.50, 1.70, 1.50, 1.70], dtype=np.float64)
HAND_KP = 1.5
HAND_KD = 0.10
HAND_TAU_CLIP = 3.0

# LocoMan meta/cameras.json (width=672, height=376, fy=267.0); the camera is head_camera_left on torso_link
CAM_WIDTH = 672
CAM_HEIGHT = 376
CAM_FOVY_DEG = float(2.0 * np.rad2deg(np.arctan((CAM_HEIGHT / 2.0) / 267.0)))
CAM_POS_TORSO = np.array([0.06, 0.06, 0.45], dtype=np.float64)
CAM_QUAT_BY_PITCH = {
    30: np.array([0.6126162114378992, 0.353412590552683, -0.3536941345835999, -0.6121285628717835]),
    40: np.array([0.6411114968046109, 0.29871722939330486, -0.29895520069120396, -0.6406011657093835]),
    50: np.array([0.6647275365669335, 0.24174844974784904, -0.2419410372074624, -0.6641984068703757]),
}
EGO_CAMERA = "head_camera_left"
FRONT_CAMERA = "front"

# IsaacLab joint subsets used by the planner encoder
LOWER_BODY_ISAAC_IDX = np.array([0, 3, 6, 9, 13, 17, 1, 4, 7, 10, 14, 18], dtype=np.int64)
WRIST_ISAAC_IDX = np.array([23, 24, 25, 26, 27, 28], dtype=np.int64)
ARM_14_ISAAC_IDX = np.array([11, 12, 15, 16, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28], dtype=np.int64)
LEFT_ARM_7_ISAAC_IDX = np.array([11, 15, 19, 21, 23, 25, 27], dtype=np.int64)
RIGHT_ARM_7_ISAAC_IDX = np.array([12, 16, 20, 22, 24, 26, 28], dtype=np.int64)
UPPER_17_ISAAC_IDX = np.array([2, 5, 8, 11, 12, 15, 16, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28], dtype=np.int64)

BODY_JOINTS = tuple(MUJOCO_JOINT_NAMES)  # 29 body joints, MuJoCo order (= the official BODY_JOINTS)
# q_isaac = q_mujoco[MUJOCO_TO_ISAACLAB]; equals the hpp's mujoco_to_isaaclab (tests/test_locoman_runtime_sonic.py)
MUJOCO_TO_ISAACLAB = np.asarray(_M2I, dtype=np.int64)
PELVIS_BODY = "pelvis"
WRIST_BODIES = {"left": "left_wrist_yaw_link", "right": "right_wrist_yaw_link"}
STANDING_Z = 0.788740  # the planner's default root height


def hand_joint_names(side: str) -> tuple[str, ...]:
    """The 7 Dex3 joints of one hand in HAND_FINGERS (legacy MuJoCo) order."""
    return tuple(f"{side}_hand_{finger}_joint" for finger in HAND_FINGERS)


# --- quaternion helpers (wxyz), verbatim from the legacy module ----------------------------------------------------
def quat_normalize(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    return np.where(n > 1e-12, q / n, np.array([1.0, 0.0, 0.0, 0.0]))


def quat_conj(q: np.ndarray) -> np.ndarray:
    r = np.asarray(q, dtype=np.float64).copy()
    r[..., 1:] *= -1.0
    return r


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        axis=-1,
    )


def calc_heading_quat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    half = 0.5 * yaw
    return np.array([np.cos(half), 0.0, 0.0, np.sin(half)], dtype=np.float64)


def quat_slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    q0 = quat_normalize(q0)
    q1 = quat_normalize(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        return quat_normalize((1.0 - t) * q0 + t * q1)
    theta_0 = np.arccos(np.clip(dot, -1.0, 1.0))
    theta = theta_0 * t
    q2 = quat_normalize(q1 - q0 * dot)
    return q0 * np.cos(theta) + q2 * np.sin(theta)


def quat_to_6d_rowwise(q: np.ndarray) -> np.ndarray:
    q = quat_normalize(q)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - w * z)
    r10 = 2.0 * (x * y + w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    return np.stack([r00, r01, r10, r11, r20, r21], axis=-1)


def _rotation(quat_wxyz: np.ndarray) -> np.ndarray:
    q = quat_normalize(quat_wxyz)
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def gravity_body(quat_wxyz: np.ndarray) -> np.ndarray:
    """World gravity direction [0, 0, -1] in the body frame, float64 (what the SONIC shim feeds the decoder)."""
    return _rotation(quat_wxyz).T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)


def projected_gravity(quat_wxyz: np.ndarray) -> np.ndarray:
    """The legacy float32 projected gravity (GR00T state and the 154-D proprioceptive vector)."""
    return gravity_body(quat_wxyz).astype(np.float32)


def pelvis_tilt_and_roll_deg(quat_wxyz: np.ndarray) -> tuple[float, float]:
    g = projected_gravity(quat_wxyz)
    tilt = float(np.rad2deg(np.arccos(np.clip(-float(g[2]), -1.0, 1.0))))
    w, x, y, z = float(quat_wxyz[0]), float(quat_wxyz[1]), float(quat_wxyz[2]), float(quat_wxyz[3])
    roll = float(np.rad2deg(np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))))
    return tilt, roll


def yaw_quat(yaw_rad: float) -> np.ndarray:
    half = 0.5 * float(yaw_rad)
    return np.array([np.cos(half), 0.0, 0.0, np.sin(half)], dtype=np.float64)


# --- name-derived indices --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class IndexMap:
    """Addresses of the G1 joints in one MjModel; hand arrays are in HAND_FINGERS order."""

    base_qpos: int  # qpos address of the pelvis free joint (7 values: pos, wxyz)
    base_qvel: int  # qvel address of the pelvis free joint (6 values: linear world, angular body)
    body_qpos: np.ndarray
    body_qvel: np.ndarray
    body_act: np.ndarray
    lh_qpos: np.ndarray
    lh_qvel: np.ndarray
    lh_act: np.ndarray
    rh_qpos: np.ndarray
    rh_qvel: np.ndarray
    rh_act: np.ndarray

    def legacy_differences(self) -> list[str]:
        """How this layout differs from the legacy scene_43dof.xml constants (empty: identical)."""
        expected = {
            "base_qpos": 0,
            "base_qvel": 0,
            "body_qpos": BODY29_QPOS_IDX,
            "body_qvel": BODY29_QVEL_IDX,
            "body_act": BODY29_ACT_IDX,
            "lh_qpos": LH_QPOS_IDX,
            "lh_qvel": LH_QVEL_IDX,
            "lh_act": LH_ACT_IDX,
            "rh_qpos": RH_QPOS_IDX,
            "rh_qvel": RH_QVEL_IDX,
            "rh_act": RH_ACT_IDX,
        }
        out = []
        for name, want in expected.items():
            got = getattr(self, name)
            if not np.array_equal(np.asarray(got), np.asarray(want)):
                out.append(f"{name}: {np.asarray(got).tolist()} != legacy {np.asarray(want).tolist()}")
        return out


def index_map(model, *, expect_legacy: bool = False) -> IndexMap:
    """Joint, actuator, qpos and qvel indices of the G1 in `model`, from joint names.

    Each of the 43 hinges needs exactly one joint-transmission actuator. With `expect_legacy=True` (a real LocoMan
    scene) the result must equal the legacy constants, else ValueError lists the differences.
    """
    import mujoco

    def joint(name):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            raise KeyError(f"joint {name!r} is not in the model")
        return jid

    def actuator(jid, name):
        ids = np.flatnonzero(
            (model.actuator_trnid[:, 0] == jid) & (model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT)
        )
        if len(ids) != 1:
            raise ValueError(f"joint {name!r} needs exactly one actuator, found {len(ids)}")
        return int(ids[0])

    def arrays(names):
        jids = [joint(n) for n in names]
        q = np.array([model.jnt_qposadr[j] for j in jids], dtype=np.int64)
        v = np.array([model.jnt_dofadr[j] for j in jids], dtype=np.int64)
        a = np.array([actuator(j, n) for j, n in zip(jids, names, strict=True)], dtype=np.int64)
        return q, v, a

    pelvis = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, PELVIS_BODY)
    if pelvis < 0:
        raise KeyError("body 'pelvis' is not in the model")
    root = int(model.body_jntadr[pelvis])
    if root < 0 or model.jnt_type[root] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError("the G1 pelvis needs a free root joint")
    bq, bv, ba = arrays(BODY_JOINTS)
    lq, lv, la = arrays(hand_joint_names("left"))
    rq, rv, ra = arrays(hand_joint_names("right"))
    im = IndexMap(
        base_qpos=int(model.jnt_qposadr[root]),
        base_qvel=int(model.jnt_dofadr[root]),
        body_qpos=bq,
        body_qvel=bv,
        body_act=ba,
        lh_qpos=lq,
        lh_qvel=lv,
        lh_act=la,
        rh_qpos=rq,
        rh_qvel=rv,
        rh_act=ra,
    )
    if expect_legacy:
        diff = im.legacy_differences()
        if diff:
            raise ValueError("LocoMan scene layout differs from the legacy constants: " + "; ".join(diff))
    return im


# --- the official LocoMan eval package, imported under a private name -----------------------------------------------
_ABSOLUTE_EVAL_IMPORT = re.compile(r"^(\s*)(from|import)\s+eval\.", re.M)


class _OfficialLoader(importlib.machinery.SourceFileLoader):
    """Compiles an official eval module with its absolute `eval.` imports pointed at the private package name.

    The official package mixes relative imports with absolute ones (`from eval.sync_eval_mujoco.progress import`,
    including one inside a function), so it only imports as a top-level `eval`, a name this repository must not put
    on sys.path. Rewriting the import statements at compile time keeps every module under one private name. Bytecode
    is neither read from nor written to the official tree's __pycache__.
    """

    def get_code(self, fullname):
        path = self.get_filename(fullname)
        source = importlib.util.decode_source(self.get_data(path))
        package = fullname.split(".", 1)[0]
        source = _ABSOLUTE_EVAL_IMPORT.sub(lambda m: f"{m[1]}{m[2]} {package}.", source)
        return compile(source, path, "exec", dont_inherit=True)


class _OfficialFinder(importlib.abc.MetaPathFinder):
    def __init__(self, name: str, root: Path):
        self.name, self.root = name, root

    def find_spec(self, fullname, path=None, target=None):
        if fullname != self.name and not fullname.startswith(self.name + "."):
            return None
        rel = fullname.split(".")[1:]
        base = self.root.joinpath(*rel)
        if (base / "__init__.py").is_file():
            init = base / "__init__.py"
            return importlib.util.spec_from_file_location(
                fullname, init, loader=_OfficialLoader(fullname, str(init)), submodule_search_locations=[str(base)]
            )
        module = base.with_suffix(".py")
        if module.is_file():
            return importlib.util.spec_from_file_location(
                fullname, module, loader=_OfficialLoader(fullname, str(module))
            )
        return None


OFFICIAL_PACKAGE_PREFIX = "_locoman_official_eval_"


def official_package_name(official_root) -> str:
    root = str(Path(official_root).resolve())
    return OFFICIAL_PACKAGE_PREFIX + hashlib.sha1(root.encode()).hexdigest()[:10]


def official_module(official_root, dotted: str):
    """Import `<official_root>/eval/<dotted>` (e.g. "sync_eval_mujoco.sonic") under a private package name."""
    root = Path(official_root).resolve() / "eval"
    if not (root / "__init__.py").is_file():
        raise FileNotFoundError(f"official LocoMan eval package not found: {root}")
    name = official_package_name(official_root)
    if not any(isinstance(f, _OfficialFinder) and f.name == name for f in sys.meta_path):
        sys.meta_path.insert(0, _OfficialFinder(name, root))
    return importlib.import_module(f"{name}.{dotted}")


@lru_cache(maxsize=8)
def _parameters(official_root: str, hpp: str) -> dict:
    return official_module(official_root, "sync_eval_mujoco.sonic").load_parameters(hpp)


def load_parameters(cfg) -> dict:
    """SONIC constants from `cfg.parameters_hpp`, parsed by the official `load_parameters` (copies; needs onnxruntime,
    which the official module imports)."""
    params = _parameters(str(cfg.path("official_root")), str(cfg.path("parameters_hpp")))
    return {k: v.copy() for k, v in params.items()}


def effort_limit(params: dict) -> np.ndarray:
    """Per-joint torque clip of the env's body PD (legacy: 4 * g1_action_scale * kps)."""
    return 4.0 * np.asarray(params["g1_action_scale"]) * np.asarray(params["kps"])
