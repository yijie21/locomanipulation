"""The 36 LocoMan tasks, the pilot and retention sets, scenes per split, seeds and evaluation jobs.

The task table (`data/task_index_map_36tasks.json`) and the train_raw scene list (`data/train_disjoint_scenes_36tasks.json`)
are the legacy `code_v5_36tasks` files, unchanged; `scenes` skips the train_raw scenes the official checker cannot
judge (`EXCLUDED_TRAIN_RAW`). Task indices 0..35 are the sorted order of the task ids (the
legacy env's `task_index`); `native_lerobot_task_index` is the dataset's `tasks.jsonl` index. Per-task deadlines
come from the dataset (`<data_root>/eval_tasks_six_categories/eval_timeouts.json`, variant `sonic_1_1`).

Evaluation layout (legacy 70k baseline): per task the 20 nominal scenes plus 10 perturbed (OOD) ones, scene 0..9 with
a deterministic stance offset. `eval_jobs` repeats that layout `seeds_per_scene` times; repetition 0 keeps the
legacy policy seed, so it pairs with the cluster's 70k run.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent / "data"
TASK_MAP_PATH = DATA_DIR / "task_index_map_36tasks.json"
DISJOINT_PATH = DATA_DIR / "train_disjoint_scenes_36tasks.json"
TIMEOUTS_REL = Path("eval_tasks_six_categories") / "eval_timeouts.json"
TIMEOUT_VARIANT = "sonic_1_1"

# 2026-12-16: the co-evolution tasks are BC1, BC3, BC6 (BC3 replaced BC2 and left the retention set)
PILOT_TASKS = ("Bimanual-Coordination/task1", "Bimanual-Coordination/task3", "Bimanual-Coordination/task6")
RETENTION_CHECK_TASKS = (
    "Bimanual-Coordination/task4",
    "Bimanual-Coordination/task5",
    "Lower-Body-Control/task1",
    "Postural-Adaptation/task4",
    "Upper-Body-Manipulation/task3",
)
SPLITS = ("eval_official", "train_raw", "stub")
NOMINAL_SCENES = 20
PERTURBED_SCENES = 10
EVAL_SEED_TAG = "eval_official_70k"


def seed(*parts) -> int:
    """A 31-bit seed from JSON-encodable parts (legacy `manifest.seed`, `det_seed`)."""
    return int(hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:8], 16) % (2**31)


@lru_cache(maxsize=1)
def task_map() -> dict[str, dict]:
    return json.loads(TASK_MAP_PATH.read_text())


@lru_cache(maxsize=1)
def _disjoint() -> dict[str, list[dict]]:
    return json.loads(DISJOINT_PATH.read_text())


def disjoint_scenes(task_id: str) -> list[dict]:
    """The train_raw scene entries of one task (xml path relative to the data root, initial qpos)."""
    return _disjoint()[task_id]


# train_raw scenes the official checker cannot judge, by recording folder: `scenes` skips them (the other indices keep
# their legacy numbers) and `LocomanEnv` refuses them. Found 2026-12-16 by building the checker on every pilot scene.
EXCLUDED_TRAIN_RAW: dict[str, dict[str, str]] = {
    "Bimanual-Coordination/task1": {
        "20260626_153539_g1_sim": "an older hand truck without the top board (geom "
        "comasset_hand_truck_f8gm_hand_truck_top_board_collision) the official checker places the box on",
    },
}


def excluded_train_raw(task_id: str, scene_idx: int) -> str | None:
    """Why train_raw scene `scene_idx` of the task cannot be used (the env's index rule, modulo the list), else None."""
    excluded = EXCLUDED_TRAIN_RAW.get(task_id)
    if not excluded:
        return None
    entries = disjoint_scenes(task_id)
    parts = Path(entries[int(scene_idx) % len(entries)]["xml_rel_to_data"]).parts
    return next((why for folder, why in excluded.items() if folder in parts), None)


ALL_TASKS: tuple[str, ...] = tuple(sorted(task_map()))


def tasks() -> list[dict]:
    """The 36 tasks: id, index (0..35), prompt and camera pitch (deg)."""
    return [
        {"task_id": t, "index": i, "prompt": task_map()[t]["prompt"], "pitch_deg": int(task_map()[t]["pitch_deg"])}
        for i, t in enumerate(ALL_TASKS)
    ]


def load_timeouts(data_root) -> dict[str, float]:
    path = Path(data_root) / TIMEOUTS_REL
    if not path.is_file():
        raise FileNotFoundError(f"task deadlines not found: {path} (download the LocoMan dataset into data_root)")
    return {k: float(v) for k, v in json.loads(path.read_text())[TIMEOUT_VARIANT].items()}


def task_spec(task_id: str, timeouts: dict[str, float]) -> dict:
    """The legacy env's per-task spec (`THIRTY_SIX_SPECS[task_id]`)."""
    if task_id not in task_map():
        raise KeyError(f"unknown LocoMan task {task_id!r}")
    tm = task_map()[task_id]
    timeout = float(timeouts[task_id])
    return {
        "task_index": ALL_TASKS.index(task_id),
        "native_lerobot_task_index": int(tm["task_index"]),
        "category": task_id.split("/")[0],
        "prompt": str(tm["prompt"]),
        "pitch_deg": int(tm["pitch_deg"]),
        "timeout_s": timeout,
        "max_steps_50hz": int(round(timeout * 50.0)),
    }


def scenes(task_id: str, split: str) -> list[int]:
    """Scene indices of a task in a split: eval_official 0..19, train_raw one per usable disjoint entry, stub [0]."""
    if split == "eval_official":
        if task_id not in task_map():
            raise KeyError(f"unknown LocoMan task {task_id!r}")
        return list(range(NOMINAL_SCENES))
    if split == "train_raw":
        return [i for i in range(len(disjoint_scenes(task_id))) if excluded_train_raw(task_id, i) is None]
    if split == "stub":
        return [0]
    raise ValueError(f"split must be one of {SPLITS}, got {split!r}")


def stance_perturbation(scene_idx: int, pert_seed: int = 0, pert_scale: float = 1.0) -> tuple[float, float, float]:
    """(dx m, dy m, dyaw deg) for a perturbed scene (legacy `deterministic_stance_perturbation`)."""
    if pert_seed == 0 and abs(pert_scale - 1.0) < 1e-6:
        rng = np.random.default_rng(20261209 + scene_idx * 97)
        dx = float(rng.choice([-0.15, -0.12, 0.09, -0.14]))
        dy = float(rng.uniform(-0.14, 0.14))
        dyaw = float(rng.uniform(-16.0, 16.0))
        return dx, dy, dyaw
    rng = np.random.default_rng(20261209 + scene_idx * 97 + pert_seed * 7919)
    dx = float(rng.uniform(-0.16, 0.10) * pert_scale)
    dy = float(rng.uniform(-0.15, 0.15) * pert_scale)
    dyaw = float(rng.uniform(-17.0, 17.0) * pert_scale)
    return dx, dy, dyaw


def job_key(job: dict) -> tuple:
    return job["task_id"], job["scene_idx"], job["suite"], job.get("rep", 0)


def policy_seed(task_id: str, scene_idx: int, suite: str, rep: int = 0) -> int:
    """Repetition 0: the legacy 70k seed. Later repetitions add `rep` to the hashed parts."""
    parts = (EVAL_SEED_TAG, task_id, scene_idx, suite, 0)
    return seed(*parts) if rep == 0 else seed(*parts, rep)


def eval_jobs(task_ids, seeds_per_scene: int = 2) -> list[dict]:
    """eval_official jobs: per task and repetition, 20 nominal scenes then 10 perturbed (scenes 0..9)."""
    if seeds_per_scene < 1:
        raise ValueError("seeds_per_scene must be >= 1")
    jobs = []
    for tid in task_ids:
        if tid not in task_map():
            raise KeyError(f"unknown LocoMan task {tid!r}")
        for rep in range(seeds_per_scene):
            layout = [(s, "nominal") for s in range(NOMINAL_SCENES)]
            layout += [(s, "perturbed") for s in range(PERTURBED_SCENES)]
            for scene, suite in layout:
                offset = stance_perturbation(scene) if suite == "perturbed" else (0.0, 0.0, 0.0)
                jobs.append(
                    {
                        "task_id": tid,
                        "category": tid.split("/")[0],
                        "split": "eval_official",
                        "scene_idx": scene,
                        "suite": suite,
                        "rep": rep,
                        "pert_seed": 0,
                        "stance_offset": [round(float(x), 6) for x in offset],
                        "policy_seed": policy_seed(tid, scene, suite, rep),
                    }
                )
    return jobs
