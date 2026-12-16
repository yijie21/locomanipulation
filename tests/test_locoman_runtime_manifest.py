"""Task table, pilot / retention sets, scenes, seeds and evaluation jobs (legacy formulas)."""

import hashlib
import json

import pytest

from locomani.locoman import manifest


def legacy_seed(*parts):
    return int(hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:8], 16) % (2**31)


def test_thirty_six_tasks_in_sorted_order():
    tasks = manifest.tasks()
    assert len(tasks) == 36 == len(manifest.ALL_TASKS)
    assert [t["task_id"] for t in tasks] == sorted(t["task_id"] for t in tasks)
    assert [t["index"] for t in tasks] == list(range(36))
    assert {t["pitch_deg"] for t in tasks} <= {30, 40, 50}
    assert all(t["prompt"] for t in tasks)


def test_pilot_and_retention_sets():
    assert manifest.PILOT_TASKS == (
        "Bimanual-Coordination/task1",
        "Bimanual-Coordination/task3",
        "Bimanual-Coordination/task6",
    )
    assert manifest.RETENTION_CHECK_TASKS == (
        "Bimanual-Coordination/task4",
        "Bimanual-Coordination/task5",
        "Lower-Body-Control/task1",
        "Postural-Adaptation/task4",
        "Upper-Body-Manipulation/task3",
    )
    assert not set(manifest.PILOT_TASKS) & set(manifest.RETENTION_CHECK_TASKS)
    assert set(manifest.PILOT_TASKS + manifest.RETENTION_CHECK_TASKS) <= set(manifest.ALL_TASKS)


def test_seed_matches_the_legacy_formula():
    for parts in [("phase2", "Bimanual-Coordination/task1", 3, "nominal"), (7, "student", 0), ()]:
        assert manifest.seed(*parts) == legacy_seed(*parts)
    assert manifest.seed("eval_official_70k", "Bimanual-Coordination/task1", 0, "nominal", 0) == legacy_seed(
        "eval_official_70k", "Bimanual-Coordination/task1", 0, "nominal", 0
    )


def test_task_spec_uses_the_dataset_deadline():
    tid = "Bimanual-Coordination/task6"
    spec = manifest.task_spec(tid, {tid: 37.5})
    assert spec["max_steps_50hz"] == 1875 and spec["timeout_s"] == 37.5
    assert spec["task_index"] == manifest.ALL_TASKS.index(tid)
    assert spec["category"] == "Bimanual-Coordination"
    with pytest.raises(KeyError):
        manifest.task_spec("Nope/task1", {})


def test_missing_timeouts_name_the_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="eval_timeouts.json"):
        manifest.load_timeouts(tmp_path)


def test_scenes_per_split():
    tid = "Bimanual-Coordination/task1"
    assert manifest.scenes(tid, "eval_official") == list(range(20))
    raw = manifest.scenes(tid, "train_raw")
    assert raw == list(range(1, len(manifest.disjoint_scenes(tid)))) and len(raw) == 39  # scene 0 is excluded
    for other in ("Bimanual-Coordination/task3", "Bimanual-Coordination/task6"):
        assert manifest.scenes(other, "train_raw") == list(range(len(manifest.disjoint_scenes(other))))
    entry = manifest.disjoint_scenes(tid)[0]
    assert entry["xml_rel_to_data"].endswith(".xml") and len(entry["init_qpos"]) > 7
    assert manifest.scenes("Stub/stand", "stub") == [0]
    with pytest.raises(ValueError):
        manifest.scenes(tid, "test")


def test_excluded_train_raw_scenes_name_real_entries():
    tid = "Bimanual-Coordination/task1"
    assert "top board" in manifest.excluded_train_raw(tid, 0)
    assert manifest.excluded_train_raw(tid, 40) == manifest.excluded_train_raw(tid, 0)  # the env's modulo rule
    assert manifest.excluded_train_raw(tid, 1) is None
    assert manifest.excluded_train_raw("Bimanual-Coordination/task6", 0) is None
    for task, folders in manifest.EXCLUDED_TRAIN_RAW.items():  # every listed folder is a scene of its task
        entries = manifest.disjoint_scenes(task)
        for folder in folders:
            hits = [i for i, e in enumerate(entries) if folder in e["xml_rel_to_data"].split("/")]
            assert len(hits) == 1 and hits[0] not in manifest.scenes(task, "train_raw")


def test_stance_perturbation_is_the_legacy_one():
    import numpy as np

    rng = np.random.default_rng(20261209 + 3 * 97)
    want = (
        float(rng.choice([-0.15, -0.12, 0.09, -0.14])),
        float(rng.uniform(-0.14, 0.14)),
        float(rng.uniform(-16, 16)),
    )
    assert manifest.stance_perturbation(3) == want
    rng = np.random.default_rng(20261209 + 3 * 97 + 2 * 7919)
    want = (float(rng.uniform(-0.16, 0.10)), float(rng.uniform(-0.15, 0.15)), float(rng.uniform(-17, 17)))
    assert manifest.stance_perturbation(3, pert_seed=2) == want


def test_eval_jobs_layout_and_seeds():
    tid = "Bimanual-Coordination/task2"
    jobs = manifest.eval_jobs([tid], seeds_per_scene=2)
    assert len(jobs) == 60
    rep0 = [j for j in jobs if j["rep"] == 0]
    assert [(j["scene_idx"], j["suite"]) for j in rep0] == [(s, "nominal") for s in range(20)] + [
        (s, "perturbed") for s in range(10)
    ]
    for j in rep0:
        assert j["policy_seed"] == legacy_seed("eval_official_70k", tid, j["scene_idx"], j["suite"], 0)
        assert j["split"] == "eval_official"
        zero = all(x == 0.0 for x in j["stance_offset"])
        assert zero == (j["suite"] == "nominal")
    assert len({j["policy_seed"] for j in jobs}) == 60
    assert len({manifest.job_key(j) for j in jobs}) == 60
    with pytest.raises(ValueError):
        manifest.eval_jobs([tid], seeds_per_scene=0)
