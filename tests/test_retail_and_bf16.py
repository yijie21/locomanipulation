"""Offline Retail task and checkpoint export contracts."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from extract_priv_human_demos import hindsight_goal
from priv_features import RETAIL_TASKS, compute_priv_obs80
from train_gr00t_sonic import export_bf16_checkpoint

from locomani.bench.humanoiddojo.config import TASKS, check_task_id
from locomani.bench.humanoiddojo.env import HumanoidDojoEnv


@pytest.mark.parametrize(
    "task,internal,box,target,prompt",
    [
        (
            "R03",
            "R01",
            "R09",
            "R08",
            "Pick up the boxed product from the counter, place it inside the nearby shopping basket, and release it.",
        ),
        (
            "R04",
            "R02",
            "R21",
            "R13",
            "Pick up the bottled drink from the shelf, place it inside the nearby shopping basket, and release it.",
        ),
        (
            "R05",
            "R04",
            "R20",
            "retail_c252",
            "Pick up the designated boxed product from the shelf near the checkout counter, "
            "place it stably on the checkout counter, and release it.",
        ),
    ],
)
def test_retail_registry(task, internal, box, target, prompt):
    spec = TASKS[check_task_id(task)]
    assert spec["internal_task"] == internal
    assert spec["scene"] == "retail"
    assert spec["box_body"] == box
    assert spec["target_body"] == target
    assert spec["prompt"] == prompt


def test_basket_floor():
    info = {"target_region": [[0, 0, 0], [2, 4, 1]], "basket_floor_z_m": 0.82}
    scorer = SimpleNamespace(last={"terminal_evidence": {"R01-03": info}})
    env = SimpleNamespace(
        spec=TASKS["R03"],
        stage_observer=SimpleNamespace(scorer=scorer),
        view=SimpleNamespace(target=lambda: {"half_extent": [0.1, 0.1, 0.05]}),
    )
    goal = HumanoidDojoEnv.task_goal_pose(env)
    assert goal["surface_z"] == 0.82
    np.testing.assert_allclose(goal["pos"], [1, 2, 0.87])


def test_retail_obs():
    v = np.zeros(3)
    for i, task in enumerate(RETAIL_TASKS):
        obs = compute_priv_obs80(np.zeros(46), v, 0, v, v, v, v, 0, 0, v, v, task, v, 0)
        assert obs.shape == (80,)
        assert obs.dtype == np.float32
        np.testing.assert_array_equal(obs[75:78], np.eye(3)[i])


def test_tilted_deposit():
    args = (False, 0.05, 0.3, False, {"surface_z": 0.8}, np.array([1, 2, 0.8]), 0.6, 0.05)
    assert hindsight_goal(*args, min_lift=0.04, min_dist=0.25) is None
    pos, surface = hindsight_goal(*args, min_lift=0.04, min_dist=0.25, require_upright=False)
    np.testing.assert_allclose(pos, [1, 2, 0.85])
    assert surface == 0.8


def test_bf16_export(tmp_path):
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    src, dst = tmp_path / "source", tmp_path / "backup"
    (src / "experiment_cfg").mkdir(parents=True)
    (src / "experiment_cfg/config.yaml").write_text("steps: 5")
    (src / "config.json").write_text("{}")
    weights = torch.tensor([1.25, 3.14], dtype=torch.float32)
    ids = torch.tensor([42], dtype=torch.int64)
    bias = torch.tensor([0.25], dtype=torch.bfloat16)
    metadata = {"format": "pt", "step": "5"}
    save_file({"weights": weights}, src / "a.safetensors", metadata=metadata)
    save_file({"ids": ids, "bias": bias}, src / "b.safetensors")
    index = "model.safetensors.index.json"
    mapping = {"weights": "a.safetensors", "ids": "b.safetensors", "bias": "b.safetensors"}
    (src / index).write_text(json.dumps({"metadata": {"total_size": 18}, "weight_map": mapping}))

    export_bf16_checkpoint(src, dst)

    with safe_open(dst / "a.safetensors", framework="pt") as shard:
        assert shard.metadata() == metadata
        torch.testing.assert_close(shard.get_tensor("weights"), weights.bfloat16())
    other = load_file(dst / "b.safetensors")
    torch.testing.assert_close(other["ids"], ids)
    torch.testing.assert_close(other["bias"], bias)
    assert json.loads((dst / index).read_text()) == {"metadata": {"total_size": 14}, "weight_map": mapping}
    assert (dst / "config.json").read_text() == "{}"
    assert (dst / "experiment_cfg/config.yaml").read_text() == "steps: 5"
    torch.testing.assert_close(load_file(src / "a.safetensors")["weights"], weights)
