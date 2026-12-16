"""The LocoMan bed's harvest (correction data from an accepted package): its jobs, the per-tick controller ids, and the
CLI's refusals before a simulator starts. The full path (find_root, takeover, verified replay with the ego camera) needs
onnxruntime and EGL; it is the stub smoke in docs/locoman.md."""

import numpy as np
import pytest

from locomani.bench.locoman import episodes as EP
from locomani.bench.locoman import harvest as HV
from locomani.bench.locoman import pools
from locomani.bench.locoman.__main__ import main


def test_jobs_cover_every_scene_and_rep_once_and_shard_cleanly():
    full = HV.jobs("bc1", "train_raw", 2)
    keys = [(j["scene_idx"], j["rep"]) for j in full]
    assert len(keys) == len(set(keys)) == 2 * len({k[0] for k in keys})
    shards = [HV.jobs("bc1", "train_raw", 2, (i, 3)) for i in range(3)]
    assert sorted((j["scene_idx"], j["rep"]) for s in shards for j in s) == sorted(keys)
    assert HV.jobs("bc1", "train_raw", 2) == full  # deterministic


def test_harvest_seeds_are_not_pool_seeds():
    seeds = {j["ep_seed"] for j in HV.jobs("bc1", "train_raw", 3)}
    pool_seeds = {pools.candidate("bc1", letter, "train_raw", i)["ep_seed"] for letter in "PAS" for i in range(60)}
    assert not seeds & pool_seeds


def test_the_official_evaluation_scenes_are_refused():
    with pytest.raises(EP.EpisodeRefused):
        HV.jobs("bc1", "eval_official", 1)


def test_controller_ids_follow_the_segments():
    ids = HV.controller_ids([(0, 0, 50), (4, 50, 60), (1, 60, 70), (2, 70, 80), (0, 80, 90)], 90)
    assert ids.dtype == np.int32 and ids.tolist() == [0] * 50 + [4] * 10 + [1] * 10 + [2] * 10 + [0] * 10
    with pytest.raises(ValueError, match="uncovered"):
        HV.controller_ids([(0, 0, 50), (1, 60, 90)], 90)


def test_cli_refuses_before_a_simulator(tmp_path, capsys):
    base = ["harvest", "stub_lift", "--out", str(tmp_path / "h"), "--set", "stub=true"]
    assert main([*base, "--skills", str(tmp_path)]) == 2  # no render: the video cannot be recorded
    assert "render=true" in capsys.readouterr().err
    assert main([*base, "--set", "render=true"]) == 2  # no --skills
    assert main([*base, "--skills", str(tmp_path), "--set", "render=true", "--shard", "3/2"]) == 2
    assert main([*base, "--skills", str(tmp_path / "missing"), "--set", "render=true"]) == 2  # does not load
    assert not (tmp_path / "h").exists()
