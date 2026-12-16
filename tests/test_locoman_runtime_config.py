"""LocomanConfig: defaults, path resolution, validation messages, round trip; no env switches in the runtime."""

import re
from pathlib import Path

import pytest

from locomani import paths
from locomani.locoman.config import PATH_FIELDS, LocomanConfig

RUNTIME_FILES = (
    "config.py",
    "g1.py",
    "sonic.py",
    "planner.py",
    "env.py",
    "stub_scene.py",
    "judge.py",
    "snapshot.py",
    "monitor.py",
    "policy.py",
    "rollout.py",
    "manifest.py",
    "smoke.py",
)


def test_relative_paths_resolve_against_the_repo():
    cfg = LocomanConfig()
    assert cfg.path("official_root") == Path(paths.REPO) / "third_party/LocoMan"
    assert cfg.path("checkpoint") is None and cfg.path("mjb_cache") is None
    resolved = cfg.resolve_paths()
    for name in PATH_FIELDS:
        value = getattr(resolved, name)
        assert value == "" or Path(value).is_absolute(), name
    assert resolved.resolve_paths() == resolved


def test_absolute_paths_are_kept(tmp_path):
    cfg = LocomanConfig(data_root=str(tmp_path))
    assert cfg.path("data_root") == tmp_path


def test_unknown_path_field_is_refused():
    with pytest.raises(KeyError):
        LocomanConfig().path("onnx_threads")


def test_validate_names_missing_files(tmp_path):
    cfg = LocomanConfig(data_root=str(tmp_path / "nowhere"), sonic_dir=str(tmp_path / "no_sonic"))
    problems = cfg.problems(need_data=True, need_checkpoint=True)
    text = "\n".join(problems)
    assert "nowhere" in text and "no_sonic" in text and "checkpoint" in text
    with pytest.raises(FileNotFoundError, match="no_sonic"):
        cfg.validate()


def test_round_trip_and_overrides(tmp_path):
    cfg = LocomanConfig().with_overrides(["onnx_threads=3", "egl_device=1"])
    assert cfg.onnx_threads == 3 and cfg.egl_device == 1
    assert LocomanConfig.from_dict(cfg.to_dict()) == cfg
    path = tmp_path / "locoman.json"
    cfg.dump(path)
    assert LocomanConfig.load(path) == cfg


def test_runtime_reads_no_environment_switch():
    root = Path(__file__).resolve().parents[1] / "src/locomani/locoman"
    for name in RUNTIME_FILES:
        text = (root / name).read_text()
        assert not re.search(r"os\.environ\.get|os\.getenv|os\.environ\[[^\]]+\](?!\s*=)", text), name
