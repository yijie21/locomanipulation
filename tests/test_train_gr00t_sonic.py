import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import av
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import train_gr00t_sonic as launcher

COSMOS = "/models/nvidia/Cosmos-Reason2-2B"


def test_dataset_specs():
    parse = launcher.parse_dataset_spec
    assert parse("human data:0.25") == ("human data", 0.25)
    assert parse("data:recovery") == ("data:recovery", 1.0)
    assert parse("I05") == ("I05", 1.0)
    for ratio in ("0", "-1", "nan", "inf"):
        with pytest.raises(ValueError):
            parse(f"I05:{ratio}")


@pytest.fixture
def source(tmp_path):
    src = tmp_path / "source"
    (src / "experiment_cfg").mkdir(parents=True)
    (src / "experiment_cfg/conf.yaml").write_text("seed: 42")
    (src / "config.json").write_text('{"model_name":"old","x":1}')
    (src / "model.safetensors").touch()
    (src / "statistics.json").write_text("{}")
    return src


def test_stage(source, tmp_path):
    stage = tmp_path / "stage"
    with pytest.raises(ValueError):
        launcher.prepare_staged_checkpoint(source, stage, "/unknown")
    assert launcher.prepare_staged_checkpoint(source, stage, COSMOS) == stage
    weights = stage / "model.safetensors"
    assert weights.is_symlink() and weights.samefile(source / weights.name)
    assert (stage / "statistics.json").read_text() == "{}"
    assert (stage / "experiment_cfg/conf.yaml").read_text() == "seed: 42"
    assert json.loads((stage / "config.json").read_text()) == {"model_name": COSMOS, "action_horizon": 40, "x": 1}
    assert json.loads((source / "config.json").read_text())["model_name"] == "old"


def test_pyav(tmp_path):
    path = str(tmp_path / "tiny.mp4")
    with av.open(path, "w") as video:
        stream = video.add_stream("libx264", rate=50)
        stream.codec_context.width = stream.codec_context.height = 32
        for i in range(6):
            frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), i * 40, np.uint8), format="rgb24")
            video.mux(stream.encode(frame))
        video.mux(stream.encode())
    frames, pts = launcher.pyav_get_all_frames(path)
    assert frames.shape == (6, 32, 32, 3) and frames.dtype == np.uint8
    assert pts.dtype == np.float64
    np.testing.assert_allclose(pts, np.arange(6) / 50)
    assert np.all(np.diff(frames.mean(axis=(1, 2, 3))) > 0)
    indices = [5, 0, 2, 2]
    np.testing.assert_array_equal(launcher.pyav_get_frames_by_indices(path, indices), frames[indices])
    np.testing.assert_array_equal(launcher.pyav_get_frames_by_timestamps(path, pts[indices] + 1e-7), frames[indices])
    for invalid in (-1, 6):
        with pytest.raises(IndexError):
            launcher.pyav_get_frames_by_indices(path, [invalid])
    with pytest.raises(ValueError):
        launcher.pyav_get_frames_by_timestamps(path, [0.02021])


def test_decoder_selection(monkeypatch):
    utils = NS()
    monkeypatch.setitem(sys.modules, "gr00t.utils", NS(video_utils=utils))
    monkeypatch.setitem(sys.modules, "torchcodec.decoders", NS(VideoDecoder=object))
    assert not launcher.install_pyav_fallback_if_needed()
    assert not vars(utils)
    monkeypatch.setitem(sys.modules, "torchcodec.decoders", None)
    assert launcher.install_pyav_fallback_if_needed()
    assert utils.get_frames_by_indices is launcher.pyav_get_frames_by_indices
    assert utils.get_frames_by_timestamps is launcher.pyav_get_frames_by_timestamps
    assert utils.get_all_frames is launcher.pyav_get_all_frames


@pytest.mark.parametrize("tune", [False, True])
def test_launch(source, tmp_path, monkeypatch, tune):
    out, backup = tmp_path / "out", tmp_path / "backup"
    argv = ["train", "--src-ckpt", str(source), "--cosmos-path", COSMOS, "--output-dir", str(out)]
    argv.extend(["--datasets", "I05", "recovery:2", "--backup-dir", str(backup)])
    if tune:
        argv.extend(["--tune-vlm", "--no-use-ddp"])
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(launcher.os, "environ", {"WORLD_SIZE": "8"})
    monkeypatch.setattr(launcher, "install_pyav_fallback_if_needed", lambda: False)
    cfg = NS(data=NS(), model=NS(), training=NS())

    qwen = NS(from_pretrained=None, _from_config=lambda config, **kwargs: config)
    loader = NS(from_pretrained=lambda path, local_files_only: (path, local_files_only))

    def run(config):
        assert qwen.from_pretrained(config.model.model_name) == (COSMOS, True)
        assert (out / "_start_ckpt/.ready").exists()
        assert config.training.num_gpus == 8 and config.training.use_ddp != tune
        assert config.model.tune_visual == config.training.gradient_checkpointing == tune
        for step in (9, 10):
            (out / f"checkpoint-{step}").mkdir()
        (out / "checkpoint-10/model.safetensors").touch()
        (out / "processor").mkdir()

    modules = {
        "torch": NS(float32="fp32", cuda=NS(max_memory_allocated=lambda rank: 123)),
        "transformers": NS(Qwen3VLConfig=loader, Qwen3VLForConditionalGeneration=qwen),
        "gr00t.configs.base_config": NS(get_default_config=lambda: NS(load_dict=lambda data: cfg)),
        "gr00t.configs.data.embodiment_configs": NS(MODALITY_CONFIGS={"unitree_g1_sonic": {}}),
        "gr00t.experiment": NS(experiment=NS(run=run, TrainingArguments=lambda **kw: kw)),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    launcher.main()
    summary = json.loads((out / "run_summary.json").read_text())
    assert summary["steps"] == 10 and summary["datasets"][1]["mix_ratio"] == 2
    assert (backup / "model.safetensors").exists() and (backup / "processor").is_dir()
