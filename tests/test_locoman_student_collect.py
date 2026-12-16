"""LocoMan MC collection (collect.py) and the failure-risk predictor's training (train_risk.py), with doubles."""

import json
import pickle
import shutil
import subprocess
from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from locomani.locoman import collect, manifest, train_risk
from locomani.locoman.risk import FailureRiskPredictor

TASK = manifest.PILOT_TASKS[0]


class FakeEnv:
    spec = {"max_steps_50hz": 100}
    step_50hz = 0

    def __init__(self):
        self.closed = False

    def get_zero_oracle_50hz_vec(self):
        return np.zeros(154, np.float32)

    def close(self):
        self.closed = True


class FakeMonitor:
    """Alerts from the 25th tick on."""

    def __init__(self):
        self.ticks = 0

    def update(self, env, judge):
        self.ticks += 1
        return {"alert": self.ticks >= 25, "reason": "tilt" if self.ticks >= 25 else None}


class FakeRun:
    """`run_student` double: segments of the carry's episode end at tick 40; MC wins only from before tick 15."""

    def __init__(self, stop, end=40, features=True):
        self.stop, self.end, self.features = stop, end, features
        self.calls = []

    def __call__(
        self,
        env,
        judge,
        policy,
        *,
        ep_seed,
        max_ticks=None,
        exec_steps=10,
        start=None,
        record=True,
        monitor=None,
        stream="student",
        hashes=False,
    ):
        self.calls.append(dict(ep_seed=ep_seed, start=start, record=record, stream=stream, max_ticks=max_ticks))
        assert judge is None
        if not isinstance(start, dict):  # an MC continuation from a snapshot
            assert not record and monitor is None and max_ticks is None
            return dict(stop="success" if start.tick < 15 else "timeout")
        assert record and max_ticks == exec_steps and start["queue"] == deque()
        t = start["tick"]
        row = dict(tick=np.int64(t), tick_frac=t / 100, stage=0, total_stages=2, phys_alert=False, phys_reason=None)
        if self.features:
            row.update(vis_tokens=np.zeros((32, 2048), np.float16), prop_hist=np.zeros((16, 154), np.float32))
            row.update(action_chunk=np.zeros((40, 66), np.float32))
        n = min(exec_steps, self.end - t)
        alert = None
        for k in range(n):
            if monitor.update(env, None)["alert"] and alert is None:
                alert = t + k + 1
        return dict(
            queries=[row],
            actions=[np.full(66, t + k, np.float32) for k in range(n)],
            hashes=[f"h{t + k + 1}" for k in range(n)] if hashes else [],
            stop="max_ticks" if t + n < self.end else self.stop,
            alert_tick=alert,
            alert_reason="tilt" if alert else None,
            carry=dict(start, tick=t + n, query_idx=start["query_idx"] + 1),
        )


def fake_snapshot(env, judge, history, queue, query_idx, tick):
    assert judge == "judge" and len(history) == 16
    return SimpleNamespace(tick=tick, query_idx=query_idx)  # like FullSnapshot, not a dict (a dict is a carry)


def run_episode(stop, **kwargs):
    run = FakeRun(stop)
    summary, samples = collect.collect_episode(
        FakeEnv(),
        "policy",
        dict(task_id=TASK, scene_idx=3, suite="nominal"),
        ep_seed=7,
        judge_factory=lambda env: "judge",
        monitor_factory=lambda env: FakeMonitor(),
        run=run,
        snapshot=fake_snapshot,
        **kwargs,
    )
    return summary, samples, run


def test_failed_episode_labels_spaced_records_and_the_last_before_the_alert(tmp_path):
    summary, samples, run = run_episode("timeout", mc_rollouts=3, mc_snapshots_per_fail=2)
    assert (summary["stop"], summary["ticks"], summary["alert_tick"], summary["policy_seed"]) == ("timeout", 40, 25, 7)
    assert [(s["tick"], s["wins"], s["trials"], s["y"]) for s in samples] == [
        (0, 3, 3, 0.0),
        (20, 0, 3, 1.0),
        (30, 0, 3, 1.0),
    ]
    # Records report the physical state before their query: the alert from tick 25 shows on the tick-30 record.
    assert [s["phys_alert"] for s in samples] == [False, False, True] and samples[2]["phys_reason"] == "tilt"
    segments, continuations = run.calls[:4], run.calls[4:]
    assert [c["start"]["tick"] for c in segments] == [0, 10, 20, 30]
    assert {c["start"]["stream_seed"] for c in segments} == {manifest.seed(7, 0)}
    assert [(c["start"].tick, c["stream"], c["ep_seed"]) for c in continuations[:3]] == [
        (0, "mc_0", 7),
        (0, "mc_1", 7),
        (0, "mc_2", 7),
    ]
    assert len(continuations) == 9
    assert samples[0]["tick_frac"] == 0.0 and samples[1]["tick_frac"] == 0.2
    assert samples[0]["vis_tokens"].dtype == torch.float16 and samples[0]["prop_hist"].dtype == torch.float16
    assert "snapshot" not in samples[0] and samples[0]["task_id"] == TASK
    path = tmp_path / "shard.pt"
    torch.save(samples, path)
    assert len(torch.load(path, weights_only=True)) == 3


def test_successful_episode_labels_interior_records():
    _, samples, _ = run_episode("success", mc_rollouts=2, mc_snapshots_per_success=2)
    assert [(s["tick"], s["y"]) for s in samples] == [(10, 0.0), (20, 1.0)]
    _, samples, _ = run_episode("success", mc_snapshots_per_success=0)
    assert samples == []


def test_on_policy_episode_concatenates_segments():
    episode = collect.on_policy_episode(
        FakeEnv(),
        "judge",
        "policy",
        ep_seed=7,
        monitor=FakeMonitor(),
        hashes=True,
        run=FakeRun("timeout", end=35),
        snapshot=fake_snapshot,
    )
    assert [r["snapshot"].tick for r in episode["records"]] == [0, 10, 20, 30]
    assert len(episode["actions"]) == 35 and episode["actions"][34][0] == 34
    assert episode["hashes"][0] == "h1" and episode["hashes"][-1] == "h35" and episode["ticks"] == 35
    with pytest.raises(ValueError, match="vis_tokens"):
        collect.on_policy_episode(
            FakeEnv(),
            "judge",
            "policy",
            ep_seed=7,
            monitor=FakeMonitor(),
            run=FakeRun("timeout", features=False),
            snapshot=fake_snapshot,
        )


def test_index_helpers():
    records = [dict(tick=t) for t in range(0, 100, 10)]
    assert collect.mc_indices(records, 4, None) == [0, 3, 6, 9]
    assert collect.mc_indices(records, 2, 45) == [0, 4, 9]
    assert collect.mc_indices(records, 2, 0) == [0, 9]
    assert collect.success_indices(records, 2) == [3, 6]
    assert collect.success_indices(records[:1], 2) == []


def test_collect_jobs_use_the_train_raw_scenes():
    jobs = collect.collect_jobs(manifest.PILOT_TASKS, 2)
    assert len(jobs) == 3 * 2 * 2
    assert {j["split"] for j in jobs} == {"train_raw"}
    assert [j["scene_idx"] for j in jobs[:4]] == [1, 1, 2, 2]  # BC1's train_raw scene 0 is excluded
    nominal, perturbed = jobs[0], jobs[3]
    assert (nominal["suite"], nominal["stance_offset"]) == ("nominal", [0.0, 0.0, 0.0])
    assert (perturbed["scene_idx"], perturbed["suite"]) == (2, "perturbed")
    assert perturbed["stance_offset"] == list(manifest.stance_perturbation(2))
    assert len(collect.collect_jobs([TASK], 1000)) == 2 * len(manifest.scenes(TASK, "train_raw"))


def test_run_shard_resumes_and_drops_uncommitted_samples(tmp_path):
    jobs = [dict(task_id=TASK, scene_idx=i, suite="nominal") for i in range(3)]
    envs = []

    def open_env(job):
        envs.append(FakeEnv())
        return envs[-1]

    def fake_collect(env, policy, job, export_dir):
        assert export_dir == tmp_path / "base_successes"
        return dict(job, stop="timeout"), [dict(job, tick=0, y=1.0)]

    collect.run_shard(jobs[:2], tmp_path, "shard_00", open_env=open_env, policy=None, collect=fake_collect, log=str)
    assert all(e.closed for e in envs) and len(envs) == 2
    shard = tmp_path / "mc_shards/shard_00.pt"
    # A crash after saving samples but before the summary log leaves samples of an uncommitted episode.
    torch.save(torch.load(shard, weights_only=True) + [dict(jobs[2], tick=5, y=0.0)], shard)
    summaries, samples = collect.run_shard(
        jobs, tmp_path, "shard_00", open_env=open_env, policy=None, collect=fake_collect, log=str
    )
    assert len(envs) == 3
    assert [s["scene_idx"] for s in summaries] == [0, 1, 2] and all(s["mc_samples"] == 1 for s in summaries)
    assert [(s["scene_idx"], s["tick"]) for s in samples] == [(0, 0), (1, 0), (2, 0)]
    log = (tmp_path / "rollout_shards/shard_00.jsonl").read_text().splitlines()
    assert [json.loads(line)["scene_idx"] for line in log] == [0, 1, 2]


def test_collect_cli_rejects_bad_arguments(tmp_path):
    with pytest.raises(SystemExit):
        collect.main(["collect", "--out-dir", str(tmp_path), "--suites", "nominal,windy"])
    with pytest.raises(SystemExit):
        collect.main(["collect", "--out-dir", str(tmp_path), "--shard", "4/4"])


def test_build_base_from_exported_successes(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        pytest.skip("ffmpeg/ffprobe not installed")
    float_columns = (
        "observation.cpp_rotation_offset",
        "observation.init_base_quat",
        "observation.state",
        "observation.eef_state",
        "observation.root_orientation",
        "observation.projected_gravity",
        "action.motion_token",
        "action.left_hand_close",
        "action.right_hand_close",
    )
    base = tmp_path / "base"
    (base / "meta").mkdir(parents=True)
    info = dict(
        chunks_size=1000,
        data_path="data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        video_path="videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
    )
    (base / "meta/info.json").write_text(json.dumps(info))
    example = dict(episode_index=0, task_id=TASK, tasks=["lift"], category="Bimanual-Coordination", length=1)
    (base / "meta/episodes.jsonl").write_text(json.dumps(dict(example, camera_downward_pitch_deg=30)) + "\n")
    (base / "meta/tasks.jsonl").write_text('{"task_index": 5, "task": "lift"}\n')
    for name in ("modality.json", "stats.json"):
        (base / "meta" / name).write_text("{}")
    schema = pa.schema(
        [(k, pa.list_(pa.float32())) for k in float_columns]
        + [("timestamp", pa.float32())]
        + [(k, pa.int64()) for k in ("frame_index", "episode_index", "index", "task_index")]
    )
    (base / "data/chunk-000").mkdir(parents=True)
    pq.write_table(schema.empty_table(), base / "data/chunk-000/episode_000000.parquet")
    source = tmp_path / "base_successes"
    source.mkdir()
    n = 3
    stem = source / f"{TASK.replace('/', '_')}_s02_nominal"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=64x64:r=50", "-frames:v", str(n)]
        + [str(stem.with_suffix(".mp4"))],
        check=True,
    )
    columns = {k: [np.zeros(2, np.float32)] * n for k in float_columns}
    summary = dict(task_id=TASK, scene_idx=2, suite="nominal", verified=True, columns=columns)
    stem.with_suffix(".pkl").write_bytes(pickle.dumps(summary))
    out = tmp_path / "onpolicy_base"
    episodes = collect.main(
        ["build-base", "--out-dir", str(tmp_path), "--base-dir", str(base)]
        + ["--out-base-dir", str(out), "--tasks", TASK]
    )
    assert episodes is None
    rows = [json.loads(line) for line in (out / "meta/episodes.jsonl").read_text().splitlines()]
    assert [(r["task_id"], r["scene_idx"], r["length"]) for r in rows] == [(TASK, 2, n)]
    table = pq.read_table(out / "data/chunk-000/episode_000000.parquet").to_pydict()
    assert table["task_index"] == [5] * n and table["index"] == [0, 1, 2]
    assert json.loads((out / "meta/info.json").read_text())["total_frames"] == n


# --- train_risk -------------------------------------------------------------------------------------------------------


def risk_rows(task=TASK, episodes=10):
    torch.manual_seed(0)
    return [
        dict(
            task_id=task,
            scene_idx=i,
            suite="nominal",
            tick=t,
            stage=0,
            total_stages=1,
            tick_frac=t / 20,
            vis_tokens=torch.randn(32, 2048).half(),
            prop_hist=torch.randn(16, 154).half(),
            action_chunk=torch.randn(40, 66).half(),
            y=t / 10,
        )
        for i in range(episodes)
        for t in (0, 10)
    ]


def test_auroc_and_grouped_split():
    assert train_risk.auroc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == 0.75
    assert train_risk.auroc([0, 1], [0.3, 0.3]) == 0.5
    assert train_risk.auroc([1, 1], [0.2, 0.4]) is None
    train, val = train_risk.split_episodes(risk_rows())
    assert (len(train), len(val)) == (16, 4)
    assert set(map(collect.job_key, train)).isdisjoint(map(collect.job_key, val))
    with pytest.raises(ValueError, match="two episodes"):
        train_risk.split_episodes(risk_rows(episodes=1))


def test_train_risk_cli(tmp_path, capsys):
    mc = tmp_path / "mc_shards"
    mc.mkdir()
    torch.save(risk_rows() + risk_rows(task="Lower-Body-Control/task1", episodes=2), mc / "shard_00.pt")
    out = tmp_path / "risk"
    train_risk.main(["--mc-dir", str(mc), "--out-dir", str(out), "--epochs", "2", "--tasks", TASK])
    metrics = json.loads((out / "risk_metrics.json").read_text())
    assert metrics["train_samples"] + metrics["val_samples"] == 20
    assert metrics["best"]["val_bce"] == min(r["val_bce"] for r in metrics["epochs"])
    assert 0 <= metrics["best"]["ece"] <= 1
    FailureRiskPredictor().load_state_dict(torch.load(out / "risk_best.pt", weights_only=True))
    with pytest.raises(SystemExit):
        train_risk.main(["--mc-dir", str(mc), "--out-dir", str(out), "--tasks", "Upper-Body-Manipulation/task3"])
