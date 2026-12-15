from copy import copy
import json
import pickle
from unittest.mock import MagicMock, patch
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import mujoco as mj
import numpy as np
import torch
from torch import nn

from .collect_base_and_mc import collect_episode, mc_indices
from .manifest import job_key, TARGET_TASKS
from .physical_monitor import PhysicalMonitor, has_valid_progress
from .risk_predictor import (FailureMonitor, FailureRiskPredictor, pool_visual_tokens,
                             summarize_action_chunk)
from .train_risk_predictor import auroc, split_episodes


class Env:
    def __init__(self, free=True):
        obj = '<body name="box" pos="0 0 .7"><freejoint/><geom size=".04"/></body>' if free else ""
        self.mjModel = mj.MjModel.from_xml_string(f"""<mujoco><worldbody>
            <body name="pelvis" pos="0 0 .8"/>
            <body name="left" pos=".1 0 .8"/>
            <body name="right" pos="-.1 0 .8"/>{obj}
            </worldbody></mujoco>""")
        self.mjData = mj.MjData(self.mjModel)
        self._pelvis_id, self._lw_id, self._rw_id = 1, 2, 3
        self.spec = {"max_steps_50hz": 31}
        self.sonic_ctrl = SimpleNamespace(_last_action=np.zeros(1), _frame_index=0, _control_tick_count=0,
                                          _last_inference_index=0, _cached_motor_command=None)
        self.reset()

    def reset(self, **kwargs):
        self.step_50hz = 0
        self.last_lhc = self.last_rhc = 1.
        mj.mj_resetData(self.mjModel, self.mjData)
        mj.mj_forward(self.mjModel, self.mjData)

    def take_snapshot(self):
        return self.step_50hz

    def restore_snapshot(self, tick):
        self.step_50hz = tick

    def get_gr00t_obs(self):
        return dict(tick=self.step_50hz, _raw_ego_rgb=np.zeros((8, 8, 3), np.uint8))

    def get_flat_state43(self):
        return np.zeros(43)

    def get_zero_oracle_50hz_vec(self):
        return np.full(154, self.step_50hz)

    def step(self, action, render_obs=True):
        self.step_50hz += 1
        return self.get_gr00t_obs() if render_obs else None, {}, False, "running"


class Judge:
    completed_steps, total_steps, stop = 0, 3, None

    def __init__(self, env):
        self.update(env)

    def update(self, env):
        if env.step_50hz == env.spec["max_steps_50hz"]:
            self.stop = "timeout"

    def clone(self):
        return copy(self)


class PhaseTwo(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        torch.set_num_threads(1)

    def test_physics_and_rollback(self):
        env = Env()
        judge = Judge(env)
        monitor = PhysicalMonitor(env)
        start = monitor.update(env, judge)["metrics"]
        saved = monitor.clone()
        judge.completed_steps = 1
        self.assertTrue(has_valid_progress(start, monitor.update(env, judge)["metrics"]))
        judge.completed_steps = 0
        self.assertEqual(monitor.update(env, judge)["reason"], "lost_substage")
        self.assertFalse(saved.update(env, judge)["alert"])
        env.mjData.xpos[1, 2] = .45
        self.assertEqual(saved.update(env, judge)["reason"], "balance_collapse")
        self.assertEqual(saved.peak_stage, 0)
        self.assertEqual(monitor.peak_stage, 1)

    def test_shelf_placement(self):
        env = Env()
        judge = Judge(env)
        mon = PhysicalMonitor(env)
        env.mjData.qpos[2] += .25
        mj.mj_forward(env.mjModel, env.mjData)
        self.assertFalse(mon.update(env, judge)["alert"])
        for _ in range(5):
            env.mjData.qpos[2] -= .01
            mj.mj_forward(env.mjModel, env.mjData)
            self.assertFalse(mon.update(env, judge)["alert"])
        env.last_lhc = env.last_rhc = 0.
        env.mjData.xpos[[env._lw_id, env._rw_id], 1] = .30
        self.assertFalse(mon.update(env, judge)["alert"])

    def test_object_and_stasis(self):
        env = Env()
        judge = Judge(env)
        mon = PhysicalMonitor(env)
        env.mjData.qpos[2] += .15
        mj.mj_forward(env.mjModel, env.mjData)
        self.assertFalse(mon.update(env, judge)["alert"])
        env.mjData.qpos[:3] = [.55, 0, .71]
        mj.mj_forward(env.mjModel, env.mjData)
        self.assertEqual(mon.update(env, judge)["reason"], "dropped_object")
        env = Env(free=False)
        mon = PhysicalMonitor(env)
        for _ in range(124):
            self.assertFalse(mon.update(env, judge)["alert"])
        result = mon.update(env, judge)
        self.assertEqual(result["reason"], "prolonged_stall")
        start = result["metrics"]
        env.mjData.xpos[2, 0] += .06
        self.assertFalse(has_valid_progress(start, mon.update(env, judge)["metrics"]))
        for _ in range(4):
            end = mon.update(env, judge)["metrics"]
        self.assertTrue(has_valid_progress(start, end))

    def test_predictor(self):
        tokens = torch.randn(1, 64, 2048)
        mask = torch.arange(64)[None] < 32
        self.assertTrue(torch.equal(pool_visual_tokens(tokens, mask), tokens[0, :32].half()))
        self.assertTrue(torch.equal(pool_visual_tokens(tokens, None), pool_visual_tokens(tokens, mask & False)))
        chunk = np.repeat(np.arange(40)[:, None], 66, axis=1)
        np.testing.assert_array_equal(summarize_action_chunk(chunk), np.repeat([4.5, 14.5, 24.5, 34.5], 66))
        labels = torch.arange(8) % 2
        x = (torch.randn(8, 32, 2048).half(), torch.randn(8, 16, 154).half(),
             (2*labels[:, None]-1).expand(8, 264), torch.arange(8)*2, torch.full((8,), 16), torch.rand(8))
        model = FailureRiskPredictor()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
        losses = []
        for _ in range(5):
            logits = model(*x)
            self.assertEqual(logits.shape, (8,))
            loss = nn.functional.binary_cross_entropy_with_logits(logits, labels.float())
            losses.append(loss.item())
            optimizer.zero_grad()
            loss.backward()
            self.assertTrue(all(p.grad.isfinite().all() for p in model.parameters()))
            optimizer.step()
        self.assertLess(losses[-1], losses[0])
        monitor = FailureMonitor(Env(), model)
        risk = monitor.predict_risk(x[0][0], x[1][0].numpy(), chunk, 1, 3, .2)
        self.assertTrue(0 <= risk <= 1)

    def test_takeover(self):
        records = [dict(tick=i*10, risk=r, phys_alert=False) for i, r in enumerate([0., .1, .3, .5, .7, .2])]
        select = FailureMonitor.select_takeover_root
        self.assertEqual(select(records)[1]["t_alert"], 20)
        idx, info = select(records, risk_jump=1.)
        self.assertEqual(idx, 2)
        self.assertEqual(info, dict(t_alert=40, t0_tick=20, t0_risk=.3, alert_source="risk"))
        records[2]["phys_alert"] = True
        idx, info = select(records)
        self.assertEqual((idx, info["alert_source"], info["t_alert"]), (1, "physical", 20))
        records[2]["phys_alert"] = False
        self.assertEqual(select(records, risk_lo=.05)[0], 1)
        self.assertEqual(select(records[:4], risk_jump=1.)[1]["alert_source"], "terminal")
        self.assertEqual(mc_indices(records, 2, 32), [0, 3, 5])

    def test_high_baseline_takeover(self):
        records = [dict(tick=t, risk=.85, phys_alert=t == 200) for t in range(0, 201, 10)]
        _, info = FailureMonitor.select_takeover_root(records, min_tick=20)
        self.assertEqual(info, dict(t_alert=200, t0_tick=120, t0_risk=.85, alert_source="physical"))
        records[-1]["phys_alert"] = False
        _, info = FailureMonitor.select_takeover_root(records, min_tick=20)
        self.assertEqual((info["alert_source"], info["t0_tick"]), ("terminal", 120))

    def test_collector(self):
        class Steerer:
            model = SimpleNamespace(backbone=nn.Identity())
            ah = SimpleNamespace(action_dim=132)

            def sample_flow_chunks(self, obs, init_noise, apply_fsq):
                tick = obs["tick"]
                assert tick % 10 == 0 and not apply_fsq
                self.model.backbone(dict(backbone_features=torch.ones(1, 32, 2048)*tick, image_mask=None))
                draws.append((tick, init_noise[0, 0, 0].item()))
                return init_noise[:, :, :66].numpy(), {}

        args = SimpleNamespace(mc_rollouts=3, mc_snapshots_per_fail=2)
        job = dict(task_id=TARGET_TASKS[0], scene_idx=0, suite="nominal")
        runs = []
        for _ in range(2):
            draws = []
            summary, samples = collect_episode(Env(), Steerer(), Judge, job, None, args)
            runs.append(draws)
        self.assertEqual(runs[0], runs[1])
        self.assertEqual(len({noise for tick, noise in draws if tick == 30}), 7)
        self.assertEqual(summary["stop"], "timeout")
        self.assertEqual([r["tick"] for r in samples], [0, 30])
        self.assertTrue(all(r["y"] == 1 and "snapshot" not in r for r in samples))
        self.assertTrue((samples[-1]["vis_tokens"] == 30).all())
        self.assertEqual(samples[-1]["prop_hist"][-1, 0], 30)

        class Win(Judge):
            def update(self, env):
                if env.step_50hz == 31:
                    self.stop = "success"

        env = Env()
        mock = MagicMock()
        with TemporaryDirectory() as folder, patch.dict(sys.modules, {
                "imageio": mock, "imageio.v2": mock.v2,
                "locoman_36tasks_env": SimpleNamespace(projected_gravity=lambda q: np.zeros(3))}):
            args.out_dir = Path(folder)
            (args.out_dir/"base_successes").mkdir()
            args.mc_snapshots_per_success = 2
            _, samples = collect_episode(env, Steerer(), Win, job, None, args)
            self.assertEqual([(r["tick"], r["y"]) for r in samples], [(10, 0.), (20, 0.)])
            item = pickle.loads(next(args.out_dir.rglob("*.pkl")).read_bytes())
            self.assertEqual(np.shape(item["columns"]["observation.cpp_rotation_offset"]), (31, 4))

    def test_training(self):
        self.assertEqual(auroc([0, 0, 1, 1], [.1, .4, .35, .8]), .75)
        self.assertEqual(auroc([0, 1], [.3, .3]), .5)
        for y in (0, 1):
            self.assertIsNone(auroc([y, y], [.2, .4]))
        rows = [dict(task_id=TARGET_TASKS[0], scene_idx=i, suite="nominal", tick=t,
                     stage=0, total_stages=1, tick_frac=t/20, vis_tokens=torch.randn(32, 2048).half(),
                     prop_hist=torch.randn(16, 154).half(), action_chunk=torch.randn(40, 66).half(), y=t/10)
                for i in range(10) for t in (0, 10)]
        train, val = split_episodes(rows)
        self.assertEqual((len(train), len(val)), (16, 4))
        self.assertTrue(set(map(job_key, train)).isdisjoint(map(job_key, val)))
        with TemporaryDirectory() as d:
            out = Path(d)
            torch.save(rows, out/"shard_00.pt")
            subprocess.run([sys.executable, "-m", "coevodagger.train_risk_predictor", "--mc-dir", d,
                            "--out-dir", d, "--epochs", "2", "--device", "cpu"], check=True)
            metrics = json.loads((out/"risk_metrics.json").read_text())
            self.assertEqual(metrics["best"]["val_bce"], min(r["val_bce"] for r in metrics["epochs"]))
            self.assertTrue(0 <= metrics["best"]["ece"] <= 1)
            FailureRiskPredictor().load_state_dict(torch.load(out/"risk_best.pt", weights_only=True))
