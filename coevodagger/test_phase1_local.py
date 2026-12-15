from collections import deque
import copy
import json
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import mujoco as mj
import numpy as np
import torch
from torch import nn
from safetensors.torch import load_file, save_file

from . import manifest as m
from .build_student_dataset import build_chunk_supervision_masks, select_trajectory
from .det_snapshot import (capture_snapshot, det_diffusion_noise, restore_snapshot,
                           state_hash, verify_end_to_end_replay)
from .finetune_coevodagger import apply_supervision, export_weights, weighted_loss
from .lora_and_merge import (NullSpaceProjector, compute_activation_subspace, inject_vlm_lora,
                             merge_lora_and_modality_wise_state_dicts)
from .report import BASELINES, ROOT


class PhaseOne(unittest.TestCase):
    def test_manifest(self):
        self.assertEqual((len(m.TARGET_TASKS), len(m.RETENTION_TASKS)), (8, 4))
        self.assertEqual(len(set(m.ALL_SUBSET_TASKS)), 12)
        baseline = m.load_paired_records(BASELINES["70k"])
        jobs = m.build_subset_eval_jobs()
        self.assertEqual(len(jobs), 360)
        self.assertEqual(list(map(m.job_key, jobs)), list(baseline))
        for j in jobs:
            row = baseline[m.job_key(j)]
            self.assertEqual(j, {k: row[k] for k in j})
        more = m.build_subset_eval_jobs((1, 2))
        self.assertEqual(more[:360], jobs)
        self.assertEqual(len(set(map(m.job_key, more))), 600)
        self.assertEqual(len({r["job_id"] for r in more}), 600)

    def test_merge_and_report(self):
        with TemporaryDirectory() as d:
            folder = Path(d)
            (folder / "shards").mkdir()
            rows = [dict(r, runtime_ckpt=str(folder.resolve())) for r in m.load_paired_records(BASELINES["70k"]).values()]
            for i in range(5):
                (folder / "shards" / f"shard_{i:02d}.jsonl").write_text(
                    "".join(json.dumps(r) + "\n" for r in rows[i::5]))
            subprocess.run([sys.executable, "-m", "coevodagger.eval_subset", "--merge",
                            "--out-dir", d], cwd=ROOT, check=True)
            subprocess.run([sys.executable, "-m", "coevodagger.eval_subset", "--shard-idx", "0",
                            "--runtime-ckpt", d, "--out-dir", d], cwd=ROOT, check=True)
            md, js = folder / "summary.md", folder / "summary.json"
            subprocess.run([sys.executable, "coevodagger/report.py", "--candidate",
                            f"control={folder}/all_eval_results.jsonl", "--out-json", js,
                            "--out-md", md], cwd=ROOT, check=True)
            result = json.loads(js.read_text())
            self.assertEqual(result["episodes"], 360)
            for group, n in (("Target", 240), ("Retention", 120)):
                full = result["groups"][group]["Full"]
                self.assertEqual(full["control"], full["70k"])
                for label in BASELINES:
                    self.assertEqual(full[label]["n"], n)
                    self.assertIn(label, md.read_text())
            self.assertEqual(result["groups"]["Target"]["Full"]["Step 4C"]["wins"], 58)

    def test_masks_and_loss(self):
        ids = [0, 0, 1, 1, 0, 0]
        masks = np.ones((6, 66))
        masks[2:4, 30:] = 0
        for step, weight, width in ((0, 1., 66), (2, 2., 30), (4, 1.5, 66)):
            valid, dims, w = build_chunk_supervision_masks(ids, [1, 1, 2, 2, 1.5, 1.5], masks, step, range(4))
            np.testing.assert_array_equal(valid, [1, 1, 0, 0])
            np.testing.assert_array_equal(w, [weight, weight, 0, 0])
            self.assertEqual(dims.sum(), width*2)
            self.assertFalse(dims[:, width:].any())
            self.assertFalse(dims[2:].any())
        base, corr = [apply_supervision({"action_mask": torch.ones(5, 132)}, meta)
                      for meta in ({}, dict(coevodagger_dim_mask=dims, coevodagger_seg_weight=w))]
        sw = torch.stack([base["segment_weight"], corr["segment_weight"]])
        self.assertEqual(sw.shape, (2, 5, 1))
        self.assertTrue((sw[0] == 1).all())
        self.assertEqual(set(corr["action_mask"].unique().tolist()), {0., 1.})
        loss = weighted_loss(dict(action_mask=torch.ones(2, 1), action_loss=torch.tensor([[1.], [4.]])),
                             torch.tensor([[1.], [2.]]))
        self.assertAlmostEqual(float(loss), 3., places=5)

    def test_selective_supervision(self):
        args = SimpleNamespace(pre_context_ticks=0, handback_ticks=3, repair_weight=2.,
                               handback_weight=1.5, exclude_legacy_step_bridges=True)
        frames = [dict(is_steered=i in (3, 4, 7)) for i in range(100)]
        item = dict(rec_frames=frames, win_label="bend")
        _, start, ids, w, masks = select_trajectory(item, args)
        self.assertEqual(start, 3)
        np.testing.assert_array_equal(w[:9], [2, 2, 1.5, 1.5, 2, 1.5, 1.5, 1.5, 1])
        item["win_label"] = "wb_sonic_step_align"
        self.assertEqual(select_trajectory(item, args)[1], 8)
        frames[55]["is_steered"] = True
        self.assertIsNone(select_trajectory(item, args))
        for i, f in enumerate(frames):
            f.update(controller_id=int(i == 2), segment_role="repair" if i == 2 else "student",
                     active_dim_mask=np.arange(66) < 10)
        self.assertEqual(select_trajectory(item, args)[4][0].sum(), 10)

    def test_lora_and_export(self):
        torch.manual_seed(12)
        class Backbone(nn.Module):
            @property
            def language_model(self):
                return self.model.language_model

        model = nn.Module()
        model.backbone = nn.Module()
        b = model.backbone.model = Backbone()
        b.model = nn.Module()
        b.visual, b.model.language_model = nn.Linear(3, 3), nn.Module()
        b.language_model.layers = nn.ModuleList([nn.Module()])
        layer = b.language_model.layers[0]
        layer.q_proj = nn.Linear(4, 5)
        model.action_head = nn.Module()
        model.action_head.vlln = nn.Linear(3, 3)
        model.action_head.model = nn.Linear(3, 3)
        base = copy.deepcopy(model.state_dict())
        name, = inject_vlm_lora(model, 2, 4)
        self.assertEqual(name, "backbone.model.model.language_model.layers.0.q_proj")
        proj = layer.q_proj
        x = torch.randn(6, 4)
        self.assertTrue(torch.equal(proj(x), proj.base(x)))
        proj(x).sum().backward()
        self.assertTrue(proj.lora_B.grad.abs().max() > 0)
        self.assertFalse(any(p.requires_grad for p in proj.base.parameters()))
        self.assertFalse(any(p.requires_grad for p in b.visual.parameters()))
        with torch.no_grad():
            proj.lora_B.normal_()
            for p in model.action_head.parameters():
                p.add_(1)
        self.assertTrue(copy.deepcopy(proj).bfloat16()(x.bfloat16()).isfinite().all())
        proj(x).sum().backward()
        self.assertTrue(proj.lora_A.grad.abs().max() > 0)
        tuned = model.state_dict()
        merged = merge_lora_and_modality_wise_state_dicts(base, tuned, 4, 2, alpha_vlm=1.)
        y = nn.functional.linear(x, merged[name+".weight"], merged[name+".bias"])
        self.assertLess((proj(x)-y).abs().max().item(), 1e-5)
        self.assertEqual(merged.keys(), base.keys())
        args = SimpleNamespace(lora_alpha=4, lora_r=2, alpha_vlm=.85, alpha_cond=.55, alpha_dit=.35)
        with TemporaryDirectory() as d:
            start, end = Path(d)/"base", Path(d)/"tuned"
            for folder in (start, end):
                folder.mkdir()
                (folder/"statistics.json").write_bytes(b"{}")
            for i in range(2):
                save_file(dict(list(base.items())[i::2]), start/f"model-{i}.safetensors")
            for shards in (1, 2):
                out = Path(d)/str(shards)
                for i in range(shards):
                    file = "model.safetensors" if shards == 1 else f"model-{i}.safetensors"
                    save_file(dict(list(tuned.items())[i::shards]), end/file)
                export_weights(start, end, out, args)
                (end/"model.safetensors").unlink(missing_ok=True)
                exported = {k: v for i in range(2) for k, v in load_file(out/f"model-{i}.safetensors").items()}
                for k, v in base.items():
                    if k == name+".weight":
                        torch.testing.assert_close(exported[k], torch.lerp(v, merged[k], .85))
                    elif k.startswith("action_head."):
                        torch.testing.assert_close(exported[k], v + (.55 if "vlln" in k else .35))
                    else:
                        self.assertTrue(torch.equal(exported[k], v))

    def test_nsp(self):
        basis = compute_activation_subspace(torch.diag(torch.tensor([10., 3., .01])))
        self.assertEqual(basis.shape, (3, 2))
        layer = nn.Linear(3, 5)
        NullSpaceProjector({"weight": basis}).register(layer)
        layer(torch.ones(2, 3)).sum().backward()
        self.assertTrue(torch.allclose(layer.weight.grad @ basis, torch.zeros(5, 2)))
        self.assertTrue(layer.weight.grad[:, 2].ne(0).all())

    def test_replay(self):
        class Judge:
            stop = None

            def __init__(self, env):
                self.update(env)

            def update(self, env):
                if env.step_50hz == 3:
                    self.stop = "success"

            def clone(self):
                return copy.copy(self)

        class Env:
            mjModel = mj.MjModel.from_xml_string(
                '<mujoco><worldbody><body><joint type="slide"/><geom size=".1"/></body></worldbody></mujoco>')
            mjData = mj.MjData(mjModel)
            sonic_ctrl = SimpleNamespace(_last_action=np.zeros(1), _frame_index=0, _control_tick_count=0,
                                         _last_inference_index=0, _cached_motor_command=None)
            step_50hz = last_lhc = last_rhc = 0

            def take_snapshot(self):
                return self.step_50hz

            def restore_snapshot(self, tick):
                self.step_50hz = tick

            def get_gr00t_obs(self):
                return self.mjData.qpos.copy()

            def step(self, action, render_obs=True):
                self.mjData.qfrc_applied[0] = action[0]
                mj.mj_step(self.mjModel, self.mjData)
                self.step_50hz += 1

        env = Env()
        snap = capture_snapshot(env, Judge(env), deque([np.ones(1)], maxlen=16), [], 1, 0)
        draws = random.random(), np.random.rand(), torch.rand(1).item()
        actions = [np.ones(66)]*3
        hashes, poses = [], []
        for a in actions:
            env.step(a)
            hashes.append(state_hash(env))
            poses.append(env.mjData.qpos.copy())
        _, hist, _, query, tick = restore_snapshot(env, snap)
        self.assertEqual((hist.maxlen, query, tick), (16, 1, 0))
        self.assertEqual(draws, (random.random(), np.random.rand(), torch.rand(1).item()))
        hist[0][:] = 0
        self.assertEqual(snap.prop_hist[0][0], 1)
        self.assertTrue(verify_end_to_end_replay(env, snap, actions, Judge, hashes, poses)["ok"])
        hashes[1] = "wrong"
        self.assertFalse(verify_end_to_end_replay(env, snap, actions, Judge, hashes, poses)["ok"])
        noise = det_diffusion_noise(5, 2, (40, 132))
        self.assertTrue(torch.equal(noise, det_diffusion_noise(5, 2, (40, 132))))
        self.assertFalse(torch.equal(noise, det_diffusion_noise(5, 3, (40, 132))))
