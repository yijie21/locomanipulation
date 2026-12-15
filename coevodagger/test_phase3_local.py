from collections import deque
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import mujoco as mj
import numpy as np
import torch

from .build_student_dataset import select_trajectory, build_chunk_supervision_masks
from .det_snapshot import capture_snapshot, state_hash
from .exploration_tree import recover_episode_with_tree, run_reversible_handback
from .manifest import TARGET_TASKS
from .repair_primitives import RepairSpec, propose_default_candidates, synthesize_repair_chunk
from .risk_predictor import FailureMonitor
from .teacher_evolution import (extract_contrastive_pairs_from_trees, init_empty_library, match_library,
                                revise_library)
from .test_phase2_local import Env, Judge


class BoxEnv(Env):
    """Track progress in MuJoCo state so any incorrect rewind changes the replay hash."""
    def step(self, action, render_obs=True):
        self.step_50hz += 1
        t = self.step_50hz
        q = self.mjData.qpos
        if action[0] == 1:
            q[0] += .01
            if t == 21:
                q[1] = 1  # Overshoot after the first clean checkpoint.
        elif action[0] == 2:
            q[0] -= .01
        elif t > 20 and q[0] > 0:
            q[0] += .006
        mj.mj_forward(self.mjModel, self.mjData)
        if (t >= 15 and q[0] == 0) or (t == 31 and q[0] < .17):
            self.mjData.xpos[1, 2] = .3


class Goal(Judge):
    def update(self, env):
        super().update(env)
        x, overshot = env.mjData.qpos[:2]
        self.completed_steps = int(x > .14)
        if overshot or (x < 0 and env.step_50hz > 20):
            self.stop = "task_failure"
        elif x > .25 and env.step_50hz >= 45:
            self.stop = "success"


class Flow:
    ah = SimpleNamespace(action_dim=132)

    def sample_flow_chunks(self, obs, num_particles, init_noise, apply_fsq):
        assert not apply_fsq and init_noise.shape == (num_particles, 40, 132)
        chunks = np.zeros((num_particles, 40, 66), np.float32)
        chunks[:, :, 0] = np.arange(num_particles)[:, None]
        return chunks, None


class PhaseThree(unittest.TestCase):
    def test_primitives(self):
        chunks = np.random.default_rng(2).normal(size=(2, 40, 66)).astype(np.float32)
        base = chunks[0]
        spec = RepairSpec("sample", "particle_resample", particle_idx=1, duration=15)
        actions, mask = synthesize_repair_chunk(spec, chunks, None)
        np.testing.assert_array_equal(actions, chunks[1, :15])
        self.assertTrue(mask.all())
        hand = RepairSpec("close", "hand_timing", hand_side="L", hand_delay_ticks=4)
        actions, mask = synthesize_repair_chunk(hand, chunks, None)
        np.testing.assert_array_equal(actions[:, :64], base[:, :64])
        np.testing.assert_array_equal(actions[4:, 64], base[:-4, 64])
        np.testing.assert_array_equal(actions[:, 65], base[:, 65])
        self.assertTrue(mask[:, 64].all())
        self.assertFalse(mask[:, :64].any() or mask[:, 65].any())
        wb = RepairSpec("bend", "wb_residual", "bend", scale=.5)
        delta = np.full((40, 64), .28)
        actions, mask = synthesize_repair_chunk(wb, chunks, {"bend": delta})
        expected = np.clip(np.round((base[:, :64]+.14)*16)/16, -.625, .625)
        np.testing.assert_array_equal(actions[:, :64], expected)
        self.assertTrue(mask.all())
        projector = SimpleNamespace(project=Mock(return_value=[.5]), scaled_psi_np=delta[None])
        tangent = RepairSpec("yaw", "tangent_steer", dx_dy_dyaw=(0., 0., 8.))
        steered, _ = synthesize_repair_chunk(tangent, chunks, None, projector)
        np.testing.assert_array_equal(steered, actions)
        projector.project.assert_called_once_with(0., 0., 8., max_norm=2.5)

    def test_visual_cues(self):
        for cue, yaw, basis in (("step_closer", 0, "psi_step_fwd"), ("step_back", 0, "psi_step_back"),
                                ("turn_align", 8, "psi_turn_left"), ("turn_align", -8, "psi_turn_right")):
            diag = dict(visual_cue=cue, dx_dy_dyaw=(0., 0., yaw))
            self.assertEqual(propose_default_candidates(diag, "Bi", 0, [])[1].basis_key, basis)

    def test_lower_body_repair(self):
        diag = dict(category="Lower-Body-Control", dx_dy_dyaw=(0., 0., 0.))
        _, leg, step, tangent = propose_default_candidates(diag, "Bi", 0, [])[:4]
        self.assertEqual((leg.basis_key, leg.duration, leg.scale), ("psi_leg_push", 60, 1.))
        self.assertEqual((step.basis_key, step.scale), ("psi_step_fwd", .85))
        self.assertEqual(tangent.dx_dy_dyaw, (.08, 0., 0.))
        chunks = np.zeros((1, 40, 66), np.float32)
        chunks[0, -1, 64] = 1
        actions, mask = synthesize_repair_chunk(leg, chunks, {"psi_leg_push": np.full((60, 64), .25)})
        self.assertEqual(actions.shape, (60, 66))
        self.assertEqual(mask.shape, actions.shape)
        np.testing.assert_array_equal(actions[-1, [0, 64]], [.25, 1.])

    def recover(self, **kwargs):
        env = BoxEnv()
        env.spec["max_steps_50hz"] = 60
        job = dict(task_id=TARGET_TASKS[0], scene_idx=0, suite="nominal", round_idx=1)
        bad = RepairSpec("wrong", "particle_resample", particle_idx=2, duration=10)
        good = RepairSpec("push", "particle_resample", particle_idx=1, duration=20)
        finish = RepairSpec("finish", "particle_resample", particle_idx=1, duration=10)
        proposer = Mock(return_value=dict(context=dict(visual_cue="reach"), active_hand="Bi"))
        with patch("coevodagger.exploration_tree.propose_default_candidates",
                   side_effect=[[bad, good], [finish]]):
            return recover_episode_with_tree(env, Flow(), Goal, FailureMonitor(env), proposer,
                                              init_empty_library(), {}, job, None, handback_ticks=3, **kwargs)

    def test_multiswitch(self):
        result = self.recover()
        self.assertEqual(result["status"], "recovered_verified")
        self.assertEqual(result["takeover"]["t0_tick"], 10)
        stats = result["stats"]
        self.assertEqual((stats["rollbacks"], stats["salvages"], stats["expansions"]), (1, 1, 3))
        tree = result["tree"]
        self.assertEqual(tree["nodes"][-1]["depth"], 2)
        self.assertEqual([e["outcome"] for e in tree["edges"]],
                         ["rollback", "rollback", "partial", "partial", "solved", "solved"])
        item = result["verified_episode"]
        self.assertTrue(item["replay"]["exact_hash_match"])
        frames = item["rec_frames"]
        self.assertEqual([r["segment_role"] for r in frames],
                         ["pre_failure_prefix"]*10 + ["repair"]*10 + ["handback"]*3 + ["student"]*7 +
                         ["repair"]*10 + ["handback"]*3 + ["student"]*2)
        args = SimpleNamespace(pre_context_ticks=10, repair_weight=2., handback_weight=1.5)
        _, start, ids, weights, masks = select_trajectory(item, args)
        self.assertEqual(start, 0)
        np.testing.assert_array_equal(ids, [0]*10+[1]*10+[0]*10+[1]*10+[0]*5)
        valid, dims, w = build_chunk_supervision_masks(ids, weights, masks, 20, range(20))
        self.assertEqual(valid.sum(), 10)
        self.assertEqual(dims.sum(), 660)
        np.testing.assert_array_equal(w, [1.5]*3+[1.]*7+[0.]*10)

    def test_risk_rollback(self):
        class RiskFlow(Flow):
            model = SimpleNamespace(backbone=torch.nn.Identity())

            def sample_flow_chunks(self, obs, **kwargs):
                self.model.backbone(dict(backbone_features=torch.zeros(1, 32, 2048), image_mask=None))
                return super().sample_flow_chunks(obs, **kwargs)

        env = Env()
        initial = capture_snapshot(env, Judge(env), deque(), deque(), 0, 0)
        before = state_hash(env)
        monitor = FailureMonitor(env, predictor=object())
        monitor.predict_risk = Mock(side_effect=[.1, .8, .8])
        result = run_reversible_handback(env, RiskFlow(), Judge, initial, monitor.physical, monitor, 1, 30,
                                         handback_grace_ticks=20)
        self.assertEqual((result["outcome"], result["reason"], result["sim_steps"]), ("rollback", "risk", 20))
        self.assertEqual(state_hash(env), before)
        self.assertFalse(monitor.physical.history)

        env.spec["max_steps_50hz"] = 210
        monitor.predict_risk = Mock(return_value=.85)
        result = run_reversible_handback(env, RiskFlow(), Judge, initial, monitor.physical, monitor, 1, 100)
        self.assertEqual((result["reason"], result["sim_steps"]), ("budget", 100))
        result = run_reversible_handback(env, RiskFlow(), Judge, initial, monitor.physical, monitor, 1, 210,
                                         standalone=True)
        _, info = monitor.select_takeover_root(result["records"], min_tick=20)
        self.assertEqual((info["alert_source"], info["t_alert"], info["t0_tick"]), ("physical", 125, 40))

    def test_base_success(self):
        class Win(Judge):
            def update(self, env):
                if env.step_50hz == 12:
                    self.stop = "success"

        env = Env()
        job = dict(task_id=TARGET_TASKS[0], scene_idx=0, suite="nominal", round_idx=1)
        result = recover_episode_with_tree(env, Flow(), Win, FailureMonitor(env), None,
                                            init_empty_library(), {}, job, None)
        self.assertEqual(result["status"], "base_success")
        self.assertEqual(result["stats"]["expansions"], 0)

    def test_bounds_and_replay_gate(self):
        for limits in (dict(max_depth=1), dict(max_expansions=2), dict(sim_budget_ratio=1.25)):
            result = self.recover(**limits)
            self.assertEqual(result["status"], "failed")
            self.assertLessEqual(result["stats"]["sim_steps"], 60*limits.get("sim_budget_ratio", 3))
        with patch("coevodagger.exploration_tree.state_hash", return_value="corrupt"):
            result = self.recover()
        self.assertEqual(result["status"], "failed")
        self.assertNotIn("verified_episode", result)

    def test_evolution(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/"tree.json"
            path.write_text(json.dumps(self.recover()["tree"]))
            pairs = extract_contrastive_pairs_from_trees([path])
        self.assertEqual(len(pairs), 1)
        pair = pairs[0]
        self.assertEqual(pair["winning_edge"]["parent_id"], pair["failed_edge"]["parent_id"])
        ctx = pair["parent_context"]
        empty = init_empty_library()
        rejected, report = revise_library(empty, pairs, snapshot_verifier=lambda spec: (0., 3))
        self.assertEqual(report["rejected"], 1)
        self.assertFalse(rejected["skills"])
        library, _ = revise_library(empty, pairs, snapshot_verifier=lambda spec: (1., 3))
        self.assertEqual(library["version"], 1)
        rules, skills = match_library(library, ctx)
        self.assertEqual((len(rules), len(skills)), (1, 1))
        self.assertEqual(match_library(library, dict(ctx, stage=9)), ([], []))
        diag = dict(category=ctx["category"], needs_floor_squat=True, dx_dy_dyaw=(.1, 0., 0.))
        candidates = propose_default_candidates(diag, "Bi", 0, skills)
        self.assertEqual(candidates[0].skill_id, skills[0]["skill_id"])
        self.assertEqual(candidates[1].basis_key, "psi_bend_bi")
        merged, _ = revise_library(library, pairs)
        self.assertEqual(len(merged["skills"]), 1)
        self.assertEqual(merged["skills"][0]["contrastive_wins"], 2)
        merged["skills"][0].update(uses=5, verified_pass_rate=.1)
        retired, report = revise_library(merged, [])
        self.assertEqual(report["retired"], 1)
        self.assertEqual(match_library(retired, ctx), ([], []))

        again, _ = revise_library(retired, pairs)
        self.assertEqual(match_library(again, ctx), ([], []))

    def test_cosmos_and_sibling_counts(self):
        tree = self.recover()["tree"]
        tree["nodes"][0]["context"].update(anc_b64="anchor", fail_b64="failure")
        loss = tree["edges"][0]
        tree["edges"].append(dict(loss, spec=dict(loss["spec"], family="hand_timing")))
        with TemporaryDirectory() as folder:
            path = Path(folder)/"tree.json"
            path.write_text(json.dumps(tree))
            pairs = extract_contrastive_pairs_from_trees([path])
        reply = BytesIO(b'{"ok":true,"result":{"guidance":"Maintain balance."}}')
        with patch("coevodagger.teacher_evolution.urlopen", return_value=reply) as request:
            library, report = revise_library(init_empty_library(), pairs, backend="cosmos",
                                             vlm_url="http://localhost/diagnose")
        request.assert_called_once()
        self.assertEqual(report["pairs"], 2)
        self.assertEqual(library["rules"][0]["guidance"], "Maintain balance.")
        skill = library["skills"][0]
        self.assertEqual((skill["uses"], skill["verified_trials"], skill["contrastive_wins"]), (2, 2, 2))
