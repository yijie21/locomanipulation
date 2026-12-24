"""CPU contract and P0-bug regression tests for `locomani.bench.humanoiddojo`."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from locomani.bench import resolve
from locomani.bench.humanoiddojo.config import (
    ACTION_DIM,
    ACTION_HORIZON,
    STATE_DIM,
    TASKS,
    TOKEN_DIM,
    HumanoidDojoConfig,
    TeacherConfig,
    check_pool_letter,
)
from locomani.bench.humanoiddojo.gate import evaluate_gate
from locomani.bench.humanoiddojo.guard import check_package
from locomani.bench.humanoiddojo.handback import find_root, run_takeover
from locomani.bench.humanoiddojo.harvest import verify_and_record_rescue, write_lerobot_corrections
from locomani.bench.humanoiddojo.intent import IntentSelector
from locomani.bench.humanoiddojo.judge import verdict
from locomani.bench.humanoiddojo.math_utils import det_sample_seed
from locomani.bench.humanoiddojo.planner import SonicPlannerEncoder
from locomani.bench.humanoiddojo.pools import PoolStore, build_pool, candidate_seeds, parse_episode_id
from locomani.bench.humanoiddojo.run import SEED_DIR, load_package, run_episode
from locomani.bench.humanoiddojo.truth import TruthView
from locomani.bench.humanoiddojo.wise_ft import classify_pi05_param, merge_pi05_wise_ft


class _FakeEncoder:
    def __init__(self, tok0: float = 0.0):
        self.tok0 = float(tok0)

    def encode_g1(self, q, dq, ref_q, base_q, *, joint_order="mujoco", playing=True):
        tok = np.zeros(TOKEN_DIM, dtype=np.float32)
        tok[0] = self.tok0
        return tok, {}


class _FakeEnv:
    """Deterministic lightweight mock of HumanoidDojoEnv for CPU contract verification."""

    def __init__(self, public_task: str = "I05"):
        self.public_task = public_task
        self.spec = TASKS[public_task]
        self.instruction = self.spec["prompt"]
        self.tick = 0
        self.scored_step = 0
        self.box_pos = np.array([1.0, 0.2, 0.90], dtype=np.float64)
        self.pelvis_pos = np.array([0.0, 0.0, 0.78], dtype=np.float64)
        self.pelvis_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.last_action = np.zeros(29, dtype=np.float64)
        self.hand_targets = np.zeros(14, dtype=np.float64)
        self.history_log: list[float] = []
        self.success = False
        self.score = 0.0
        self.view = TruthView(self)

    def reset(self, spatial_seed: int) -> None:
        rng = np.random.default_rng(spatial_seed)
        self.tick = 0
        self.scored_step = 0
        self.box_pos = np.array([1.0 + 0.05 * rng.standard_normal(), 0.2, 0.90], dtype=np.float64)
        self.pelvis_pos = np.array([0.0, 0.0, 0.78], dtype=np.float64)
        self.pelvis_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.last_action = np.zeros(29, dtype=np.float64)
        self.hand_targets = np.zeros(14, dtype=np.float64)
        self.history_log = []
        self.success = False
        self.score = 0.0
        self.view.reset_episode_cache()

    def state43(self) -> np.ndarray:
        s = np.zeros(STATE_DIM, dtype=np.float32)
        s[0] = float(self.box_pos[0])
        return s

    def render_ego_rgb(self) -> np.ndarray:
        return np.zeros((16, 16, 3), dtype=np.uint8)

    def step_50hz(self, action78: np.ndarray) -> dict:
        act = np.asarray(action78, dtype=np.float32)
        self.box_pos[0] += float(act[0]) * 0.1
        self.history_log.append(float(act[0]))
        self.last_action[0] = float(act[0])
        self.hand_targets = act[TOKEN_DIM:].astype(np.float64).copy()
        self.tick += 1
        self.scored_step += 10
        if self.box_pos[0] >= 2.0:
            self.success = True
            self.score = 100.0
        return self.progress_snapshot()

    def pelvis_pose(self) -> dict:
        return {"pos": self.pelvis_pos.copy(), "quat": self.pelvis_quat.copy()}

    def wrist_pose(self, side: str) -> dict:
        y = 0.25 if side == "left" else -0.25
        return {"pos": np.array([0.3, y, 1.0]), "quat": np.array([1.0, 0.0, 0.0, 0.0]), "palm": np.array([0.4, y, 1.0])}

    def hand_state(self, side: str):
        return np.zeros(7, dtype=np.float64), np.ones(7, dtype=np.float64)

    def body_pose(self, name: str) -> dict:
        if name == self.spec["box_body"]:
            return {
                "pos": self.box_pos.copy(),
                "quat": np.array([1.0, 0.0, 0.0, 0.0]),
                "aabb_lo": self.box_pos - np.array([0.15, 0.15, 0.12]),
                "aabb_hi": self.box_pos + np.array([0.15, 0.15, 0.12]),
            }
        # Target fixture (conveyor / rack / pallet) is distinctly located away from box
        c = np.array([2.2, -0.5, 0.75], dtype=np.float64)
        return {
            "pos": c,
            "quat": np.array([1.0, 0.0, 0.0, 0.0]),
            "aabb_lo": c - np.array([0.4, 0.4, 0.35]),
            "aabb_hi": c + np.array([0.4, 0.4, 0.35]),
        }

    def task_goal_pose(self):
        return None

    def static_surfaces(self) -> dict:
        return {"F03": {"aabb_lo": np.array([1.8, -0.9, 0.4]), "aabb_hi": np.array([2.6, -0.1, 1.1])}}

    def free_objects(self) -> dict:
        return {self.spec["box_body"]: self.body_pose(self.spec["box_body"])}

    def progress_snapshot(self) -> dict:
        return {
            "stage": 3 if self.success else 0,
            "total": self.spec["phase_count"],
            "score": self.score,
            "phases": [self.success] * self.spec["phase_count"],
            "success": self.success,
            "fatal": [],
        }

    def capture_snapshot_dict(self) -> dict:
        mj_state = np.concatenate([self.box_pos, self.pelvis_pos, self.pelvis_quat])
        return {
            "tick": self.tick,
            "scored_step": self.scored_step,
            "mj_state": mj_state,
            "sim_time": self.tick * 0.02,
            "hand_targets": self.hand_targets.copy(),
            "controller_history": list(self.history_log),
            "controller_last_action": self.last_action.copy(),
            "controller_policy_ticks": self.tick,
            "controller_prev_time": None,
            "observer_state": {"success": self.success, "score": self.score},
        }

    def restore_snapshot_dict(self, d: dict) -> None:
        self.tick = d["tick"]
        self.scored_step = d["scored_step"]
        st = d["mj_state"]
        self.box_pos = st[:3].copy()
        self.pelvis_pos = st[3:6].copy()
        self.pelvis_quat = st[6:10].copy()
        self.hand_targets = d["hand_targets"].copy()
        self.history_log = list(d["controller_history"])
        self.last_action = d["controller_last_action"].copy()
        self.success = d["observer_state"]["success"]
        self.score = d["observer_state"]["score"]


class _FakePolicy:
    """Seed-sensitive student policy to catch any unintended noise-stream switch at 0-tick handback."""

    def __init__(self, *, rescue_threshold_x: float = 1.6, base_step: float = 0.01):
        self.rescue_threshold_x = rescue_threshold_x
        self.base_step = base_step
        self.batch_calls = 0
        self.predict_seeds: list[int] = []
        self.learn_loss_calls = 0

    def predict(self, rgb: np.ndarray, state43: np.ndarray, prompt: str, seed: int) -> np.ndarray:
        self.predict_seeds.append(int(seed))
        rng = np.random.default_rng(int(seed))
        chunk = np.zeros((ACTION_HORIZON, ACTION_DIM), dtype=np.float32)
        if state43[0] >= self.rescue_threshold_x:
            # Once teacher moves box past threshold, student finishes on its own!
            chunk[:, 0] = 0.6
        else:
            # Tiny noise: if noise stream changes unexpectedly, seed list diverges!
            chunk[:, 0] = self.base_step + 0.001 * float(rng.standard_normal())
        return chunk

    def sample_batch(self, rgb: np.ndarray, state43: np.ndarray, prompt: str, seeds) -> np.ndarray:
        self.batch_calls += 1
        out = []
        for idx, s in enumerate(seeds):
            c = self.predict(rgb, state43, prompt, int(s))
            if idx == 0:
                c[:, 0] = 0.8  # one in-distribution sample moves strongly forward
            out.append(c)
        return np.stack(out, axis=0)

    def learn_loss(self, rgb: np.ndarray, state43: np.ndarray, prompt: str, actions: np.ndarray, seed: int = 0) -> float:
        self.learn_loss_calls += 1
        return float(np.mean(actions**2))


class HumanoidDojoBenchTests(unittest.TestCase):
    def test_bench_registry_and_profile(self):
        r = resolve("humanoiddojo")
        self.assertEqual(r.options.bench, "humanoiddojo")
        self.assertEqual(r.options.target, "truth")
        self.assertEqual(r.options.controller, "native")
        self.assertEqual(r.planned, ())

    def test_truth_view_goal_is_distinct_from_box_and_i10_has_offset(self):
        env_i05 = _FakeEnv("I05")
        env_i05.reset(1)
        box = env_i05.view.target()
        goal = env_i05.view.goal()
        self.assertEqual(box["name"], "F09")
        self.assertEqual(goal["name"], "F03")
        self.assertGreater(float(np.linalg.norm(goal["pos"][:2] - box["pos"][:2])), 0.5)
        self.assertIn("F03", env_i05.view.surfaces())

        env_i10 = _FakeEnv("I10")
        env_i10.reset(1)
        goal10 = env_i10.view.goal()
        self.assertAlmostEqual(float(goal10["pos"][1]), -0.40, places=5)  # -0.5 + 0.10 outward shift

    def test_zero_tick_handback_has_zero_noise_switch_and_zero_false_rescues(self):
        """Regression test for locoman-henry P0 Bug #3 (27% false-rescue loophole)."""
        env = _FakeEnv("I05")
        pol = _FakePolicy(rescue_threshold_x=10.0)
        tcfg = TeacherConfig(root_min_tick=5, root_rewind=5, root_min_tail=5, stall_ticks=20)
        root = find_root(env, pol, tcfg, pool="P", pool_index=0, spatial_seed=11, ep_seed=77, exec_steps=5, max_ticks=40)
        self.assertIsNotNone(root)
        orig_tail_seeds = [det_sample_seed(77, "student", q) for q in range(root.student_query_idx, 8)]

        pol.predict_seeds.clear()
        planner = SonicPlannerEncoder(None, _FakeEncoder())
        seed_pkg = load_package(SEED_DIR)
        res = run_takeover(env, pol, planner, seed_pkg.run, root, tcfg, exec_steps=5, max_ticks=40)

        self.assertEqual(res.teacher_ticks, 0)
        self.assertEqual(res.tier, "none")
        self.assertFalse(res.success)
        self.assertFalse(verdict(res)["ok"])
        # Exact same student seed sequence continued from root (ZERO noise-stream switching!)
        self.assertEqual(pol.predict_seeds, orig_tail_seeds)

    def test_intent_selector_uses_single_sample_batch_and_accounts_fallbacks(self):
        env = _FakeEnv("I05")
        env.reset(2)
        pol = _FakePolicy()
        tcfg = TeacherConfig(n_samples=6, intent_tol=0.15)
        sel = IntentSelector(
            pol, tcfg, obs_fn=lambda: (env.render_ego_rgb(), env.state43(), env.instruction), ep_seed=99
        )
        # Matching intended window selects sample 0 in 1 sample_batch call
        good_ref = np.zeros((5, ACTION_DIM), dtype=np.float32)
        good_ref[:, 0] = 0.8
        chosen, row = sel.decide(good_ref, t=0)
        self.assertIsNotNone(chosen)
        self.assertEqual(row["branch"], "sampled")
        self.assertEqual(pol.batch_calls, 1)

        # Far-off intended window triggers honest fallback
        far_ref = np.full((5, ACTION_DIM), 5.0, dtype=np.float32)
        chosen2, row2 = sel.decide(far_ref, t=5)
        self.assertIsNone(chosen2)
        self.assertEqual(row2["branch"], "fallback")
        self.assertEqual(pol.batch_calls, 2)

    def test_guard_accepts_seed_and_blocks_escapes(self):
        self.assertTrue(check_package(SEED_DIR, SEED_DIR)["ok"])
        with tempfile.TemporaryDirectory() as td:
            cand = Path(td) / "bad_pkg"
            shutil.copytree(SEED_DIR, cand)
            (cand / "skill.py").write_text("import os\nK = {}\ndef run(env):\n    return env._env\n")
            chk = check_package(SEED_DIR, cand)
            self.assertFalse(chk["ok"])
            self.assertTrue(any("forbidden import" in v for v in chk["violations"]))
            self.assertTrue(any("private attribute" in v for v in chk["violations"]))

    def test_gate_enforces_sign_test_tier_b_fallback_and_learn_loss(self):
        tcfg = TeacherConfig(tier_b_cap=0.30, fallback_cap=0.20, learn_tol=0.05, gate_sign_p=0.05)
        inc = [{"id": f"I05/A/{i}", "success": False, "teacher_ticks": 0, "fallback_ticks": 0, "tier": "none", "learn_loss": 0.20} for i in range(6)]
        good = [{"id": f"I05/A/{i}", "success": True, "teacher_ticks": 20, "fallback_ticks": 2, "tier": "A", "learn_loss": 0.205} for i in range(6)]
        g_ok = evaluate_gate(good, inc, tcfg)
        self.assertTrue(g_ok["accepted"])

        # High learn_loss must reject candidate
        bad_learn = [dict(r, learn_loss=0.35) for r in good]
        g_learn = evaluate_gate(bad_learn, inc, tcfg)
        self.assertFalse(g_learn["accepted"])
        self.assertTrue(any("learn_loss" in r for r in g_learn["reasons"]))

        # Excessive fallback ticks must reject candidate
        bad_fb = [dict(r, fallback_ticks=10) for r in good]
        g_fb = evaluate_gate(bad_fb, inc, tcfg)
        self.assertFalse(g_fb["accepted"])
        self.assertTrue(any("fallback_share" in r for r in g_fb["reasons"]))

    def test_pools_disjoint_refuse_official_and_harvest_roundtrip(self):
        with self.assertRaises(ValueError):
            check_pool_letter("E")
        with self.assertRaises(ValueError):
            parse_episode_id("I05/E/0")
        p0 = candidate_seeds("I05", "P", 0)
        a0 = candidate_seeds("I05", "A", 0)
        s0 = candidate_seeds("I05", "S", 0)
        self.assertEqual(len({p0, a0, s0}), 3)

        with tempfile.TemporaryDirectory() as td:
            cfg = HumanoidDojoConfig(pool_dir=td, exec_steps=5, max_control_steps=40, render=False)
            tcfg = TeacherConfig(root_min_tick=5, root_rewind=5, root_min_tail=5, stall_ticks=15, intent_tol=0.25)
            env = _FakeEnv("I05")
            pol = _FakePolicy(rescue_threshold_x=1.5)
            meta = build_pool(env, pol, cfg, tcfg, pool="P", target_count=1, max_candidates=5)
            self.assertEqual(meta["failures_stored"], 1)

            # Build a tiny rescuing skill package that holds (triggers sample 0 -> pushes box >= 1.5 -> student finishes)
            pkg = Path(td) / "rescue_pkg"
            shutil.copytree(SEED_DIR, pkg)
            (pkg / "skill.py").write_text("K = {'hold_s': 0.2}\ndef run(env):\n    env.me.hold(env.K['hold_s'])\n    env.handback('nudged')\n")

            planner = SonicPlannerEncoder(None, _FakeEncoder(tok0=0.8))
            row, res = run_episode(env, pol, planner, pkg, "I05/P/0", cfg, tcfg)
            self.assertTrue(row["ok"])
            self.assertEqual(row["tier"], "A")
            self.assertIsNotNone(row["learn_loss"])

            root = PoolStore(td, "I05", "P").load_root(0)
            rec = verify_and_record_rescue(env, root, res)
            self.assertIsNotNone(rec)
            out_ds = Path(td) / "corr_ds"
            info = write_lerobot_corrections([rec], out_ds, write_videos=False)
            self.assertEqual(info["total_episodes"], 1)
            self.assertEqual(info["features"]["observation.state"]["shape"], [43])
            self.assertEqual(info["features"]["action"]["shape"], [78])
            self.assertIn("controller_id", info["features"])
            self.assertTrue((out_ds / "data/chunk-000/episode_000000.parquet").is_file())

    def test_wise_ft_modality_merge(self):
        base = {
            "PaliGemma": {
                "img": {"kernel": np.zeros((2, 2), dtype=np.float32)},
                "llm": {
                    "layers": {
                        "attn": {"q_einsum": {"w": np.zeros((2, 2), dtype=np.float32)}},
                        "mlp_1": {"linear": np.zeros((2, 2), dtype=np.float32)},
                    }
                },
            },
            "action_out_proj": {"kernel": np.zeros((2, 2), dtype=np.float32)},
        }
        tuned = {
            "PaliGemma": {
                "img": {"kernel": np.ones((2, 2), dtype=np.float32)},
                "llm": {
                    "layers": {
                        "attn": {"q_einsum": {"w": np.ones((2, 2), dtype=np.float32)}},
                        "mlp_1": {"linear": np.ones((2, 2), dtype=np.float32)},
                    }
                },
            },
            "action_out_proj": {"kernel": np.ones((2, 2), dtype=np.float32)},
        }
        self.assertEqual(classify_pi05_param("PaliGemma/img/kernel"), "vision")
        self.assertEqual(classify_pi05_param("PaliGemma/llm/layers/attn/q_einsum/w"), "vlm")
        self.assertEqual(classify_pi05_param("PaliGemma/llm/layers/mlp_1/linear"), "action_expert")
        self.assertEqual(classify_pi05_param("action_out_proj/kernel"), "action_expert")

        merged, counts = merge_pi05_wise_ft(base, tuned, alpha_vlm=0.85, alpha_vision=0.40, alpha_action=0.55)
        self.assertEqual(counts, {"vlm": 1, "vision": 1, "action_expert": 2})
        self.assertAlmostEqual(float(merged["PaliGemma"]["img"]["kernel"][0, 0]), 0.40, places=5)
        self.assertAlmostEqual(float(merged["PaliGemma"]["llm"]["layers"]["attn"]["q_einsum"]["w"][0, 0]), 0.85, places=5)
        self.assertAlmostEqual(float(merged["PaliGemma"]["llm"]["layers"]["mlp_1"]["linear"][0, 0]), 0.55, places=5)
        self.assertAlmostEqual(float(merged["action_out_proj"]["kernel"][0, 0]), 0.55, places=5)

    def test_medoid_zero_training_baseline_and_state_order(self):
        from locomani.bench.humanoiddojo.config import PI05_STATE_JOINT_NAMES
        from locomani.bench.humanoiddojo.policy_client import MedoidPolicyWrapper

        self.assertEqual(len(PI05_STATE_JOINT_NAMES), STATE_DIM)
        self.assertEqual(len(set(PI05_STATE_JOINT_NAMES)), STATE_DIM)
        self.assertEqual(PI05_STATE_JOINT_NAMES[22], "left_hand_index_0_joint")
        self.assertEqual(PI05_STATE_JOINT_NAMES[29], "right_shoulder_pitch_joint")

        class _StubClient:
            def sample_batch(self, rgb, state43, prompt, seeds):
                out = np.zeros((len(seeds), ACTION_HORIZON, ACTION_DIM), dtype=np.float32)
                out[0] = 5.0  # outlier
                out[1:] = 0.2  # tight cluster
                out[3] = 0.2001
                return out

            def learn_loss(self, *a, **kw):
                return 0.1

        medoid = MedoidPolicyWrapper(_StubClient(), n_samples=6)
        chosen = medoid.predict(np.zeros((8, 8, 3), dtype=np.uint8), np.zeros(STATE_DIM, dtype=np.float32), "p", seed=7)
        self.assertAlmostEqual(float(chosen[0, 0]), 0.2, places=3)

    def test_persistent_stack_renderer_only_validation(self):
        from locomani.bench.humanoiddojo.stack import PersistentStack

        cfg = HumanoidDojoConfig(render=True, render_socket="/tmp/test_r.sock", policy_socket="/tmp/test_p.sock")
        with self.assertRaises(ValueError):
            PersistentStack(cfg, checkpoint=None, start_policy=True)
        stk = PersistentStack(cfg, checkpoint=None, gpu=2, start_renderer=True, start_policy=False)
        try:
            self.assertIsNone(stk.checkpoint)
            self.assertFalse(stk.start_policy)
            self.assertTrue(stk.start_renderer)
            self.assertEqual(stk.gpu, 2)
        finally:
            stk.close()


if __name__ == "__main__":
    unittest.main()
