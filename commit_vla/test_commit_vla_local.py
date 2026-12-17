"""CPU-only checks against the same functions used in live rollout and training."""
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
from unittest import TestCase, mock

import numpy as np
import pandas as pd
from safetensors.torch import load_file, save_file
import torch
from torch import nn

from coevodagger.test_phase2_local import Env as PhysicsEnv, Judge as PhysicsJudge
from . import diagnose_recoverability as diag, eval_commit_vla as ev, harvest_backtrack as bt
from .eval_commit_vla import Rollout, evaluate, plan_metrics, policy_query, scene_jobs
from .features import (ABLATION_MODES, ACTIONS, OBS, LiveFeedbackBuffer, build_suffix_features,
                       extract_causal_feedback_from_df, quat_omega_from_pair)
from .harvest_paired import harvest, main as harvest_main
from .model import (EF_KEYS, ExecutionFeedbackAdapter, attach_execution_feedback_adapter,
                    load_ef_adapter, sample_actions_batch_with_ef, sample_actions_with_ef, save_ef_adapter)
from .train_commit_vla import combined_loss, export_wise, get_datapoint, training_features


class Env:
    _pelvis_id = 0
    spec = {"prompt": "Move the box"}
    last_cmd = None
    step_50hz = 0

    def __init__(self):
        self.mjData = NS(qpos=np.r_[np.zeros(3), 1., 0., 0., 0.], xpos=np.ones((1, 3)), xmat=np.ones((1, 9)))
        self.frame = np.zeros((376, 672, 3), np.uint8)

    def get_flat_state43(self):
        return self.q

    def get_state_dict(self):
        return {"projected_gravity": self.gravity}

    def render_ego_rgb(self):
        return self.frame

    def get_gr00t_obs(self):
        return {"_raw_ego_rgb": self.frame}

    def step(self, action, render_obs):
        self.step_50hz += 1
        self.last = action[0]


class Judge:
    stop = None
    completed_steps = 0

    def update(self, env):
        if env.step_50hz == 41:
            self.stop = "success" if env.preferred else "timeout"
        if env.step_50hz == 11:
            env.preferred = env.last != 10


class Head(nn.Module):
    num_inference_timesteps = 4
    action_dim = 66

    def __init__(self):
        super().__init__()
        self.state_encoder = nn.Identity()
        self.action_encoder = nn.Identity()

    def forward(self, backbone_output, action_input):
        state = self.state_encoder(backbone_output)
        return {"output": state + self.action_encoder(action_input["tokens"])}


class PilotEnv(PhysicsEnv):
    last_cmd = None

    def get_state_dict(self):
        return {"projected_gravity": np.zeros(3)}

    def step(self, action, render_obs):
        self.step_50hz += 1
        self.mjData.qpos[2] += float(action[2])
        if self.step_50hz == 11:
            self.mjData.qpos[0] = action[0]
        if self.step_50hz == 21:
            self.mjData.qpos[1] = action[1]


class PilotJudge(PhysicsJudge):
    def update(self, env):
        if env.step_50hz == 31:
            self.stop = "success" if tuple(env.mjData.qpos[:2]) == (1., 0.) else "timeout"


class LocalTests(TestCase):
    def setUp(self):
        torch.manual_seed(8)
        rng = np.random.default_rng(2)
        self.df = pd.DataFrame({k: list(rng.normal(size=(26, n)).astype("f"))
                                for k, n in zip(OBS + ACTIONS, [43, 4, 3, 64, 1, 1])})
        self.df[OBS[1]] = self.df[OBS[1]].map(lambda q: q / np.linalg.norm(q))
        self.env = Env()
        self.env.q, self.env.gravity = np.zeros(43), np.zeros(3)
        self.state = torch.randn(3, 1, 8)
        self.ef = dict(zip(EF_KEYS, (torch.randn(3, 92), torch.randn(3, 10, 66), torch.ones(3, 10),
                                     torch.randn(3, 3), torch.randn(3, 40, 66), torch.ones(3, 40), torch.rand(3))))

    def test_causal(self):
        for t in (0, 3, 15):
            expected = extract_causal_feedback_from_df(self.df, t)
            poisoned = self.df.copy()
            poisoned.loc[t+1:] = np.nan
            poisoned.loc[t, list(ACTIONS)] = np.nan
            got = extract_causal_feedback_from_df(poisoned, t)
            for k, x in got.items():
                self.assertTrue(np.isfinite(x).all())
                np.testing.assert_array_equal(x, expected[k])
            self.assertEqual(got["hist_mask"].sum(), min(t, 10))
            if t:
                np.testing.assert_array_equal(got["act_hist"][-1], np.concatenate(self.df.loc[t-1, list(ACTIONS)].values))
        base = training_features(self.df, 10)
        self.assertEqual((base["suffix_mask"].sum(), base["has_delta_label"], base["sample_weight"]), (0, 0, 1))

    def test_live_parity(self):
        buf, env = LiveFeedbackBuffer(), self.env
        self.df["commit_track_err"] = [np.array([np.sqrt(29), .1*min(i, 10), 1]) for i in range(26)]
        for t, row in self.df.iterrows():
            env.q, env.mjData.qpos[3:7], env.gravity = (row[k] for k in OBS)
            env.last_cmd = NS(q_target=np.r_[env.q[:22], env.q[29:36]] + 1.)
            env.mjData.xpos[0, 0] = t*.1
            buf.push_obs(env)
            live = buf.get_features(None, 0)
            for key, value in extract_causal_feedback_from_df(self.df, t).items():
                np.testing.assert_allclose(live[key], value, atol=1e-6, rtol=0)
            buf.push_action(np.concatenate([row[k] for k in ACTIONS]))

    def test_omega_and_boundaries(self):
        q = np.array([np.cos(.07), 0., 0., np.sin(.07)])
        np.testing.assert_allclose(quat_omega_from_pair([1, 0, 0, 0], -q), [0, 0, 7])
        for t in (0, 40, -1):
            self.assertFalse(any(np.any(x) for x in build_suffix_features(np.ones((40, 66)), t)))
        with self.assertRaises(ValueError):
            build_suffix_features(np.ones((39, 66)), 10)

    def test_hooks_roundtrip_and_flow(self):
        head = Head()
        inputs = dict(**self.ef, tokens=torch.randn(3, 40, 8))
        before = head(self.state, inputs)["output"]
        adapter = ExecutionFeedbackAdapter(8, hidden_dim=6).eval()
        attach_execution_feedback_adapter(head, adapter)
        self.assertTrue(torch.equal(before, head(self.state, inputs)["output"]))
        with torch.no_grad():
            for module in (adapter.hist_proj, adapter.vel_mlp, adapter.suffix_mlp):
                module[-1].weight.normal_()
        ds, da, pred = adapter(self.state, **self.ef)
        expected = head(self.state, inputs)["output"]
        self.assertTrue(torch.equal(expected, (self.state + ds) + (inputs["tokens"] + da)))

        single = {k: v[:1] for k, v in self.ef.items()}
        ds, da, pred = adapter(self.state[:1], **single)
        expected = (self.state[:1] + ds) + (inputs["tokens"][:1] + da)
        def sample(obs, init_noise):
            state = head.state_encoder(self.state[:1])
            for _ in range(4):
                out = state + head.action_encoder(inputs["tokens"][:1])
                self.assertTrue(torch.equal(out, expected))
            return out, {}
        chunk, advantage = sample_actions_with_ef(NS(ah=head, sample_flow_chunks=sample), {}, single)
        self.assertTrue(torch.equal(chunk, expected[0]))
        self.assertEqual(advantage, pred[0].item())
        self.assertTrue(torch.equal(head.action_encoder(inputs["tokens"]), inputs["tokens"]))
        with tempfile.TemporaryDirectory() as tmp:
            save_ef_adapter(adapter, tmp)
            loaded = load_ef_adapter(tmp, "cpu")
            for x, y in zip((ds, da, pred), loaded(self.state[:1], **single)):
                self.assertTrue(torch.equal(x, y))

    def test_modes_gradients_and_dropout(self):
        modes = dict(none="", vel_only="v", hist_only="h", suffix_only="s", vel_suffix="vs",
                     causal_fb="vh", full="vhs", shuffled_hist="vhs")
        for mode in ABLATION_MODES:
            adapter = ExecutionFeedbackAdapter(8, mode, 0, 0, 0, 6)
            ds, da, pred = adapter(self.state, **self.ef)
            self.assertFalse(ds.any() or da.any())
            out = dict(action_loss=ds.sum()+da.sum(), action_mask=torch.ones(3, 1, 1), pred_delta_adv=pred)
            batch = dict(sample_weight=torch.ones(3), has_delta_label=torch.zeros(3), delta_label=torch.ones(3))
            combined_loss(out, batch, .2).backward()
            for module, name in zip((adapter.vel_mlp, adapter.hist_proj, adapter.suffix_mlp, adapter.adv_head), "vhsa"):
                active = any(p.grad is not None and p.grad.abs().max() > 0 for p in module.parameters())
                self.assertEqual(active, name in modes[mode], (mode, name))
        with torch.no_grad():
            adapter.hist_proj[-1].weight.normal_()
            shuffled = adapter(self.state, **self.ef)[0]
            adapter.ablation_mode = "full"
            aligned = adapter(self.state, **self.ef)[0]
            self.assertFalse(torch.equal(shuffled, aligned))
            torch.testing.assert_close(shuffled, aligned.roll(1, 0))
            adapter.p_drop_hist = 1
            self.assertFalse(adapter(self.state, **self.ef)[0].any())

    def test_weighted_huber(self):
        pred = torch.tensor([2., 0.], requires_grad=True)
        output = dict(action_loss=torch.tensor([1., 3.])[:, None, None], action_mask=torch.ones(2, 1, 1),
                      pred_delta_adv=pred)
        batch = dict(sample_weight=torch.tensor([1., 3.]), has_delta_label=torch.tensor([1., 0.]),
                     delta_label=torch.tensor([-1., 1.]))
        loss = combined_loss(output, batch, .2)
        self.assertAlmostEqual(loss.item(), 3., places=5)
        loss.backward()
        torch.testing.assert_close(pred.grad, torch.tensor([.2, 0.]))

    def test_branch_to_parquet(self):
        env = self.env
        plan = np.broadcast_to(np.arange(40, dtype="f")[:, None], (40, 66))
        def query(steerer, obs, seed, tick):
            return (plan if not tick else plan + 100), None
        def restore(e, snap):
            e.step_50hz = snap.tick
            return (deepcopy(snap.judge),)
        snapshots = NS(capture_snapshot=lambda e, j, *args: NS(tick=e.step_50hz, judge=deepcopy(j)),
                       restore_snapshot=restore, state_hash=lambda e: str(e.step_50hz))
        job = dict(task_id="T", scene_idx=1, rec_name="rec", pert_seed=0, seed=2)
        log = StringIO()
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict("sys.modules", {"coevodagger.det_snapshot": snapshots}), \
                mock.patch("commit_vla.harvest_paired.policy_query", query):
            folder = Path(tmp) / "episodes/shard_00"
            folder.mkdir(parents=True)
            harvest(env, Judge(), None, job, NS(branch_ticks=[10], max_branches_per_ep=4, use_cont30=True), log, folder)
            self.assertEqual(json.loads(log.getvalue())["delta"], -1)
            dest = Path(tmp) / "dataset"
            with mock.patch("sys.argv", ["harvest", "--build-only", "--out-dir", tmp, "--dataset-out-dir", str(dest)]):
                harvest_main()
            df = pd.read_parquet(dest / "data/chunk-000/episode_000000.parquet")
            self.assertEqual(json.loads((dest / "meta/info.json").read_text())["total_frames"], len(df))
            self.assertEqual(df.commit_has_delta_label.sum(), 10)
            np.testing.assert_array_equal(df.commit_sample_weight.iloc[10:20], 3.)
            self.assertEqual(df.at[10, ACTIONS[0]][0], 100)
            df.at[10, ACTIONS[0]] = np.full(64, np.nan)
            f = training_features(df, 10)
            np.testing.assert_array_equal(f["suffix_66"][:30], plan[10:])
            self.assertEqual((f["suffix_mask"].sum(), f["age_norm"], f["delta_label"]), (30, .25, -1))

    def test_gate_windows_and_rechecks(self):
        plan = np.zeros((40, 66), np.float32)
        plan[10:, 0] = 1
        plan[20:, 0] = 1.03125
        fresh = np.zeros_like(plan)
        m = plan_metrics(plan, fresh, 20)
        self.assertAlmostEqual(m["alpha"], -32.)
        self.assertAlmostEqual(m["step_norm"], .03125)
        for mode, ages in (("pr_gate_r1", [0, 10, 20, 10, 10]), ("learned_gate", [0, 10, 20, 30, 0])):
            env = deepcopy(self.env)
            predictions = [(plan, 1.)] + [(fresh, 1.)] * 4
            with mock.patch("commit_vla.eval_commit_vla.policy_query", side_effect=predictions) as query:
                evaluate(env, Rollout(env, Judge()), None, 4, mode, True, 0.)
            self.assertEqual([c.args[3] for c in query.call_args_list], [0, 10, 20, 30, 40])
            self.assertEqual([40*c.args[4]["age_norm"] for c in query.call_args_list], ages)

    def test_sharding_noise_and_falls(self):
        manifest = {"T": [dict(rec_name=str(i//2)) for i in range(20)]}
        train, held = ([j[2] for j in scene_jobs(manifest, None, 99, s)] for s in ("harvest", "train_raw"))
        self.assertEqual(len(set(train + held)), 10)
        self.assertFalse(set(train) & set(held))
        steerer = NS(ah=Head(), dtype=torch.float32, sample_flow_chunks=lambda obs, init_noise: (init_noise.numpy(), {}))
        def query(t):
            return policy_query(steerer, {}, 4, t)[0]
        first = query(40)
        self.assertFalse(np.array_equal(first, query(10)))
        np.testing.assert_array_equal(first, query(40))
        self.env.mjData.xpos[0, 2] = .39
        run = Rollout(self.env, Judge())
        for _ in range(24):
            run.advance(self.env, np.zeros(66))
        self.assertFalse(run.phys_fell)
        result = evaluate(self.env, run, steerer, 4, "fixed10", False, 0.)
        self.assertTrue(result["phys_fell"])
        self.assertEqual(result["policy_calls"], 2)

    def test_batched_ef_parity(self):
        head = Head()
        adapter = ExecutionFeedbackAdapter(8, hidden_dim=6).eval()
        with torch.no_grad():
            adapter.vel_mlp[-1].weight.normal_()
            adapter.suffix_mlp[-1].weight.normal_()
        attach_execution_feedback_adapter(head, adapter)
        single = {k: v[:1] for k, v in self.ef.items()}
        noise = torch.randn(3, 40, 66)
        for batched_state in (False, True):
            def sample(obs, init_noise, num_particles=1):
                state = self.state[:1].expand(num_particles if batched_state else 1, -1, -1)
                tokens = head.state_encoder(state) + head.action_encoder(init_noise[:, :, :8])
                return torch.cat((tokens, init_noise[:, :, 8:]), -1).numpy(), {}

            steerer = NS(ah=head, sample_flow_chunks=sample)
            chunks, adv = sample_actions_batch_with_ef(steerer, {}, single, noise)
            for n, chunk in zip(noise, chunks):
                serial, pred = sample_actions_with_ef(steerer, {}, single, n[None])
                np.testing.assert_allclose(chunk, serial, atol=1e-5)
                self.assertAlmostEqual(adv, pred, places=5)

    def test_eval_pr_reset_and_replicas(self):
        plan = np.zeros((40, 66), "f")
        plan[10:, 0] = 1
        with mock.patch.object(ev, "policy_query", side_effect=[(plan, None)]+[(plan*0, None)]*4):
            result = evaluate(self.env, Rollout(self.env, Judge()), None, 4, "fixed10", False, 0.)
        self.assertEqual((result["reset_frac"], result["pr_reset_frac"]), (1., .25))
        self.assertAlmostEqual(result["step_norm_mean"], .25)
        keys = ("task", "rec", "nom")
        self.assertEqual(ev.trial_seed(*keys, 0), ev.det_seed(*keys))
        self.assertEqual(ev.trial_seed(*keys, 2), ev.det_seed(*keys, "replica", 2))
        self.assertNotEqual(ev.trial_seed(*keys, 1), ev.trial_seed(*keys, 2))

    def test_backtrack_spine_parity(self):
        env = PilotEnv()
        head = Head()
        adapter = ExecutionFeedbackAdapter(66, hidden_dim=6).eval()
        with torch.no_grad():
            adapter.suffix_mlp[-1].weight.normal_()
        attach_execution_feedback_adapter(head, adapter)

        def sample(obs, init_noise):
            state = head.state_encoder(torch.zeros(1, 1, 66))
            return (state + head.action_encoder(init_noise)).numpy(), {}

        steerer = NS(ah=head, device="cpu", dtype=torch.float32, sample_flow_chunks=sample)
        with mock.patch.object(env, "step", wraps=env.step) as step:
            expected = evaluate(env, Rollout(env, PilotJudge(env)), steerer, 42, "fixed10", True, 0.)
            digest = bt.state_hash(env)
            executed = [c.args[0] for c in step.call_args_list]
        env.reset()
        run = Rollout(env, PilotJudge(env))
        decisions, actions = bt.run_spine(env, run, steerer, 42, True)
        np.testing.assert_array_equal(actions, executed)
        self.assertEqual(digest, bt.state_hash(env))
        self.assertEqual((run.judge.stop, run.phys_fell), (expected["official_stop"], expected["phys_fell"]))
        self.assertEqual(len(decisions), expected["policy_calls"])
        self.assertIsNotNone(decisions[1].pred_adv)

    def test_backtrack_anchors_candidates_and_repro(self):
        ds = [NS(tick=i*10, vel_norm=float(i >= 7), prior=None if not i else True, prior_age=10,
                 metrics=dict(alpha=0., step_norm=1., hand_diff=float(i)) if i else None)
              for i in range(14)]
        self.assertEqual([d.tick for d in bt.select_causal_anchors(ds)], [10, 70, 110])
        env = PilotEnv()
        fail_noise = torch.randn(1, 40, 66, generator=torch.Generator().manual_seed(
            ev.det_seed("abs_noise", 42, 20, "rep", 2)))

        def sample(obs, init_noise, num_particles=1):
            out = np.zeros((num_particles, 40, 66), "f")
            out[:, 10:, 0] = 1.
            if torch.equal(init_noise, fail_noise):
                out[:, 0, 1] = 1.
            return out, {}

        steerer = NS(ah=Head(), dtype=torch.float32, sample_flow_chunks=sample)
        job = dict(task_id="T", seed=42)
        args = NS(ef_adapter_dir=None, max_sim_ticks_per_spine=12000, control_success_rate=0.,
                  search_all_anchors=False, save_bundles=False)
        row = bt.harvest(env, PilotJudge, steerer, job, None, args)
        self.assertTrue(row["failed"] and row["replay_verified"])
        self.assertEqual((row["anchor_tick"], row["winner"]), (10, "cont_e10"))
        candidates = row["anchors"][0]["candidates"]
        self.assertEqual(len(candidates), 8)
        winner = candidates[1]
        self.assertEqual((winner["rep_successes"], winner["rep_trials"], winner["q_hat"]), (2, 3, .6))
        env.reset()
        ds, _ = bt.run_spine(env, Rollout(env, PilotJudge(env)), steerer, 42, False)
        rows, _, _ = bt.evaluate_anchor(env, steerer, ds[0], 42, False, row, 12000)
        self.assertEqual(len(rows), 7)
        self.assertNotIn("cont_e10", [c["cand_name"] for c in rows])
        args.max_sim_ticks_per_spine = row["ticks"] + 3
        short = bt.harvest(env, PilotJudge, steerer, job, None, args)
        cut = short["anchors"][0]["candidates"][1]
        self.assertTrue(cut["trials"][0]["censored"])
        self.assertEqual((cut["rep_trials"], cut["q_hat"], short["sim_ticks_used"]), (0, .5, args.max_sim_ticks_per_spine))
        with tempfile.TemporaryDirectory() as tmp, mock.patch("sys.stdout", new_callable=StringIO) as out:
            (Path(tmp)/"backtrack_00.jsonl").write_text(json.dumps(row)+"\n"+json.dumps(short))
            with mock.patch("sys.argv", ["backtrack", "--summarize", "--out-dir", tmp]):
                bt.main()
            report = json.loads(out.getvalue())
            self.assertEqual((report["repair_rate"], report["native_fixed10"], report["replay_mismatches"]), (.5, 1, 0))
            self.assertGreater(report["censored_rate"], 0)

    def test_backtrack_intermediate_boundaries_and_lerobot(self):
        class Goal(PhysicsJudge):
            def update(self, env):
                if env.step_50hz == 51:
                    self.stop = "success" if env.mjData.qpos[2] > .8 else "timeout"

        def sample(obs, init_noise, num_particles=1):
            out = np.zeros((num_particles, 40, 66), "f")
            out[:, 10:, 0] = 1.
            if obs["tick"] == 10:
                out[:, 20, 2] = .123
            return out, {}

        env = PilotEnv()
        env.spec["prompt"] = "Move"
        env.render_ego_rgb = lambda: self.env.frame
        steerer = NS(ah=Head(), dtype=torch.float32, sample_flow_chunks=sample)
        job = dict(task_id="T", scene_idx=1, rec_name="rec", pert_seed=0, seed=42)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = NS(ef_adapter_dir=None, max_sim_ticks_per_spine=12000, control_success_rate=1.,
                      search_all_anchors=False, save_bundles=True, out_dir=root, shard_idx=0)
            row = bt.harvest(env, Goal, steerer, job, None, args, max_anchors=2)
            self.assertEqual((row["winner"], row["anchor_tick"], row["replay_verified"]), ("orig_e30", 10, True))
            episode = root / "episodes/shard_00/42.npz"
            with np.load(episode) as z, np.load(root/"paired_losers/shard_00/42.npz") as loser:
                self.assertNotIn("loser_chunk_40x66", z)
                fresh = loser["loser_chunk_40x66"]
                prior = sample(dict(tick=0), None)[0][0]
                for t, plan, age in ((10, prior, 10), (20, fresh, 10), (30, fresh, 20), (40, fresh, 30)):
                    suffix, mask, norm = build_suffix_features(plan, age)
                    np.testing.assert_array_equal(z["commit_suffix_66"][t], suffix)
                    np.testing.assert_array_equal(z["commit_suffix_mask"][t], mask)
                    self.assertEqual(z["commit_suffix_age"][t], norm)
                np.testing.assert_array_equal(z[ACTIONS[0]][10:40], fresh[:30, :64])
                expected = np.zeros(51, "f")
                expected[[10, 20, 30]] = np.clip(np.exp((z["q_hat"]-z["q_base"])/.3), 1., 3.)
                np.testing.assert_array_equal(z["commit_anchor_weight"], expected)
                np.testing.assert_array_equal(z["commit_sample_weight"], 1.)
                np.testing.assert_array_equal(np.flatnonzero(z["commit_has_delta_label"]), [20, 30])
                np.testing.assert_array_equal(z["commit_delta_label"][[20, 30]], 1.)

            env.mjModel.qpos0[2] = .9
            control = bt.harvest(env, Goal, steerer, dict(job, seed=43, pert_seed=1), None, args)
            self.assertTrue(control["control"] and control["replay_verified"])
            with np.load(episode.with_name("43.npz")) as z:
                np.testing.assert_array_equal(z["commit_anchor_weight"], 0.)
                np.testing.assert_array_equal(np.flatnonzero(z["commit_has_delta_label"]), [10])
                np.testing.assert_array_equal(z["commit_delta_label"], 0.)
            self.assertFalse((root/"paired_losers/shard_00/43.npz").exists())
            episode.with_name("duplicate.npz").symlink_to(episode)
            dest = root / "dataset"
            with mock.patch("sys.argv", ["bt", "--build-only", "--out-dir", tmp, "--dataset-out-dir", str(dest)]):
                bt.main()
            info = json.loads((dest/"meta/info.json").read_text())
            self.assertEqual((info["codebase_version"], info["total_episodes"]), ("v2.1", 2))
            df = pd.read_parquet(dest/"data/chunk-000/episode_000000.parquet")
            np.testing.assert_array_equal(df.commit_anchor_weight, expected)
            self.assertEqual(training_features(df, 20)["anchor_weight"], expected[20])
            self.assertEqual(training_features(df, 30)["suffix_66"][0, 2], np.float32(.123))

    def test_anchor_loss_and_oversample(self):
        values = torch.full((3, 40, 2), 100.)
        values[0, :10], values[1, :10] = 2., 6.
        output = dict(action_loss=values, action_mask=torch.ones_like(values), pred_delta_adv=torch.zeros(3))
        batch = dict(sample_weight=torch.ones(3), has_delta_label=torch.zeros(3), delta_label=torch.zeros(3))
        legacy = combined_loss(output, batch, .2)
        batch["anchor_weight"] = torch.tensor([1., 3., 0.])
        self.assertTrue(torch.equal(combined_loss(output, batch, .2, 0.), legacy))
        with mock.patch("torch.distributed.is_initialized", return_value=True), mock.patch(
                "torch.distributed.nn.functional.all_reduce", side_effect=lambda x: x) as reduce:
            loss = combined_loss(output, batch, .2, .25)
        torch.testing.assert_close(reduce.call_args.args[0][4:], torch.tensor([400., 80.]))
        torch.testing.assert_close(loss, legacy + 1.25)
        self.assertEqual(training_features(self.df, 0)["anchor_weight"], 0.)
        self.df["commit_anchor_weight"] = 0.
        self.df.loc[[10, 20], "commit_anchor_weight"] = 2.
        extra, first = Path("R2").resolve(), Path("R1").resolve()
        args = NS(anchor_oversample_prob=1., synth_base_suffix=True, synth_stale_prob=.2)
        for path in (extra, first):
            ds = NS(episode_loader=NS(dataset_path=path))
            result = get_datapoint(ds, self.df, 0, datapoint=lambda ds, df, t: dict(t=t),
                                   args=args, harvest_dirs={first, extra}, extra_harvest=extra)
            self.assertIn(result["t"], (10, 20) if path == extra else (0,))
            self.assertEqual(result["anchor_weight"], 2. if path == extra else 0.)

    def test_diagnostic_primitives_and_features(self):
        rng = np.random.default_rng(9)
        fresh = rng.normal(size=(40, 66)).astype("f")
        for category, keys in (("Lower-Body-Control", ("leg_push", "step_fwd")),
                               ("Postural-Adaptation", ("bend_bi", "step_fwd")),
                               ("Bimanual-Coordination", ("bend_bi", "push_fwd")),
                               ("Whole-Body-Coordination", ("push_fwd", "step_fwd"))):
            specs = diag.teacher_specs_for_task(category+"/task1")
            self.assertEqual([s.basis_key for _, s in specs], ["psi_"+k for k in keys])
            for _, spec in specs:
                basis = {spec.basis_key: np.full((60, 64), .1, "f")}
                chunk = diag.build_teacher_chunk(spec, fresh, basis)
                self.assertEqual(chunk.shape, (40 if spec.basis_key == "psi_leg_push" else 30, 66))
                np.testing.assert_array_equal(chunk[:, 64:], fresh[:len(chunk), 64:])
                np.testing.assert_array_equal(chunk[:, :64]*16, np.round(chunk[:, :64]*16))
        for prior, age in ((None, 0), (fresh, 10)):
            d = NS(fresh=fresh, prior=prior, prior_age=age, vel_norm=.4,
                   metrics=plan_metrics(prior, fresh, age) if age else None)
            orig = diag.candidate_features(d, "orig_10", fresh[:10], 10)
            other = diag.candidate_features(d, "teacher_a", chunk, len(chunk))
            self.assertEqual(orig["diff_from_orig_l2"], 0.)
            self.assertGreater(other["diff_from_orig_l2"], 0.)
            self.assertEqual(other["has_prior"], int(age > 0))
            self.assertTrue(np.isfinite(list(other.values())).all())

    def test_recoverability_selection(self):
        def trials(wins, start):
            return [dict(success=i < wins, phys_fell=False, censored=False, rep=start+i) for i in range(3)]

        rows = []
        for i in range(20):
            candidates = {}
            for name in diag.GROUPS["all_candidates"]:
                win = name == "resample1_10"
                candidates[name] = dict(features=dict(signal=int(win)), sel_trials=trials(3*win, 10),
                                        ver_trials=trials(3*win, 20))
            rows.append(dict(task_id="T", rec_name=str(i//2), failed=True, candidates=candidates))
        planted = diag.select_unbiased_and_summarize(rows, [])["part1"]["RESIDUAL_FAILURES"]
        self.assertEqual(planted["recordings"], 10)
        for key in ("same_horizon_native", "all_native"):
            self.assertEqual(planted[key]["delta_held_out"], 1.)
            self.assertEqual(planted[key]["ci95"], [1., 1.])
            self.assertGreaterEqual(planted[key]["recovered_pct"], 80)
        for i, row in enumerate(rows):
            for j, c in enumerate(row["candidates"].values()):
                c.update(sel_trials=trials((i+j)%4, 10), ver_trials=trials(3*((i//2+j)%2), 20))
        noise = diag.select_unbiased_and_summarize(rows, [])["part1"]["ALL"]["all_native"]
        self.assertGreater(noise["q_sel_best"], noise["q_ver_orig"])
        self.assertAlmostEqual(noise["delta_held_out"], 0.)
        for name, c in rows[0]["candidates"].items():
            c.update(sel_trials=trials(2, 10), ver_trials=trials(0 if name == "orig_10" else 3, 20))
        tied = diag.select_unbiased_and_summarize(rows[:1], [])["part1"]["ALL"]
        self.assertEqual(tied["all_candidates"]["q_ver_best"], 0.)
        self.assertEqual(tied["teacher_incremental"]["delta_held_out"], 0.)
        teacher = rows[0]["candidates"]["teacher_a"]
        teacher["sel_trials"] = trials(3, 10)
        advantage = diag.select_unbiased_and_summarize(rows[:1], [])["part1"]["ALL"]["teacher_incremental"]
        self.assertEqual(advantage["delta_held_out"], 1.)
        teacher["ver_trials"] = trials(3, 10)
        with self.assertRaisesRegex(ValueError, "disjoint"):
            diag.select_unbiased_and_summarize(rows, [])

        candidates = {name: dict(sel_trials=[], ver_trials=trials(n, 20))
                      for name, n in zip(diag.SURVIVAL, (0, 1, 3, 1, 2))}
        candidates["fresh_10"]["ver_trials"][0]["phys_fell"] = True
        for t in candidates["resample2_10"]["ver_trials"]:
            t["success"] = t["rep"] != 20
        report = diag.select_unbiased_and_summarize([], [dict(task_id="T", candidates=candidates)])["part2"]["ALL"]
        self.assertEqual([report[k] for k in diag.SURVIVAL], [0., 1/3, 1., 1/3, 2/3])
        self.assertEqual((report["phys_falls"], report["mean_single_resample_10"]), (1, .5))
        self.assertEqual((report["best_of_2_resample_10"], report["resample_union_10"]), (2/3, 1.))

    def test_diagnostic_executors(self):
        env = PilotEnv()

        def sample(obs, init_noise, num_particles=1):
            chunks = np.zeros((num_particles, 40, 66), "f")
            chunks[:, 10:, 0] = 1.
            return chunks, {}

        steerer = NS(ah=Head(), dtype=torch.float32, sample_flow_chunks=sample)
        for mode in ("fixed10", "pr_gate_r1"):
            env.reset()
            expected = evaluate(env, Rollout(env, PilotJudge(env)), steerer, 42, mode, False, 0.)
            digest = bt.state_hash(env)
            env.reset()
            ds, spine = diag.run_spine_mode(env, Rollout(env, PilotJudge(env)), steerer, 42, mode, False)
            self.assertEqual((spine["official_stop"], bt.state_hash(env)), (expected["official_stop"], digest))
            plan = ds[0].fresh
            trial = diag.rollout_with_executor(env, steerer, ds[0], plan[:10], plan, 10, 42, False, 20, mode)
            self.assertEqual(trial["success"], mode == "pr_gate_r1")
            self.assertEqual(bt.state_hash(env), digest)

    def test_wise(self):
        with tempfile.TemporaryDirectory() as tmp:
            base, tuned, out = (Path(tmp) / x for x in ("base", "tuned", "out"))
            for path, value in ((base, 1.), (tuned, 3.)):
                path.mkdir()
                (path / "statistics.json").write_bytes(b"{}\n")
                save_file({"action_head.model.weight": torch.tensor([value])}, path / "model.safetensors")
            save_ef_adapter(ExecutionFeedbackAdapter(8, hidden_dim=6), tuned)
            export_wise(base, tuned, out, NS(lora_r=0, lora_alpha=32, alpha_vlm=1., alpha_cond=.5, alpha_dit=.25))
            self.assertEqual(load_file(out / "model.safetensors")["action_head.model.weight"].item(), 1.5)
            for name in ("statistics.json", "ef_adapter.safetensors", "ef_adapter_config.json"):
                self.assertEqual((out / name).read_bytes(), (tuned / name).read_bytes())

    def test_vel_suffix_scale_and_synth_suffix(self):
        adapter = ExecutionFeedbackAdapter(8, "vel_suffix", 0, 0, 0, 6, suffix_scale=20.0, use_track_err=False).eval()
        ds0, da0, _ = adapter(self.state, **self.ef)
        self.assertFalse(ds0.any() or da0.any())
        with torch.no_grad():
            adapter.vel_mlp[-1].weight.normal_()
            adapter.suffix_mlp[-1].weight.normal_()
        ef_trk = dict(self.ef, track_err=self.ef["track_err"] + 5.0)
        ds1, da1, _ = adapter(self.state, **self.ef)
        ds2, da2, _ = adapter(self.state, **ef_trk)
        self.assertTrue(torch.equal(ds1, ds2))  # use_track_err=False removes domain-flag shift
        adapter.suffix_scale = 1.0
        _, da_unscaled, _ = adapter(self.state, **self.ef)
        torch.testing.assert_close(da1, da_unscaled * 20.0)
        adapter.suffix_scale = 20.0
        with tempfile.TemporaryDirectory() as tmp:
            save_ef_adapter(adapter, tmp)
            reloaded = load_ef_adapter(tmp, "cpu")
            self.assertEqual((reloaded.suffix_scale, reloaded.use_track_err), (20.0, False))
            self.assertTrue(torch.equal(da1, reloaded(self.state, **self.ef)[1]))
        np.random.seed(0)
        seen_zero, seen_valid = False, False
        for t in (0, 10, 20, 25):
            for _ in range(12):
                f = training_features(self.df, t, synth_base_suffix=True, stale_prob=0.25)
                self.assertEqual(f["suffix_66"].shape, (40, 66))
                self.assertTrue(np.isfinite(f["suffix_66"]).all())
                seen_zero |= (f["suffix_mask"].sum() == 0)
                seen_valid |= (f["suffix_mask"].sum() > 0)
        self.assertTrue(seen_zero and seen_valid)


class BasinBridgeTests(TestCase):
    def test_distance(self):
        from . import pilot_basin_bridge as b
        q = np.array([1., 0., 0., 0.])
        topo = NS(joints={0: (0,), 1: (1,), 2: (2,), 3: (3,)}, ancestors={7: {0}, 8: {1}})
        a = NS(pelvis_pos=np.zeros(3), pelvis_quat=q, ee_pos=np.zeros((4, 3)), robot_qpos=np.zeros(2),
               pelvis_linvel=np.zeros(3), pelvis_angvel=np.zeros(3), body_qvel=np.zeros(2),
               scene_joints={0: np.r_[0., 0., 0., q], 1: q, 2: np.zeros(1), 3: np.zeros(1)}, contacts=set())
        t = deepcopy(a)
        t.contacts = {(1, 7), (2, 7)}
        t.scene_joints[1] = -q
        t.scene_joints[2][0] = .011
        t.scene_joints[3][0] = .09
        groups = b.identify_active_scene_joints(a, [t], topo)
        self.assertEqual(groups, ({0, 2, 3}, {1}))
        self.assertEqual(b.quat_geodesic(q, -q), 0)
        c = deepcopy(t)
        c.contacts = {(1, 7), (2, 8)}
        self.assertAlmostEqual(b.phys_distance(c, t, topo, *groups), .025)
        c.scene_joints[1] = np.roll(q, 1)
        self.assertGreater(b.phys_distance(c, t, topo, *groups), .025)

    def test_search_and_summary(self):
        from . import pilot_basin_bridge as b
        env = PilotEnv()
        env._pelvis_id = 4
        indices = NS(BODY29_QPOS_IDX=[0], LH_QPOS_IDX=[1], RH_QPOS_IDX=[2], BODY29_QVEL_IDX=[0])
        with mock.patch.object(b.mj, "mj_name2id", side_effect=[2, 3]):
            topo = b.extract_scene_topology(env, indices)
        run = Rollout(env, PilotJudge(env))
        d = NS(snap=b.capture_snapshot(env, run.judge, [], [], 0, 0), audit=(0, False),
               tick=0, buf=run.buffer, fresh=np.zeros((40, 66), "f"))
        d.fresh[:, 0] = 1
        source = dict(task_id="a", rec_name="one", scene_idx=0, seed=12, tick=0, pert_seed=-1, digest="abc")
        basis = {k: np.zeros((40, 64)) for k in b.BASIS}
        calls = []

        def sample(obs, num_particles=1, init_noise=None, apply_fsq=False):
            calls.append((obs["tick"], num_particles))
            x = np.zeros((num_particles, 40, 66), "f")
            x[:, :, 0] = 1
            x[:, :, 2] = np.arange(num_particles)[:, None]*.0001
            if num_particles == 32:
                x[0, :, 2] = -.1
            return x, {}

        def step(action, render_obs):
            PilotEnv.step(env, action, render_obs)
            if env.step_50hz == 11:
                env.mjData.qpos[0] = float(action[0] > .5)
            env.mjData.xpos[4] = env.mjData.qpos[:3]

        env.step = step
        steerer = NS(ah=NS(action_dim=66), dtype=torch.float32, sample_flow_chunks=sample, policy=None)
        with mock.patch.object(b, "flow_loss_10tick", return_value=1.), mock.patch.object(
                b, "search", wraps=b.search) as search:
            row = b.pilot(env, steerer, d, source, basis, topo)
        self.assertIs(search.call_args_list[1].args[-2], search.call_args_list[2].args[-2])
        self.assertIsNone(search.call_args.args[-1])
        self.assertEqual([row["search"][k]["edges"] for k in b.METHODS[1:]], [32, 80, 80])
        self.assertEqual(row["search"]["R1"]["rejected_falls"], 1)
        self.assertEqual(calls.count((0, 16)), 1)
        for k in ("R2", "R3"):
            self.assertEqual(len({x["seeds"][0] for x in row["search"][k]["finalists"]}), 2)
        for k in ("R3", "orig_L_fsq0"):
            for mode in b.EXEC:
                for t in row["arms"][k][mode]:
                    t["success"] = False
        early = deepcopy(row)
        early.update(pert_seed=0, teacher_solved_during_bridge=True)
        for s in early["selection"].values():
            s["completed_during_bridge"] = True
        early["arms"]["teacher"]["bridge_stop"] = "success"
        early["arms"]["R2"]["bridge_stop"] = "success"
        report = b.summarize_pilot([row, early])
        self.assertEqual(report["all"]["recordings"], 1)
        self.assertEqual(report["all"]["arms"]["R2"]["dual_pass"], .5)
        self.assertEqual(report["handback"]["arms"]["R2"]["dual_pass"], 1)
        self.assertEqual(report["all"]["contrasts_estimate_lo_hi"]["R2-R3"]["dual_pass"], [.5]*3)
        self.assertEqual(report["verdict"], "PAUSE")
        row["search"]["R1"]["rejected_falls"] = 0
        rows = [dict(row, task_id=str(i % 4), rec_name=str(i)) for i in range(20)]
        with mock.patch.object(b, "matched_nn", return_value={"teacher": [2, 2], "demo": [1, 1], "R2": [1, 1]}):
            self.assertEqual(b.summarize_pilot(rows, Path("."))["verdict"], "GO")
        self.assertEqual(b.summarize_pilot([row])["verdict"], "INCONCLUSIVE")
        row["arms"]["R3"] = deepcopy(row["arms"]["R2"])
        self.assertEqual(b.summarize_pilot([row])["verdict"], "NO-GO")
        for trials in (row["selection"][b.BASIS[0]]["trials"], row["qualification"],
                       row["search"]["R2"]["finalists"][1]["trials"], row["arms"]["R2"]["pr_gate_r1"],
                       row["arms"]["R2"]["fixed10"]):
            rep = trials[0]["rep"]
            trials[0]["rep"] = 20
            with self.assertRaises(ValueError):
                b.summarize_pilot([row])
            trials[0]["rep"] = rep

    def test_paired_flow(self):
        from . import pilot_basin_bridge as b
        def head(features, item):
            self.assertEqual(item["action_mask"].sum(), 660)
            return {"loss": torch.randn(1)[0]+torch.rand(1)[0]}

        model = NS(prepare_input=lambda x: (None, x), backbone=lambda x: x, action_head=head)
        policy = NS(_unbatch_observation=lambda obs: [obs], _to_vla_step_data=lambda x: NS(),
                    processor=lambda x: {"action_mask": torch.ones(40, 66)}, model=model,
                    collate_fn=lambda x: {"inputs": x[0]})
        with mock.patch.dict("sys.modules", {"gr00t.data.types": mock.Mock()}):
            obs = dict(video={}, state={}, language={})
            losses = [b.flow_loss_10tick(policy, obs, np.zeros((n, 66)), 17) for n in (30, 10)]
        self.assertEqual(*losses)

    def test_leave_recording_out(self):
        from . import pilot_basin_bridge as b
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"meta").mkdir()
            data = root/"data/chunk-000"
            data.mkdir(parents=True)
            episodes = []
            for i, name in enumerate(("a", "b")):
                episodes.append(json.dumps(dict(task_id="t", episode_index=i, source_recording="raw/"+name)))
                pd.DataFrame({ACTIONS[0]: list(np.full((32, 64), float(i)))}).to_parquet(
                    data/f"episode_{i:06d}.parquet")
            (root/"meta/episodes.jsonl").write_text("\n".join(episodes))
            arms = {k: dict(actions=np.zeros((30, 66))) for k in b.METHODS}
            nn = b.matched_nn([dict(task_id="t", tick=0, rec_name="a", arms=arms)], root)
            np.testing.assert_allclose(list(nn.values()), [[8, np.sqrt(640)]]*5)
