"""Failure-focused fixed10 backtracking on the harvest80 split."""
import argparse
from collections import Counter
from contextlib import nullcontext
from copy import deepcopy
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from coevodagger.det_snapshot import capture_snapshot, restore_snapshot, state_hash
from .eval_commit_vla import Rollout, det_seed, plan_metrics, policy_query, scene_jobs, trial_seed
from .features import ACT_DIM, HORIZON
from .harvest_paired import build_commit_lerobot_dataset, episode_arrays, record_tick
from .model import attach_execution_feedback_adapter, load_ef_adapter, sample_actions_batch_with_ef


def run_spine(env, run, steerer, seed, use_ef, contexts=None):
    decisions, actions = [], []
    plan, age = None, 0
    while not run.judge.stop:
        tick = env.step_50hz
        obs = env.get_gr00t_obs()
        features = run.buffer.get_features(plan, age)
        fresh, pred = policy_query(steerer, obs, seed, tick, features if use_ef else None)
        if fresh.shape != (HORIZON, ACT_DIM):
            raise ValueError(f"Invalid chunk {fresh.shape}")
        decisions.append(SimpleNamespace(
            tick=tick, snap=capture_snapshot(env, run.judge, [], [], len(decisions), tick),
            digest=state_hash(env), buf=deepcopy(run.buffer), audit=(run.bad_ticks, run.phys_fell),
            prior=plan, prior_age=age, fresh=fresh, pred_adv=pred,
            metrics=plan_metrics(plan, fresh, age) if plan is not None else None,
            vel_norm=float(np.linalg.norm(features["vel_feat"]))))
        prior, offset = plan, age
        plan, age = fresh, 0
        for action in plan[:10]:
            if contexts is not None:
                contexts.append((prior, offset+age))
            actions.append(action)
            run.advance(env, action)
            age += 1
            if run.judge.stop:
                break
    return decisions, actions


def can_continue(d):
    return d.prior is not None and 0 < d.prior_age < HORIZON


def select_causal_anchors(decisions, max_anchors=3, min_sep=40):
    chosen, resets, changes, scores = [], [], [], {}
    for i, d in enumerate(decisions):
        m = d.metrics
        resets.append(m is not None and m["step_norm"] > .05 and m["alpha"] < .5)
        if m is None:
            continue
        if not chosen and sum(resets[-3:]) >= 2:
            chosen.append(next((p for p in reversed(decisions[:i]) if can_continue(p)), decisions[i-1]))
        changes.append(abs(d.vel_norm - decisions[i-1].vel_norm))
        changing = changes[-1] > 0 and changes[-1] >= np.median(changes)
        scores[d.tick] = (changing, m["hand_diff"] + m["step_norm"])

    def separated(d):
        return all(abs(d.tick - a.tick) >= min_sep for a in chosen)

    remaining = [d for d in decisions if d.metrics is not None and separated(d)]
    if remaining:
        chosen.append(max(remaining, key=lambda d: scores[d.tick]))
    for d in decisions[1:] + decisions[:1]:
        if separated(d):
            chosen.append(d)
            break
    return chosen[:max_anchors]


def rollout_from_anchor(env, steerer, d, plan, age, commit, seed, use_ef, rep, budget):
    judge, *_ = restore_snapshot(env, d.snap)
    assert state_hash(env) == d.digest, "Anchor restore mismatch"
    run = Rollout(env, judge)
    run.buffer = deepcopy(d.buf)
    run.bad_ticks, run.phys_fell = d.audit
    actions, contexts = [], []
    prior, offset = d.prior, d.prior_age
    while True:
        if plan.shape != (HORIZON, ACT_DIM):
            raise ValueError(f"Invalid chunk {plan.shape}")
        for j, action in enumerate(plan[age:age+min(commit, budget-len(actions))]):
            # A long commitment exposes its own suffix after the first decision window.
            if j == 10:
                prior, offset = plan, 0
            contexts.append((prior, offset+j) if prior is not None and offset+j < HORIZON else (None, 0))
            run.advance(env, action)
            actions.append(action)
            age += 1
            if judge.stop:
                break
        if judge.stop or len(actions) == budget:
            break
        prior, offset = plan, age
        features = run.buffer.get_features(plan, age) if use_ef else None
        plan, _ = policy_query(steerer, env.get_gr00t_obs(), seed, env.step_50hz, features, rep)
        age, commit = 0, 10
    return dict(official_stop=judge.stop, phys_fell=run.phys_fell, ticks=len(actions),
                censored=not judge.stop), actions, contexts


def evaluate_anchor(env, steerer, d, seed, use_ef, spine, budget):
    restore_snapshot(env, d.snap)
    assert state_hash(env) == d.digest, "Anchor restore mismatch"
    noise = torch.stack([torch.randn(HORIZON, steerer.ah.action_dim, dtype=steerer.dtype,
                         generator=torch.Generator().manual_seed(det_seed("root_cand", seed, d.tick, k)))
                         for k in (1, 2, 3)])
    if use_ef:
        features = d.buf.get_features(d.prior, d.prior_age)
        batch = {k: torch.as_tensor(v, device=steerer.device)[None] for k, v in features.items()}
        samples, _ = sample_actions_batch_with_ef(steerer, env._last_obs, batch, noise)
    else:
        samples, _ = steerer.sample_flow_chunks(env._last_obs, num_particles=3, init_noise=noise)
        if samples.shape != (3, HORIZON, ACT_DIM):
            raise ValueError(f"Invalid particles {samples.shape}")
    candidates = []
    if can_continue(d):
        candidates.append(("cont_e10", d.prior, d.prior_age, min(10, HORIZON-d.prior_age)))
    candidates.extend((f"sample{k}_e10", chunk, 0, 10) for k, chunk in enumerate(samples, 1))
    candidates.extend((f"orig_e{n}", d.fresh, 0, n) for n in (20, 30, 40))

    # C1 rep 0 is exactly the already executed suffix, including the prefix fall audit.
    base = dict(official_stop=spine["official_stop"], phys_fell=spine["phys_fell"],
                ticks=spine["ticks"]-d.tick, censored=False)
    success = int(not spine["failed"])
    rows = [dict(cand_name="orig_e10", commit_len=10, trials=[base], rep_trials=1,
                 rep_successes=success, rep_falls=int(base["phys_fell"]), q_hat=(1+success)/3, promoted=False)]
    winners, used = [], 0
    for name, plan, age, commit in candidates:
        if used >= budget:
            break
        trials = []
        wins = falls = 0
        for rep in range(3):
            trial, actions, contexts = rollout_from_anchor(
                env, steerer, d, plan, age, commit, seed, use_ef, rep, budget-used)
            used += trial["ticks"]
            trials.append(trial)
            falls += int(trial["phys_fell"])
            if trial["censored"]:
                break
            wins += int(trial["official_stop"] == "success" and not trial["phys_fell"])
            if rep == 0:
                first = actions, contexts
                if not wins:
                    break
            if used >= budget:
                break
        n = len(trials) - int(trials[-1]["censored"])
        row = dict(cand_name=name, commit_len=commit, trials=trials, rep_trials=n, rep_successes=wins,
                   rep_falls=falls, q_hat=(1+wins)/(2+n), promoted=n == 3 and wins >= 2 and not falls)
        rows.append(row)
        if row["promoted"]:
            winners.append((row, *first))
    return rows, winners, used


def verify_replay_from_tick0(env, judge_cls, offset, prefix, d, repair, winner, q_base, bundle=None,
                             *, contexts, job, is_control=False):
    env.reset(stance_offset_xy_yaw=offset, settle_ticks=30)
    run = Rollout(env, judge_cls(env))
    video = nullcontext()
    rows = []
    if bundle is not None:
        bundle.parent.mkdir(parents=True, exist_ok=True)
        cmd = ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "672x376",
               "-r", "50", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-threads", "2",
               "-pix_fmt", "yuv420p", bundle.with_suffix(".mp4")]
        video = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    actions = prefix + repair
    with video as encoder:
        for tick, (action, context) in enumerate(zip(actions, contexts, strict=True)):
            if tick == d.tick and state_hash(env) != d.digest:
                break
            if encoder is not None:
                rows.append(record_tick(run, action, *context))
                encoder.stdin.write(env.render_ego_rgb().tobytes())
            run.advance(env, action)
            if run.judge.stop:
                break
    if encoder is not None and encoder.returncode:
        raise subprocess.CalledProcessError(encoder.returncode, cmd)
    if env.step_50hz != len(actions) or run.judge.stop != "success" or run.phys_fell:
        if bundle is not None:
            bundle.with_suffix(".mp4").unlink()
        return False
    if bundle is None:
        return True

    tick, name, commit = d.tick, winner["cand_name"], winner["commit_len"]
    cols = episode_arrays(rows, tick, 0.)
    valid, label = cols["commit_has_delta_label"], cols["commit_delta_label"]
    weight = np.zeros(len(rows), np.float32)
    if is_control:
        valid[tick] = can_continue(d)
    else:
        weight[tick:tick+commit:10] = np.clip(np.exp((winner["q_hat"]-q_base)/.3), 1., 3.)
        valid[tick+10:tick+commit:10] = label[tick+10:tick+commit:10] = 1.
        if name == "cont_e10":
            valid[tick] = label[tick] = 1.
        elif name.startswith("sample") and can_continue(d):
            valid[tick], label[tick] = 1., -1.
        losers = bundle.parents[2] / "paired_losers" / bundle.parent.name
        losers.mkdir(parents=True, exist_ok=True)
        np.savez(losers / bundle.name, loser_chunk_40x66=d.fresh, anchor_tick=tick,
                 winner_cand=name, q_hat=winner["q_hat"], q_base=q_base)
    np.savez(bundle, **job, **cols, commit_anchor_weight=weight, branch_tick=tick, prompt=env.spec["prompt"],
             cand_name=name, commit_len=commit, q_hat=winner["q_hat"], q_base=q_base, is_control=is_control)
    return True


def build_backtrack_lerobot_dataset(harvest_dir, out_dataset_dir):
    import pyarrow.parquet as pq

    out = Path(out_dataset_dir)
    weights = {}
    # Feed the frozen R1 converter a stable, deduplicated list without copying videos.
    with TemporaryDirectory() as tmp:
        folder = Path(tmp) / "episodes" / "unique"
        folder.mkdir(parents=True)
        for path in sorted(Path(harvest_dir).resolve().glob("episodes/*/*.npz")):
            with np.load(path) as z:
                key = str(z["task_id"]), str(z["rec_name"]), int(z["pert_seed"])
                if key in weights:
                    continue
                w = z["commit_anchor_weight"]
                if w.shape != z["commit_sample_weight"].shape or w.dtype != np.float32 or not np.isfinite(w).all():
                    raise ValueError(f"Invalid anchor weights in {path}")
                stem = folder / f"{len(weights):08}"
                weights[key] = w
            for ext in (".npz", ".mp4"):
                stem.with_suffix(ext).symlink_to(path.with_suffix(ext))
        build_commit_lerobot_dataset(tmp, out)

    info_path = out / "meta/info.json"
    info = json.loads(info_path.read_text())
    for i, weight in enumerate(weights.values()):
        path = out / info["data_path"].format(episode_chunk=i//info["chunks_size"], episode_index=i)
        table = pq.read_table(path).append_column("commit_anchor_weight", [weight])
        pq.write_table(table, path, compression="zstd")
    info["features"]["commit_anchor_weight"] = dict(dtype="float32", shape=[1], names=None)
    info_path.write_text(json.dumps(info, indent=2) + "\n")


def harvest(env, judge_cls, steerer, job, offset, args, max_anchors=3):
    seed, use_ef = job["seed"], bool(args.ef_adapter_dir)
    env.reset(stance_offset_xy_yaw=offset, settle_ticks=30)
    run = Rollout(env, judge_cls(env))
    spine_contexts = []
    decisions, actions = run_spine(env, run, steerer, seed, use_ef, spine_contexts)
    failed = run.judge.stop != "success" or run.phys_fell
    control = not failed and det_seed("ctrl_spine", seed) % 1000 < round(args.control_success_rate*1000)
    row = dict(**job, failed=failed, control=control, official_stop=run.judge.stop, phys_fell=run.phys_fell,
               ticks=len(actions), sim_ticks_used=len(actions), anchors=[], replay_verified=None)
    if not (failed or control):
        return row
    promoted = []
    anchors = select_causal_anchors(decisions, max_anchors)
    for d in anchors:
        budget = args.max_sim_ticks_per_spine - row["sim_ticks_used"]
        if budget <= 0:
            break
        candidates, winners, used = evaluate_anchor(env, steerer, d, seed, use_ef, row, budget)
        row["sim_ticks_used"] += used
        row["anchors"].append(dict(tick=d.tick, digest=d.digest, metrics=d.metrics, pred_adv=d.pred_adv,
                                   vel_norm=d.vel_norm, candidates=candidates))
        promoted.extend((w, d, repair, ctx, candidates[0]["q_hat"]) for w, repair, ctx in winners)
        if winners and not args.search_all_anchors:
            break
    if control and args.save_bundles:
        d = anchors[0]
        q_base = 2/3
        winner = dict(cand_name="orig_e10", commit_len=10, q_hat=q_base)
        repair, contexts = actions[d.tick:], spine_contexts[d.tick:]
    elif promoted and failed:
        winner, d, repair, contexts, q_base = max(promoted, key=lambda p: (
            p[0]["rep_successes"], p[0]["commit_len"] == 10, -len(p[2])))
        row["winner"] = winner["cand_name"]
        row["anchor_tick"] = d.tick
    else:
        return row
    bundle = None
    if args.save_bundles:
        bundle = args.out_dir / "episodes" / f"shard_{args.shard_idx:02}" / f"{seed}.npz"
    row["replay_verified"] = verify_replay_from_tick0(
        env, judge_cls, offset, actions[:d.tick], d, repair, winner, q_base, bundle,
        contexts=spine_contexts[:d.tick]+contexts, job=job, is_control=control)
    return row


def summarize(root):
    rows = [json.loads(line) for path in sorted(root.glob("backtrack_*.jsonl"))
            for line in path.read_text().splitlines()]
    if not rows:
        raise ValueError("No backtrack spines")
    failed = Counter(r["task_id"] for r in rows if r["failed"])
    repairs = [r for r in rows if r["failed"] and r["replay_verified"]]
    repaired = Counter(r["task_id"] for r in repairs)
    wins = Counter("sample_e10" if r["winner"].startswith("sample") else r["winner"] for r in repairs)
    trials = [t for r in rows for a in r["anchors"] for c in a["candidates"][1:] for t in c["trials"]]
    summary = dict(spines=len(rows), failed_spines=sum(failed.values()), controls=sum(r["control"] for r in rows),
                   phys_falls=sum(r["phys_fell"] for r in rows)+sum(t["phys_fell"] for t in trials),
                   replay_mismatches=sum(r["replay_verified"] is False for r in rows),
                   repair_rate=sum(repaired.values())/sum(failed.values()) if failed else None,
                   per_task={k: dict(failed=n, repaired=repaired[k], rate=repaired[k]/n) for k, n in failed.items()},
                   winners=wins, native_fixed10=wins["cont_e10"]+wins["sample_e10"],
                   long_commit=sum(v for k, v in wins.items() if k.startswith("orig_")),
                   censored_rate=sum(t["censored"] for t in trials)/len(trials) if trials else None,
                   mean_sim_ticks=sum(r["sim_ticks_used"] for r in rows)/len(rows))
    print(json.dumps(summary, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--summarize", action="store_true")
    p.add_argument("--build-only", action="store_true")
    p.add_argument("--dataset-out-dir", type=Path)
    p.add_argument("--max-anchors", type=int, default=3)
    p.add_argument("--runtime-ckpt")
    p.add_argument("--ef-adapter-dir")
    p.add_argument("--tasks", nargs="+")
    p.add_argument("--scenes-per-task", type=int, default=15)
    p.add_argument("--pert-seeds", type=int, nargs="+", default=[-1, 0, 1])
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--max-sim-ticks-per-spine", type=int, default=12000)
    p.add_argument("--control-success-rate", type=float, default=.10)
    p.add_argument("--search-all-anchors", action="store_true")
    p.add_argument("--save-bundles", action="store_true")
    a = p.parse_args()
    if a.summarize:
        return summarize(a.out_dir)
    if a.build_only:
        if not a.dataset_out_dir:
            p.error("--build-only requires --dataset-out-dir")
        return build_backtrack_lerobot_dataset(a.out_dir, a.dataset_out_dir)
    if not a.runtime_ckpt or not 0 <= a.shard_idx < a.num_shards:
        p.error("Provide --runtime-ckpt and a valid shard")
    if min(a.scenes_per_task, a.max_sim_ticks_per_spine, a.max_anchors) < 1 or not 0 <= a.control_success_rate <= 1:
        p.error("Expected positive counts and a control fraction in [0,1]")
    if min(a.pert_seeds) < -1 or len(set(a.pert_seeds)) != len(a.pert_seeds):
        p.error("Expected distinct perturbation seeds >= -1")
    from coevodagger import runtime_bridge as ref

    manifest = ref.locoman_36tasks_env.get_disjoint_36_manifest()
    jobs = [(t, i, r, s) for t, i, r in scene_jobs(manifest, a.tasks, a.scenes_per_task, "harvest")
            for s in a.pert_seeds]
    policy = ref.Gr00tPolicy(embodiment_tag=ref.EmbodimentTag.UNITREE_G1_SONIC,
                             model_path=a.runtime_ckpt, device="cuda:0")
    steerer = ref.Gr00tFlowSteerer(policy)
    if a.ef_adapter_dir:
        attach_execution_feedback_adapter(steerer.ah, load_ef_adapter(a.ef_adapter_dir, steerer.device))
    a.out_dir.mkdir(parents=True, exist_ok=True)
    with (a.out_dir / f"backtrack_{a.shard_idx:02}.jsonl").open("x") as out:
        for task, idx, name, pert in jobs[a.shard_idx::a.num_shards]:
            env = ref.LocoMan36TasksEnv(task, scene_idx=idx, split="train_raw")
            offset = None if pert == -1 else ref.deterministic_stance_perturbation(idx, pert)
            mode = "nom" if pert == -1 else f"pert_seed{pert}"
            job = dict(task_id=task, scene_idx=idx, rec_name=name, pert_seed=pert, seed=trial_seed(task, name, mode))
            row = harvest(env, ref.OfficialJudge, steerer, job, offset, a, a.max_anchors)
            print(json.dumps(row), file=out, flush=True)
            env.close()
            if row["replay_verified"] is False:
                raise RuntimeError(f"Tick-zero replay mismatch for {job}")


if __name__ == "__main__":
    main()
