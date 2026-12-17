"""Paired recoverability and commitment-survival diagnostics on harvest80."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from coevodagger.det_snapshot import capture_snapshot, restore_snapshot, state_hash
from coevodagger.manifest import TARGET_TASKS
from coevodagger.repair_primitives import RepairSpec, synthesize_repair_chunk
from .eval_commit_vla import Rollout, det_seed, plan_metrics, policy_query, scene_jobs, trial_seed
from .features import ACT_DIM, HORIZON
from .harvest_backtrack import can_continue, select_causal_anchors
from .model import attach_execution_feedback_adapter, load_ef_adapter, sample_actions_batch_with_ef

RESAMPLES = ("resample1_10", "resample2_10", "resample3_10")
NATIVE = ("orig_10", "cont_10", *RESAMPLES, "orig_30")
GROUPS = dict(same_horizon_native=("orig_10", *RESAMPLES),
              schedule_only=("orig_10", "cont_10", "orig_30"), all_native=NATIVE,
              teacher_only=("orig_10", "teacher_a", "teacher_b"),
              all_candidates=(*NATIVE, "teacher_a", "teacher_b"))
SURVIVAL = ("fresh_10", "cont_10", "cont_20", *RESAMPLES[:2])


def teacher_specs_for_task(task_id):
    a, b = {
        "Lower-Body-Control": ("psi_leg_push", "psi_step_fwd"),
        "Postural-Adaptation": ("psi_bend_bi", "psi_step_fwd"),
        "Bimanual-Coordination": ("psi_bend_bi", "psi_push_fwd"),
    }.get(task_id.split("/")[0], ("psi_push_fwd", "psi_step_fwd"))
    return [(name, RepairSpec(key, "wb_residual", key, scale=.85, duration=40 if key == "psi_leg_push" else 30))
            for name, key in (("teacher_a", a), ("teacher_b", b))]


def build_teacher_chunk(spec, orig_chunk, wb_basis):
    actions, _ = synthesize_repair_chunk(spec, [orig_chunk], wb_basis)
    assert actions.shape == (spec.duration, ACT_DIM)
    return actions


def candidate_features(d, cand_name, cand_actions, commit_len):
    assert cand_actions.shape == (commit_len, ACT_DIM), cand_name
    diff = cand_actions[:10] - d.fresh[:10]
    features = dict(commit_len=int(commit_len), vel_norm=float(d.vel_norm), prior_age=int(d.prior_age),
                    has_prior=int(can_continue(d)), diff_from_orig_l2=float(np.linalg.norm(diff[:, :64])/np.sqrt(10)),
                    diff_from_orig_hand=float(np.abs(diff[:, 64:]).mean()),
                    cand_motion_step=float(np.linalg.norm(cand_actions[9, :64]-cand_actions[0, :64])),
                    cand_hand_mean=float(cand_actions[:10, 64:].mean()))
    padded = np.pad(cand_actions, ((0, HORIZON-commit_len), (0, 0)), mode="edge")
    metrics = plan_metrics(d.prior, padded, d.prior_age) if can_continue(d) else None
    for key in ("alpha", "step_norm", "hand_diff", "cos_p"):
        if key != "cos_p":
            features["orig_"+key] = d.metrics[key] if d.metrics is not None else 0.
        features["cand_"+key] = metrics[key] if metrics is not None else 0.
    return features


def query(env, steerer, plan, age, seed, features, rep, mode):
    fresh, _ = policy_query(steerer, env.get_gr00t_obs(), seed, env.step_50hz, features, rep)
    assert fresh.shape == (HORIZON, ACT_DIM) and np.isfinite(fresh).all()
    m = plan_metrics(plan, fresh, age) if plan is not None and age < HORIZON else None
    retain = mode == "pr_gate_r1" and m is not None and m["step_norm"] > .05 and m["alpha"] < .5
    return fresh, m, retain


def run_spine_mode(env, run, steerer, seed, mode, use_ef, stop_tick=None):
    decisions = []
    plan, age = None, 0
    while not run.judge.stop:
        tick = env.step_50hz
        features = run.buffer.get_features(plan, age)
        fresh, metrics, retain = query(env, steerer, plan, age, seed, features if use_ef else None, 0, mode)
        decisions.append(SimpleNamespace(
            tick=tick, snap=capture_snapshot(env, run.judge, [], [], len(decisions), tick),
            digest=state_hash(env), buf=deepcopy(run.buffer), audit=(run.bad_ticks, run.phys_fell),
            prior=plan, prior_age=age, fresh=fresh, metrics=metrics,
            vel_norm=float(np.linalg.norm(features["vel_feat"]))))
        if tick == stop_tick:
            break
        if not retain:
            plan, age = fresh, 0
        for action in plan[age:age+10]:
            run.advance(env, action)
            age += 1
            if run.judge.stop:
                break
    return decisions, dict(official_stop=run.judge.stop, phys_fell=run.phys_fell, ticks=env.step_50hz,
                           failed=run.judge.stop != "success" or run.phys_fell)


def restore(env, d):
    judge, *_ = restore_snapshot(env, d.snap)
    assert state_hash(env) == d.digest, f"Snapshot mismatch at {d.tick}"
    return judge


def rollout_with_executor(env, steerer, d, first_actions, next_plan, next_age, seed, use_ef, rep,
                          downstream_mode, max_ticks=2500):
    assert first_actions.shape in ((10, ACT_DIM), (20, ACT_DIM), (30, ACT_DIM), (40, ACT_DIM))
    judge = restore(env, d)
    run = Rollout(env, judge)
    run.buffer = deepcopy(d.buf)
    run.bad_ticks, run.phys_fell = d.audit
    actions, ticks = first_actions, 0
    while True:
        for action in actions[:max_ticks-ticks]:
            run.advance(env, action)
            ticks += 1
            if judge.stop:
                break
        if judge.stop or ticks == max_ticks:
            break
        features = run.buffer.get_features(next_plan, next_age) if use_ef else None
        fresh, _, retain = query(env, steerer, next_plan, next_age, seed, features, rep, downstream_mode)
        if not retain:
            next_plan, next_age = fresh, 0
        actions = next_plan[next_age:next_age+10]
        next_age += 10
    return dict(rep=rep, success=judge.stop == "success" and not run.phys_fell, official_stop=judge.stop,
                phys_fell=run.phys_fell, ticks=ticks, censored=not judge.stop)


def evaluate_state(env, steerer, d, job, basis, args):
    seed, use_ef = job["seed"], bool(args.ef_adapter_dir)
    part1 = args.part == 1
    mode = "pr_gate_r1" if part1 else "fixed10"
    restore(env, d)
    k = 3 if part1 else 2
    noise = torch.stack([torch.randn(HORIZON, steerer.ah.action_dim, dtype=steerer.dtype,
                        generator=torch.Generator().manual_seed(det_seed("root_cand", seed, d.tick, i)))
                        for i in range(1, k+1)])
    if use_ef:
        features = d.buf.get_features(d.prior, d.prior_age)
        batch = {key: torch.as_tensor(v, device=steerer.device)[None] for key, v in features.items()}
        samples, _ = sample_actions_batch_with_ef(steerer, env._last_obs, batch, noise)
    else:
        samples, _ = steerer.sample_flow_chunks(env._last_obs, num_particles=k, init_noise=noise)
    assert samples.shape == (k, HORIZON, ACT_DIM) and np.isfinite(samples).all()
    plans = {"orig_10" if part1 else "fresh_10": (d.fresh[:10], d.fresh, 10)}
    if can_continue(d):
        age = d.prior_age
        plans["cont_10"] = d.prior[age:age+10], d.prior, age+10
    for name, chunk in zip(RESAMPLES, samples):
        plans[name] = chunk[:10], chunk, 10
    if part1:
        plans["orig_30"] = d.fresh[:30], d.fresh, 30
        for name, spec in teacher_specs_for_task(job["task_id"]):
            plans[name] = build_teacher_chunk(spec, d.fresh, basis), None, 0
    else:
        assert d.prior_age == 10
        plans["cont_20"] = d.prior[10:30], d.prior, 30

    candidates = {}
    for name, (actions, plan, age) in plans.items():
        result = dict(features=candidate_features(d, name, actions, len(actions)))
        for key, reps in (("sel_trials", args.sel_reps if part1 else []), ("ver_trials", args.ver_reps)):
            result[key] = [rollout_with_executor(env, steerer, d, actions, plan, age, seed, use_ef, rep, mode)
                           for rep in reps]
        candidates[name] = result
    return dict(**job, tick=d.tick, digest=d.digest, candidates=candidates)


def selector_gain(rows, names, groups, sel, ver):
    # Split recordings before standardization. Only selection outcomes enter the fit.
    n = groups.max()+1
    if n < 2:
        return None
    folds = (np.random.default_rng(0).permutation(n) % 5)[groups]
    x, states, types = [], [], []
    for i, row in enumerate(rows):
        for j, name in enumerate(names):
            if name in row["candidates"]:
                f = row["candidates"][name]["features"]
                x.append([f[key] for key in sorted(f)])
                states.append(i)
                types.append(j)
    x, states, types = np.asarray(x), np.asarray(states), np.asarray(types)
    if names == NATIVE:
        x = np.column_stack((x, np.eye(len(names))[types]))
    y = sel[states, types] - sel[states, 0]
    scores = np.full_like(sel, -np.inf)
    for fold in np.unique(folds):
        test = folds[states] == fold
        train = x[~test]
        z = (x - train.mean(0)) / train.std(0).clip(min=1e-8)
        design = z[~test]
        mean = y[~test].mean()
        beta = np.linalg.solve(design.T @ design + np.eye(x.shape[1]), design.T @ (y[~test]-mean))
        scores[states[test], types[test]] = z[test] @ beta + mean
    scores[:, 0] = np.maximum(scores[:, 0], 0.)
    return float(np.mean(ver[np.arange(len(rows)), scores.argmax(1)] - ver[:, 0]))


def recoverability(rows):
    if not rows:
        return dict(states=0)
    keys = [(r["task_id"], r["rec_name"]) for r in rows]
    recordings, groups = np.unique(keys, axis=0, return_inverse=True)
    n = len(recordings)
    draws = np.random.default_rng(0).integers(n, size=(5000, n))
    sizes = np.bincount(groups)[draws].sum(1)

    def advantage(delta):
        totals = np.bincount(groups, weights=delta)
        means = totals[draws].sum(1) / sizes
        return dict(delta_held_out=float(delta.mean()), ci95=np.quantile(means, [.025, .975]).tolist())

    summary = dict(states=len(rows), recordings=n)
    candidates = GROUPS["all_candidates"]
    selection = np.full((len(rows), len(candidates)), -np.inf)
    verification = np.full_like(selection, np.nan)
    for i, row in enumerate(rows):
        for j, name in enumerate(candidates):
            if name == "cont_10" and name not in row["candidates"]:
                continue
            c = row["candidates"][name]
            selection[i, j] = np.mean([t["success"] for t in c["sel_trials"]])
            verification[i, j] = np.mean([t["success"] for t in c["ver_trials"]])
    best = {}
    for group, names in GROUPS.items():
        cols = [candidates.index(name) for name in names]
        sel, ver = selection[:, cols], verification[:, cols]
        # First maximum wins ties, with orig_10 first in every group.
        best[group] = ver[np.arange(len(rows)), sel.argmax(1)]
        stats = advantage(best[group]-ver[:, 0])
        stats.update(q_ver_orig=float(ver[:, 0].mean()), q_sel_best=float(sel.max(1).mean()),
                     q_ver_best=float(best[group].mean()))
        if group in ("same_horizon_native", "all_native"):
            gain = selector_gain(rows, names, groups, sel, ver)
            oracle = stats["delta_held_out"]
            stats.update(selector_gain=gain, recovered_pct=100*gain/oracle if gain is not None and oracle > 0 else None)
        summary[group] = stats
    summary["teacher_incremental"] = advantage(best["all_candidates"]-best["all_native"])
    return summary


def survival(rows):
    trials = [[r["candidates"][name]["ver_trials"] for name in SURVIVAL] for r in rows]
    outcomes = np.array([[[t["success"] for t in reps] for reps in state] for state in trials])
    rates = outcomes.mean(2)
    return dict(states=len(rows), **dict(zip(SURVIVAL, rates.mean(0).tolist())),
                mean_single_resample_10=float(rates[:, -2:].mean()),
                best_of_2_resample_10=float(rates[:, -2:].max(1).mean()),
                resample_union_10=float(outcomes[:, -2:].any(1).mean()),
                phys_falls=sum(t["phys_fell"] for state in trials for reps in state for t in reps))


def select_unbiased_and_summarize(part1_rows, part2_rows):
    result = {}
    for part, rows in enumerate((part1_rows, part2_rows), 1):
        if not rows:
            continue
        for row in rows:
            replicas = set()
            for candidate in row["candidates"].values():
                sel, ver = candidate["sel_trials"], candidate["ver_trials"]
                trials = sel + ver
                ids = tuple(t["rep"] for t in trials)
                if len(ver) != 3 or len(sel) != (3 if part == 1 else 0) or len(set(ids)) != len(ids):
                    raise ValueError("Expected disjoint triplets of replicas")
                replicas.add(ids)
                if any(t["censored"] for t in trials):
                    raise ValueError("Censored counterfactual cannot be scored")
            if len(replicas) != 1:
                raise ValueError("Unpaired candidate replicas")
        tasks = sorted({r["task_id"] for r in rows})
        if part == 1:
            failed = [r for r in rows if r["failed"]]
            result["part1"] = dict(ALL=recoverability(rows), RESIDUAL_FAILURES=recoverability(failed),
                                   CONTROLS=recoverability([r for r in rows if not r["failed"]]),
                                   per_task={t: recoverability([r for r in failed if r["task_id"] == t]) for t in tasks})
        else:
            result["part2"] = dict(ALL=survival(rows),
                                   per_task={t: survival([r for r in rows if r["task_id"] == t]) for t in tasks})
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--part", type=int, choices=(1, 2))
    p.add_argument("--runtime-ckpt")
    p.add_argument("--ef-adapter-dir")
    p.add_argument("--wb-basis-npz", default="/opt/locoman_rsi/basis/wholebody_empirical_basis_v2.npz")
    p.add_argument("--r2-jsonl-dir", type=Path)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--tasks", nargs="+", default=TARGET_TASKS)
    p.add_argument("--num-scenes", type=int, default=16)
    p.add_argument("--max-fail-per-shard", type=int, default=3)
    p.add_argument("--max-ctrl-per-shard", type=int, default=1)
    p.add_argument("--sel-reps", type=int, nargs=3, default=[10, 11, 12])
    p.add_argument("--ver-reps", type=int, nargs=3, default=[20, 21, 22])
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--summarize", action="store_true")
    a = p.parse_args()

    def read(root, prefix):
        return [json.loads(line) for path in sorted(root.glob(prefix+"_*.jsonl"))
                for line in path.read_text().splitlines()]

    if a.summarize:
        report = select_unbiased_and_summarize(read(a.out_dir, "part1"), read(a.out_dir, "part2"))
        if not report:
            p.error("No diagnostic records")
        print(json.dumps(report, indent=2, allow_nan=False))
        return
    if not a.part or not a.runtime_ckpt or not 0 <= a.shard_idx < a.num_shards:
        p.error("Provide --part, --runtime-ckpt and a valid shard")
    if len(set(a.sel_reps+a.ver_reps)) != 6 or min(a.sel_reps+a.ver_reps) <= 0:
        p.error("Use six distinct positive replica IDs")
    shard, stride = a.shard_idx, a.num_shards
    if a.part == 2:
        if not a.r2_jsonl_dir:
            p.error("Part 2 requires --r2-jsonl-dir")
        jobs = [r for r in read(a.r2_jsonl_dir, "backtrack")
                if r["replay_verified"] and r.get("winner") in ("orig_e20", "orig_e30", "orig_e40")]
        if not jobs:
            p.error("No verified long commitments")
        mode, basis = "fixed10", None
    else:
        if a.num_scenes < 1 or min(a.max_fail_per_shard, a.max_ctrl_per_shard) < 0:
            p.error("Expected positive scene count and nonnegative quotas")
        mode, basis = "pr_gate_r1", dict(np.load(a.wb_basis_npz))
    from coevodagger import runtime_bridge as ref

    if a.part == 1:
        tasks = a.tasks
        if stride % len(tasks) == 0:
            stride //= len(tasks)
            task, shard = divmod(shard, stride)
            tasks = [tasks[task]]
        manifest = ref.locoman_36tasks_env.get_disjoint_36_manifest()
        jobs = [dict(task_id=t, scene_idx=i, rec_name=r, pert_seed=s)
                for t, i, r in scene_jobs(manifest, tasks, a.num_scenes, "harvest") for s in (-1, 0)]
        quota = {True: a.max_fail_per_shard, False: a.max_ctrl_per_shard}
    policy = ref.Gr00tPolicy(embodiment_tag=ref.EmbodimentTag.UNITREE_G1_SONIC,
                             model_path=a.runtime_ckpt, device="cuda:0")
    steerer = ref.Gr00tFlowSteerer(policy)
    if a.ef_adapter_dir:
        attach_execution_feedback_adapter(steerer.ah, load_ef_adapter(a.ef_adapter_dir, steerer.device))
    a.out_dir.mkdir(parents=True, exist_ok=True)
    with (a.out_dir / f"part{a.part}_{a.shard_idx:02}.jsonl").open("x") as out:
        for source in jobs[shard::stride]:
            if a.part == 1 and not any(quota.values()):
                break
            job = {key: source[key] for key in ("task_id", "scene_idx", "rec_name", "pert_seed")}
            task, idx, pert = job["task_id"], job["scene_idx"], job["pert_seed"]
            seed = trial_seed(task, job["rec_name"], "nom" if pert == -1 else f"pert_seed{pert}")
            job["seed"] = seed
            env = ref.LocoMan36TasksEnv(task, scene_idx=idx, split="train_raw")
            offset = None if pert == -1 else ref.deterministic_stance_perturbation(idx, pert)
            env.reset(stance_offset_xy_yaw=offset, settle_ticks=30)
            stop = source["anchor_tick"] + 10 if a.part == 2 else None
            decisions, spine = run_spine_mode(env, Rollout(env, ref.OfficialJudge(env)), steerer, seed,
                                             mode, bool(a.ef_adapter_dir), stop)
            if a.part == 1:
                failed = spine["failed"]
                if quota[failed] == 0:
                    env.close()
                    continue
                quota[failed] -= 1
                job.update(spine)
                d, = select_causal_anchors(decisions, max_anchors=1)
            else:
                anchor = source["anchor_tick"]
                digest = next(r["digest"] for r in source["anchors"] if r["tick"] == anchor)
                d = decisions[-1]
                assert seed == source["seed"] and d.tick == stop and decisions[-2].digest == digest, job
                job.update(anchor_tick=anchor, winner=source["winner"])
            row = evaluate_state(env, steerer, d, job, basis, a)
            print(json.dumps(row, allow_nan=False), file=out, flush=True)
            env.close()


if __name__ == "__main__":
    main()
