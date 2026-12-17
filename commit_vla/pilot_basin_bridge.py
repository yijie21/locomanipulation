"""Serial, snapshot-paired basin bridging pilot on hard harvest80 anchors."""
import argparse
from collections import deque
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import mujoco as mj
import numpy as np
from numpy.linalg import norm
import torch

from coevodagger.det_snapshot import capture_snapshot, restore_snapshot
from coevodagger.repair_primitives import RepairSpec
from .diagnose_recoverability import build_teacher_chunk, query, run_spine_mode
from .eval_commit_vla import Rollout, det_seed, plan_metrics, trial_seed

BASIS = ("psi_step_fwd", "psi_step_left", "psi_step_right", "psi_push_fwd", "psi_bend_bi", "psi_leg_push")
METHODS = ("teacher", "R1", "R2", "R3")
ARMS = ("orig_10", "orig_L", "orig_L_fsq0", *METHODS)
EXEC = {"pr_gate_r1": 60, "fixed10": 70}
ANGLE = np.deg2rad(15)
# Free, ball, slide, hinge in MuJoCo joint order.
ACTIVE_LIMITS = ([.01/.04, np.deg2rad(5)/ANGLE], [np.deg2rad(5)/ANGLE], [.01/.03], [np.deg2rad(5)/.15])
IDENTITY = ("task_id", "scene_idx", "rec_name", "pert_seed", "tick", "seed", "digest")


def extract_scene_topology(env, indices=None):
    if indices is None:
        from coevodagger.runtime_bridge import locoman_36tasks_env as indices
    m, p = env.mjModel, env._pelvis_id
    ee = [env._lw_id, env._rw_id] + [mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, side+"_ankle_roll_link")
                                     for side in ("left", "right")]
    assert min(ee) >= 0
    root = m.body_jntadr[p]
    assert root >= 0 and m.jnt_type[root] == mj.mjtJoint.mjJNT_FREE
    robot, ancestors, joints = {p}, {0: set()}, {}
    for b in range(1, m.nbody):
        parent = m.body_parentid[b]
        if b == p or parent in robot:
            robot.add(b)
            continue
        ancestors[b] = ancestors[parent].copy()
        for j in range(m.body_jntadr[b], m.body_jntadr[b]+m.body_jntnum[b]):
            joints[j] = (m.jnt_type[j], b, m.jnt_qposadr[j], m.jnt_dofadr[j])
            ancestors[b].add(j)
    return NS(robot=robot, ee=ee, dof=m.jnt_dofadr[root], joints=joints, ancestors=ancestors,
              robot_qpos_idx=np.r_[indices.BODY29_QPOS_IDX, indices.LH_QPOS_IDX, indices.RH_QPOS_IDX],
              body_qvel_idx=indices.BODY29_QVEL_IDX)


def capture_phys_state(env, topo, recent_contacts):
    d, p, v = env.mjData, env._pelvis_id, topo.dof
    return NS(pelvis_pos=d.xpos[p].copy(), pelvis_quat=d.xquat[p].copy(), ee_pos=d.xpos[topo.ee],
              robot_qpos=d.qpos[topo.robot_qpos_idx], pelvis_linvel=d.qvel[v:v+3].copy(),
              pelvis_angvel=d.qvel[v+3:v+6].copy(), body_qvel=d.qvel[topo.body_qvel_idx].copy(),
              scene_joints={j: d.qpos[a:a+(7, 4, 1, 1)[kind]].copy()
                            for j, (kind, _, a, _) in topo.joints.items()},
              contacts=frozenset().union(*recent_contacts))


def huber1(u):
    u = np.abs(u)
    return np.where(u <= 1, .5*u*u, u-.5)


def quat_geodesic(a, b):
    return 2*np.arccos(np.clip(abs(a @ b)/(norm(a)*norm(b)), 0, 1))


def scene_delta(a, b, kind, vector=False):
    if kind == mj.mjtJoint.mjJNT_SLIDE:
        return (a-b)/.03
    if kind == mj.mjtJoint.mjJNT_HINGE:
        return (a-b)/.15
    if vector:
        rotation = np.empty(3)
        mj.mju_subQuat(rotation, a[-4:], b[-4:])
        return np.r_[(a[:-4]-b[:-4])/.04, rotation/ANGLE]
    angle = quat_geodesic(a[-4:], b[-4:])/ANGLE
    return [norm(a[:3]-b[:3])/.04, angle] if len(a) == 7 else [angle]


def identify_active_scene_joints(anchor_state, teacher_states, topo):
    active = set()
    for s in teacher_states:
        for _, b in s.contacts:
            active.update(topo.ancestors[b])
        for j, (kind, *_) in topo.joints.items():
            delta = scene_delta(s.scene_joints[j], anchor_state.scene_joints[j], kind)
            if np.any(np.abs(delta) > ACTIVE_LIMITS[kind]):
                active.add(j)
    return active, topo.joints.keys() - active


def orientation(s):
    mat = np.empty(9)
    mj.mju_quat2Mat(mat, s.pelvis_quat)
    return np.arctan2(mat[3], mat[0]), mat[2::3]


def root_delta(c, t):
    a, z = orientation(c)
    b, w = orientation(t)
    return ((c.pelvis_pos-t.pelvis_pos)/[.10, .10, .05], ((a-b+np.pi) % (2*np.pi)-np.pi)/ANGLE,
            np.arccos(np.clip(z @ w, -1, 1))/np.deg2rad(10))


def phys_distance(c, t, topo, active_joints, inactive_joints):
    xyz, yaw, tilt = root_delta(c, t)
    root = huber1([norm(xyz[:2]), xyz[2], yaw, tilt]).mean()
    ee = huber1(norm(c.ee_pos-t.ee_pos, axis=1)/.08).mean()
    joints = huber1((c.robot_qpos-t.robot_qpos)/.35).mean()
    vel = huber1([norm(c.pelvis_linvel-t.pelvis_linvel)/.30, norm(c.pelvis_angvel-t.pelvis_angvel),
                  np.abs(c.body_qvel-t.body_qvel).mean()/2]).mean()
    obj = 0.
    for group, weight in ((active_joints, 1.), (inactive_joints, .5 if active_joints else 1.)):
        if group:
            obj += weight*huber1(np.concatenate([scene_delta(c.scene_joints[j], t.scene_joints[j],
                                                              topo.joints[j][0]) for j in group])).mean()
    a, b = [{pair for pair in s.contacts if topo.ancestors[pair[1]] & active_joints} for s in (c, t)]
    contact = 1-len(a & b)/len(a | b) if a or b else 0.
    return .20*root + .20*ee + .10*joints + .15*vel + .30*obj + .05*contact


def resume(env, snap, buf, audit):
    # Both restore layers request an unused image. No concurrent users of this controller.
    with patch.object(env, "get_gr00t_obs", lambda: None):
        judge, *_ = restore_snapshot(env, snap)
    run = Rollout(env, judge)
    run.buffer = deepcopy(buf)
    run.bad_ticks, run.phys_fell = audit
    return run


def step_segment(env, snap, buf, audit, actions, topo, render_end_obs=False, trace=False):
    run = resume(env, snap, buf, audit)
    contacts, states = deque(maxlen=5), []
    # Keep L matched even for early completions. OfficialJudge latches the terminal result.
    for i, action in enumerate(actions, 1):
        run.advance(env, action)
        pairs = env.mjModel.geom_bodyid[env.mjData.contact.geom]
        contacts.append({(a, b) if a in topo.robot else (b, a) for a, b in pairs
                         if (a in topo.robot) != (b in topo.robot)})
        if trace or i % 10 == 0:
            states.append(capture_phys_state(env, topo, contacts))
    tick = env.step_50hz
    return NS(snap=capture_snapshot(env, run.judge, [], [], tick//10, tick), buf=run.buffer,
              audit=(run.bad_ticks, run.phys_fell), stop=run.judge.stop, states=states,
              obs=env.get_gr00t_obs() if render_end_obs else None)


def particles(steerer, obs, count, *key):
    seeds = [det_seed(*key, i) for i in range(count)]
    noise = torch.stack([torch.randn(40, steerer.ah.action_dim, dtype=steerer.dtype,
                                     generator=torch.Generator().manual_seed(s)) for s in seeds])
    chunks, _ = steerer.sample_flow_chunks(obs, num_particles=count, init_noise=noise, apply_fsq=False)
    assert chunks.shape == (count, 40, 66) and np.isfinite(chunks).all()
    return list(zip(seeds, chunks))


def search(env, steerer, root, topo, seed, length, method, samples, target=None):
    single = method == "R1"
    beam, edges, falls = [root], 0, 0
    for depth in range(1 if single else length//10):
        children = []
        for index, parent in enumerate(beam):
            if depth:
                resume(env, parent.snap, parent.buf, parent.audit)
                parent.obs = env.get_gr00t_obs()
                samples = particles(steerer, parent.obs, 16, "beam", seed, root.tick, depth, index)
            for particle, chunk in samples:
                actions = chunk[:length if single else 10]
                child = step_segment(env, parent.snap, parent.buf, parent.audit, actions, topo)
                edges += 1
                falls += int(child.audit[1])
                if child.audit[1] or child.stop not in (None, "success"):
                    continue
                child.parent = index
                child.seeds = parent.seeds + [particle]
                child.chunks = parent.chunks + [chunk]
                child.observations = parent.observations + [(parent.obs, parent.snap.mj_integration)]
                child.actions = np.concatenate([parent.actions, actions])
                if method == "R3":
                    c, a = child.states[-1], root.state
                    xyz, yaw, _ = root_delta(c, a)
                    child.phi = np.concatenate([xyz, [yaw], ((c.ee_pos-a.ee_pos)/.08).ravel(),
                                                (c.robot_qpos-a.robot_qpos)/.35,
                                                *(scene_delta(c.scene_joints[j], a.scene_joints[j], kind, True)
                                                  for j, (kind, *_) in topo.joints.items())])
                    child.score = -norm(child.phi)
                else:
                    waypoints, active, inactive = target
                    child.distances = parent.distances + [
                        phys_distance(s, waypoints[depth+i], topo, active, inactive)
                        for i, s in enumerate(child.states)]
                    child.score = .7*child.distances[-1] + .3*np.mean(child.distances)
                children.append(child)
        if not children:
            raise RuntimeError(f"{method} exhausted at depth {depth+1}, seed {seed}")
        first = min(children, key=lambda x: x.score)
        children = [c for c in children if c is not first]
        if method == "R3":
            for c in children:
                c.score = -min(norm(c.phi-first.phi), -c.score)
        children.sort(key=lambda c: (c.parent == first.parent, c.score))
        beam = [first, *children[:1]]
    return beam, dict(edges=edges, rejected_falls=falls)


def trials(env, steerer, end, actions, seed, start, mode="pr_gate_r1"):
    results = []
    for rep in range(start, start+3):
        run = resume(env, end.snap, end.buf, end.audit)
        plan, age, jump = None, 0, None
        while not run.judge.stop:
            fresh, _, retain = query(env, steerer, plan, age, seed, None, rep, mode)
            if plan is None:
                jump = float(norm(fresh[0, :64]-actions[-1, :64]))
            if not retain:
                plan, age = fresh, 0
            for action in plan[age:age+10]:
                run.advance(env, action)
                age += 1
                if run.judge.stop:
                    break
        results.append(dict(rep=rep, success=run.judge.stop == "success" and not run.phys_fell,
                            phys_fell=run.phys_fell, final_motion_jump=jump))
    return results


def counts(results, start=None):
    if start is not None and [t["rep"] for t in results] != list(range(start, start+3)):
        raise ValueError(f"Expected replicas {start}..{start+2}")
    return sum(t["success"] for t in results), sum(t["phys_fell"] for t in results)


def select_teacher(selection):
    eligible, falls = [], 0
    for i, key in enumerate(BASIS):
        s = selection[key]
        wins, f = counts(s["trials"], 30)
        falls += f
        if wins >= 2 and not f:
            eligible.append((wins, not s["completed_during_bridge"], -i, key))
    return (max(eligible)[-1] if eligible else None), falls


@torch.inference_mode()
def flow_loss_10tick(policy, obs, suffix, seed):
    from gr00t.data.types import MessageType
    clean = {k: obs[k] for k in ("video", "state", "language")}
    step = policy._to_vla_step_data(policy._unbatch_observation(clean)[0])
    window = np.pad(suffix, ((0, 40-len(suffix)), (0, 0)), mode="edge")
    step.actions = dict(motion_token=window[:, :64], left_hand_close=window[:, 64:65],
                        right_hand_close=window[:, 65:])
    item = policy.processor([dict(type=MessageType.EPISODE_STEP.value, content=step)])
    item["action_mask"][10:] = 0
    inputs = policy.collate_fn([item])["inputs"]
    backbone, action = policy.model.prepare_input(inputs)
    features = policy.model.backbone(backbone)
    torch.manual_seed(seed)  # pair both the head's Gaussian draw and its beta time
    return float(policy.model.action_head(features, action)["loss"])


def pilot(env, steerer, d, source, basis, topo):
    row = {k: source[k] for k in IDENTITY}
    seed = row["seed"]
    selection, endpoints = {}, {}
    row.update(selection=selection, selected=None, qualified=False)
    for key in BASIS:
        spec = RepairSpec(key, "wb_residual", key, scale=.85, duration=40 if key == "psi_leg_push" else 30)
        actions = build_teacher_chunk(spec, d.fresh, basis)
        end = step_segment(env, d.snap, d.buf, d.audit, actions, topo, trace=True)
        results = trials(env, steerer, end, actions, seed, 30)
        solved = end.stop == "success"
        selection[key] = dict(trials=results, completed_during_bridge=solved)
        endpoints[key] = actions, end
    key, _ = select_teacher(selection)
    if key is None:
        return row
    teacher, end = endpoints[key]
    qual = trials(env, steerer, end, teacher, seed, 40)
    wins, falls = counts(qual)
    row.update(selected=key, teacher_solved_during_bridge=end.stop == "success", qualification=qual,
               qualified=wins >= 2 and not falls)
    if not row["qualified"]:
        return row

    length = len(teacher)
    resume(env, d.snap, d.buf, d.audit)
    root = NS(**vars(d), state=capture_phys_state(env, topo, []), obs=env.get_gr00t_obs(), distances=[],
              observations=[], seeds=[], chunks=[], actions=d.fresh[:0])
    target = (end.states[9::10], *identify_active_scene_joints(root.state, end.states, topo))
    control = RepairSpec(key, "wb_residual", key, scale=0., duration=length)
    bridges = dict(orig_10=d.fresh[:10], orig_L=d.fresh[:length],
                   orig_L_fsq0=build_teacher_chunk(control, d.fresh, basis), teacher=teacher)
    shared = particles(steerer, root.obs, 16, "beam_root", seed, d.tick)
    row.update(search={}, arms={})
    frozen = {}
    for name in METHODS[1:]:
        samples = particles(steerer, root.obs, 32, "r1_prior", seed, d.tick) if name == "R1" else shared
        beam, log = search(env, steerer, root, topo, seed, length, name, samples, None if name == "R3" else target)
        finalists, scores = [], []
        for rank, c in enumerate(beam):
            results = trials(env, steerer, c, c.actions, seed, 50)
            finalists.append(dict(rank=rank, seeds=c.seeds, score=float(c.score), trials=results,
                                  completed_during_bridge=c.stop == "success"))
            wins, falls = counts(results)
            scores.append((wins, -falls, -rank))
        winner = -max(scores)[2]
        row["search"][name] = dict(**log, finalists=finalists, winner=winner)
        frozen[name] = beam[winner]
        bridges[name] = beam[winner].actions

    for name, actions in bridges.items():
        end = step_segment(env, d.snap, d.buf, d.audit, actions, topo)
        arm = dict(actions=actions.tolist(), bridge_stop=end.stop)
        for mode, start in EXEC.items():
            arm[mode] = trials(env, steerer, end, actions, seed, start, mode)
        row["arms"][name] = arm
    for name in METHODS:
        actions, arm = bridges[name], row["arms"][name]
        beam = name in ("R2", "R3")
        if beam:
            chunks = frozen[name].chunks
            metrics = [plan_metrics(a, b, 10) for a, b in zip(chunks, chunks[1:])]
            arm.update(internal_pr_reset_count=sum(m["step_norm"] > .05 and m["alpha"] < .5 for m in metrics),
                       internal_boundaries=len(metrics))
        losses, state = [], root
        for i in range(0, length, 10):
            if i:
                state = step_segment(env, state.snap, state.buf, state.audit, actions[i-10:i], topo, render_end_obs=not beam)
            obs = state.obs
            if beam:
                obs, integration = frozen[name].observations[i//10]
                assert np.array_equal(state.snap.mj_integration, integration), (name, i)
            losses.append(flow_loss_10tick(steerer.policy, obs, actions[i:], det_seed("fm", seed, d.tick, i)))
        jumps = [t["final_motion_jump"] for m in EXEC for t in arm[m] if t["final_motion_jump"] is not None]
        arm.update(flow_loss_10tick=float(np.mean(losses)), final_motion_jump=float(np.mean(jumps)) if jumps else None,
                   mean_motion_jerk=float(norm(np.diff(actions[:, :64], n=2, axis=0), axis=1).mean()),
                   mean_hand_jerk=float(np.abs(np.diff(actions[:, 64:], axis=0)).mean()))
    return row


def matched_nn(rows, dataset):
    import pandas as pd
    episodes = [json.loads(line) for line in (dataset/"meta/episodes.jsonl").read_text().splitlines()]
    names = ("demo", *METHODS)
    distances = {n: [] for n in names}
    for task in sorted({r["task_id"] for r in rows}):
        demos = {}
        for ep in episodes:
            if ep["task_id"] == task:
                i = ep["episode_index"]
                path = dataset/f"data/chunk-{i//1000:03d}/episode_{i:06d}.parquet"
                col = "action.motion_token"
                rec = Path(ep["source_recording"]).name
                assert rec not in demos, rec
                demos[rec] = torch.tensor(np.stack(pd.read_parquet(path, columns=[col])[col]), dtype=torch.float64)
        for r in rows:
            if r["task_id"] != task:
                continue
            rec = r["rec_name"]
            bridges = [torch.tensor(r["arms"][n]["actions"], dtype=torch.float64)[:, :64] for n in METHODS]
            length = len(bridges[0])
            start = min(r["tick"], len(demos[rec])-length)
            assert start >= 0
            queries = [demos[rec][start:start+length], *bridges]
            pair = []
            for width in (1, 10):
                q = torch.cat([x.unfold(0, width, 1).flatten(1) for x in queries])
                best = torch.full((len(q),), torch.inf, dtype=q.dtype)
                for other, x in demos.items():
                    if other != rec:
                        ref = x.unfold(0, width, 1).flatten(1)
                        best = torch.minimum(best, torch.cdist(q, ref).amin(1))
                assert best.isfinite().all()
                pair.append(np.median(best.numpy().reshape(len(names), -1), axis=1))
            for n, values in zip(names, np.stack(pair, axis=1)):
                distances[n].append(values)
    return {n: np.mean(values, axis=0).tolist() for n, values in distances.items()}


def table(rows):
    labels = ("pr_gate_r1", "fixed10", "gate_pass", "fixed_pass", "dual_pass", "mean_success")
    values = {}
    for name in ARMS:
        arms = [r["arms"][name] for r in rows]
        outcomes = np.array([[counts(a[m]) for m in EXEC] for a in arms])
        rates, passed = outcomes[:, :, 0]/3, outcomes[:, :, 0] >= 2
        dual = passed.all(1) & ~outcomes[:, :, 1].any(1) & np.array([a["bridge_stop"] is None for a in arms])
        values[name] = np.column_stack([rates, passed, dual, rates.mean(1)])
    groups, idx = np.unique([(r["task_id"], r["rec_name"]) for r in rows], axis=0, return_inverse=True)
    draws = np.random.default_rng(0).integers(len(groups), size=(5000, len(groups)))
    weights = np.bincount(idx)[draws].sum(1)[:, None]
    contrasts = {}
    for x, y in (("teacher", "orig_L_fsq0"), ("R2", "R3"), ("R2", "orig_10"), ("R2", "teacher")):
        diff = values[x]-values[y]
        sums = np.zeros((len(groups), len(labels)))
        np.add.at(sums, idx, diff)
        ci = np.percentile(sums[draws].sum(1)/weights, [2.5, 97.5], axis=0)
        contrasts[x+"-"+y] = dict(zip(labels, np.vstack([diff.mean(0), ci]).T.tolist()))
    return dict(n=len(rows), recordings=len(groups), contrasts_estimate_lo_hi=contrasts,
                arms={n: dict(zip(labels, v.mean(0).tolist())) for n, v in values.items()})


def summarize_pilot(rows, dataset=None):
    if not rows or len({(r["task_id"], r["rec_name"], r["pert_seed"], r["tick"]) for r in rows}) != len(rows):
        raise ValueError("Empty or duplicate pilot cohort")
    falls = selected = rejected = 0
    qualified = []
    for r in rows:
        assert set(IDENTITY) <= r.keys()
        key, f = select_teacher(r["selection"])
        falls += f
        assert key == r["selected"]
        if key is None:
            assert not r["qualified"]
            continue
        selected += 1
        assert r["selection"][key]["completed_during_bridge"] == r["teacher_solved_during_bridge"]
        wins, f = counts(r["qualification"], 40)
        falls += f
        assert r["qualified"] == (wins >= 2 and not f)
        if not r["qualified"]:
            continue
        qualified.append(r)
        length = 40 if key == "psi_leg_push" else 30
        for name in METHODS[1:]:
            search_log = r["search"][name]
            assert 1 <= len(search_log["finalists"]) <= 2
            budgets = [32] if name == "R1" else range(16*(length//10), 16*(length//5), 16)
            assert search_log["edges"] in budgets
            rejected += search_log["rejected_falls"]
            ranking = []
            for i, c in enumerate(search_log["finalists"]):
                assert c["rank"] == i and len(c["seeds"]) == (1 if name == "R1" else length//10)
                assert np.isfinite(c["score"]) and isinstance(c["completed_during_bridge"], bool)
                wins, f = counts(c["trials"], 50)
                falls += f
                ranking.append((wins, -f, -i))
            assert -max(ranking)[2] == search_log["winner"]
        for name in ARMS:
            a = r["arms"][name]
            assert np.shape(a["actions"]) == (10 if name == "orig_10" else length, 66)
            assert np.isfinite(a["actions"]).all()
            for mode, start in EXEC.items():
                falls += counts(a[mode], start)[1]
                assert all("final_motion_jump" in t for t in a[mode])
        assert (r["arms"]["teacher"]["bridge_stop"] == "success") == r["teacher_solved_during_bridge"]
    handback = [r for r in qualified if not r["teacher_solved_during_bridge"]]
    tasks, rate = len({r["task_id"] for r in qualified}), len(qualified)/len(rows)
    report = dict(total_hard_anchors=len(rows), teacher_selected=selected, teacher_qualified=len(qualified),
                  qualification_rate=rate, tasks=tasks, genuine_handback=len(handback), phys_falls=falls,
                  rejected_search_falls=rejected, solved_during_bridge=len(qualified)-len(handback))
    gates = dict(physical_falls="PAUSE" if falls or rejected else "GO")
    checks = dict(qualification=(rate >= .30, rate < .15), cohort=(len(qualified) >= 20 and tasks >= 4, False))
    if qualified:
        report["all"] = table(qualified)
        report["handback"] = table(handback) if handback else None
        learn = report["learnability"] = {}
        for n in METHODS:
            arms = [r["arms"][n] for r in qualified]
            learn[n] = {}
            for k in ("flow_loss_10tick", "mean_motion_jerk", "mean_hand_jerk", "final_motion_jump"):
                vals = [a[k] for a in arms if a[k] is not None]
                learn[n][k] = float(np.mean(vals)) if vals else None
            if n in ("R2", "R3"):
                learn[n]["reset_rate"] = sum(a["internal_pr_reset_count"] for a in arms)/sum(
                    a["internal_boundaries"] for a in arms)
        arms = report["all"]["arms"]
        r2, r3, teacher = (arms[n] for n in ("R2", "R3", "teacher"))
        dual = r2["dual_pass"]
        gap = round(dual-r3["dual_pass"], 12)
        gain = round(r2["mean_success"]-r3["mean_success"], 12)
        lag = round(teacher["fixed10"]-r2["fixed10"], 12)
        effect = round(teacher["mean_success"]-arms["orig_L_fsq0"]["mean_success"], 12) > 0
        checks.update(dual=(dual >= .5, dual < .25), dual_gap=(gap >= .15, gap <= .05),
                      success_gap=(gain >= .10, gain <= 0), residual=(effect, not effect),
                      fixed10=(round(r2["fixed10"], 12) >= .5 and lag <= .10, lag > .20))
        if dataset:
            nn = report["frame_window_nn"] = matched_nn(qualified, dataset)
            for i, k in enumerate(("frame_ratio", "window_ratio")):
                ratio = round(nn["R2"][i]/nn["demo"][i], 12)
                checks[k] = (ratio <= 1.15, ratio > 1.30)
            reduction = round(1-nn["R2"][1]/nn["teacher"][1], 12)
            checks["window_reduction"] = (reduction >= .15, reduction <= 0)
    for key in ("dual", "dual_gap", "success_gap", "residual", "fixed10", "frame_ratio", "window_ratio",
                "window_reduction", "qualification", "cohort"):
        go, no = checks.get(key, (False, False))
        gates[key] = "GO" if go else "NO-GO" if no else "INCONCLUSIVE"
    report["gates"] = gates
    report["verdict"] = next(v for v in ("PAUSE", "NO-GO", "INCONCLUSIVE", "GO") if v in gates.values())
    return report


def read(path, prefix):
    return [json.loads(line) for f in sorted(path.glob(prefix+"_*.jsonl")) for line in f.read_text().splitlines()]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--diag-dir", type=Path)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--runtime-ckpt")
    p.add_argument("--wb-basis-npz", default="/opt/locoman_rsi/basis/wholebody_empirical_basis_v2.npz")
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--summarize", action="store_true")
    p.add_argument("--demo-dataset-path", default="/opt/locoman_rsi/datasets/sonic_six_mujoco_left",
                   help="Pass an empty string to leave NN gates inconclusive")
    a = p.parse_args()
    jobs = []
    if a.diag_dir:
        for r in read(a.diag_dir, "part1"):
            if r["failed"] and counts(r["candidates"]["orig_10"]["ver_trials"], 20)[0] <= 1:
                jobs.append(r)
        if len(jobs) != 39:
            p.error(f"Expected 39 hard anchors, found {len(jobs)}")
    if a.summarize:
        rows = read(a.out_dir, "pilot")
        if len(rows) != 39 or (jobs and sorted(r["digest"] for r in jobs) != sorted(r["digest"] for r in rows)):
            p.error("Incomplete or mismatched harvest80 pilot")
        report = summarize_pilot(rows, Path(a.demo_dataset_path) if a.demo_dataset_path else None)
        print(json.dumps(report, indent=2, allow_nan=False))
        return
    if not jobs or not a.runtime_ckpt or not 0 <= a.shard_idx < a.num_shards:
        p.error("Provide --diag-dir, --runtime-ckpt and a valid shard")
    from coevodagger import runtime_bridge as ref
    basis = dict(np.load(a.wb_basis_npz))
    policy = ref.Gr00tPolicy(embodiment_tag=ref.EmbodimentTag.UNITREE_G1_SONIC,
                             model_path=a.runtime_ckpt, device="cuda:0")
    steerer = ref.Gr00tFlowSteerer(policy)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    with (a.out_dir/f"pilot_{a.shard_idx:02}.jsonl").open("x") as out:
        for r in jobs[a.shard_idx::a.num_shards]:
            task, idx, pert = r["task_id"], r["scene_idx"], r["pert_seed"]
            seed = trial_seed(task, r["rec_name"], "nom" if pert == -1 else f"pert_seed{pert}")
            assert seed == r["seed"]
            env = ref.LocoMan36TasksEnv(task, scene_idx=idx, split="train_raw")
            offset = None if pert == -1 else ref.deterministic_stance_perturbation(idx, pert)
            env.reset(stance_offset_xy_yaw=offset, settle_ticks=30)
            decisions, _ = run_spine_mode(env, Rollout(env, ref.OfficialJudge(env)), steerer,
                                          seed, "pr_gate_r1", False, r["tick"])
            d = decisions[-1]
            assert d.tick == r["tick"] and d.digest == r["digest"], r["rec_name"]
            row = pilot(env, steerer, d, r, basis, extract_scene_topology(env))
            print(json.dumps(row, allow_nan=False), file=out, flush=True)
            env.close()


if __name__ == "__main__":
    main()
