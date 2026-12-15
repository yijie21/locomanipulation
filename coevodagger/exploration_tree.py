from collections import deque
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
import random

import numpy as np
import torch

from .det_snapshot import (capture_snapshot, restore_snapshot, state_hash, det_diffusion_noise,
                           verify_end_to_end_replay)
from .manifest import job_key, seed
from .physical_monitor import PhysicalMonitor, has_valid_progress
from .repair_primitives import RepairSpec, propose_default_candidates, synthesize_repair_chunk
from .risk_predictor import PROP_HIST, pool_visual_tokens
from .teacher_evolution import match_library, sibling_pairs


@dataclass
class TreeNode:
    node_id: int
    snapshot: object
    monitor: PhysicalMonitor
    context: dict
    depth: int = 0
    incoming: object = None
    failure_rgb: object = None

    def to_dict(self):
        return dict(node_id=self.node_id, tick=self.snapshot.tick, depth=self.depth, context=self.context)


@dataclass
class TreeEdge:
    outcome: str
    spec: RepairSpec | None = None
    actions: list = field(default_factory=list)
    hashes: list = field(default_factory=list)
    masks: object = None
    parent_id: int = -1
    child_id: int | None = None
    reason: str | None = None
    verified: bool = False
    handback_ticks: int = 0

    def to_dict(self):
        return dict(parent_id=self.parent_id, child_id=self.child_id, outcome=self.outcome,
                    spec=asdict(self.spec) if self.spec else None, ticks=len(self.actions),
                    reason=self.reason, verified=self.verified)


class ExplorationTree:
    def __init__(self, snapshot, monitor, context):
        self.root_id = 0
        self.nodes = [TreeNode(0, snapshot, monitor, context)]
        self.edges = []

    def commit_child(self, parent_id, edge, snapshot, node_meta):
        edge.parent_id, edge.child_id = parent_id, len(self.nodes)
        self.nodes.append(TreeNode(edge.child_id, snapshot, incoming=edge, **node_meta))
        self.edges.append(edge)
        return edge.child_id

    def log_failed_edge(self, parent_id, edge):
        edge.parent_id = parent_id
        self.edges.append(edge)

    def extract_root_to_leaf(self, node_id):
        edges = []
        while node_id != self.root_id:
            edge = self.nodes[node_id].incoming
            edges.append(edge)
            node_id = edge.parent_id
        return edges[::-1]

    def extract_contrastive_pairs(self):
        return sibling_pairs(self.to_dict())

    def to_dict(self):
        return dict(root_id=self.root_id, nodes=[n.to_dict() for n in self.nodes], edges=[e.to_dict() for e in self.edges])


def sample(steerer, obs, ep_seed, query, stream, count=1):
    noise = det_diffusion_noise(ep_seed, query, (count, 40, steerer.ah.action_dim), stream)
    chunks, _ = steerer.sample_flow_chunks(obs, num_particles=count, init_noise=noise, apply_fsq=False)
    return chunks


def advance(env, action, judge, hist, monitor):
    env.step(action, render_obs=False)
    judge.update(env)
    hist.append(env.get_zero_oracle_50hz_vec())
    return monitor.update(env, judge)


@torch.inference_mode()
def run_reversible_handback(env, steerer, judge_cls, node_snap, start_monitor, risk_monitor,
                            ep_seed, max_ticks, risk_hi=.65, handback_window=40, *, standalone=False,
                            handback_grace_ticks=80, risk_jump=.15):
    judge, hist, queue, query, tick = restore_snapshot(env, node_snap)
    monitor = start_monitor.clone()
    if not standalone:
        start = monitor.clone().update(env, judge)["metrics"]
        start_risk = None
    actions, hashes, records, tokens = [], [], [], []
    best = None
    reason = phys_reason = None
    failure_rgb = None
    risk = 0.
    if risk_monitor.predictor is not None:
        hook = steerer.model.backbone.register_forward_hook(
            lambda m, x, out: tokens.append(pool_visual_tokens(out["backbone_features"], out["image_mask"])))
    while judge.stop is None and len(actions) < max_ticks:
        if not queue:
            obs = env.get_gr00t_obs()
            chunk = sample(steerer, obs, ep_seed, query, "student")[0]
            if risk_monitor.predictor is not None:
                risk = risk_monitor.predict_risk(tokens.pop(), hist, chunk, judge.completed_steps,
                                                 judge.total_steps, tick/env.spec["max_steps_50hz"])
            if not standalone:
                if start_risk is None:
                    start_risk = risk
                if len(actions) >= handback_grace_ticks and risk >= max(risk_hi, start_risk + risk_jump):
                    reason = "risk"
                    break
            elif failure_rgb is None:
                records.append(dict(tick=tick, risk=risk, stage=judge.completed_steps,
                                    phys_alert=False, phys_reason=None, monitor=monitor.clone(),
                                    snapshot=capture_snapshot(env, judge, hist, queue, query, tick)))
            queue.extend(chunk[:10])
            query += 1
        action = queue.popleft()
        physical = advance(env, action, judge, hist, monitor)
        actions.append(action)
        hashes.append(state_hash(env))
        tick += 1
        if physical["alert"]:
            reason = phys_reason = physical["reason"]
            if not standalone:
                break
            if failure_rgb is None:
                failure_rgb = env.get_gr00t_obs()["_raw_ego_rgb"]
                records.append(dict(tick=tick, risk=risk, phys_alert=True, phys_reason=reason))
        if not standalone and judge.stop is None and has_valid_progress(start, physical["metrics"]):
            best = (len(actions), capture_snapshot(env, judge, hist, queue, query, tick), monitor.clone())
    if risk_monitor.predictor is not None:
        hook.remove()
    result = dict(actions=actions, hashes=hashes, sim_steps=len(actions), reason=reason or judge.stop or "budget",
                  handback_ticks=handback_window, phys_reason=phys_reason)
    if standalone:
        return dict(**result, records=records, stop=judge.stop, failure_rgb=failure_rgb)
    if judge.stop == "success":
        return dict(**result, outcome="solved", end_monitor=monitor,
                    end_snap=capture_snapshot(env, judge, hist, queue, query, tick))
    result["failure_rgb"] = env.get_gr00t_obs()["_raw_ego_rgb"]
    if best:
        length, end, mon = best
        result.update(outcome="partial", actions=actions[:length], hashes=hashes[:length],
                      end_snap=end, end_monitor=mon)
    else:
        result.update(outcome="rollback", end_snap=node_snap, end_monitor=start_monitor.clone())
    restore_snapshot(env, result["end_snap"])
    return result


class ReplayPath:
    """Supply actions to the uninterrupted verifier, recording pre-action observations only on this pass."""
    def __init__(self, env, edges, writer):
        self.env, self.edges, self.writer = env, edges, writer
        self.frames = []

    def __len__(self):
        return sum(len(e.actions) for e in self.edges)

    def __iter__(self):
        env = self.env
        d = env.mjData
        for edge in self.edges:
            for i, action in enumerate(edge.actions):
                if self.writer is not None:
                    self.writer.append_data(env.render_ego_rgb())
                role = "handback" if i < edge.handback_ticks else "student"
                if edge.outcome == "prefix":
                    role = "pre_failure_prefix"
                q = d.qpos[3:7].copy()
                w, x, y, z = q / np.linalg.norm(q)
                gravity = np.array([2*(w*y-x*z), -2*(y*z+w*x), 2*(x*x+y*y)-1])
                self.frames.append(dict(
                    state43=env.get_flat_state43(), root_quat=q, proj_grav=gravity,
                    eef14=np.r_[d.xpos[env._lw_id], d.xquat[env._lw_id], d.xpos[env._rw_id], d.xquat[env._rw_id]],
                    motion_token=action[:64].copy(), lhc=float(action[64]), rhc=float(action[65]),
                    controller_id=int(edge.spec is not None), segment_role="repair" if edge.spec else role,
                    active_dim_mask=edge.masks[i] if edge.spec else np.ones(66, np.float32)))
                yield action


@torch.inference_mode()
def recover_episode_with_tree(env, steerer, judge_cls, failure_monitor, teacher_proposer, library, wb_basis,
                              job, offset, *, max_depth=4, max_expansions=10, branch_cap_ticks=400,
                              sim_budget_ratio=3., handback_ticks=40, max_candidates_per_node=5, video_path=None):
    ep_seed = seed("phase3", *job_key(job), job["round_idx"])
    random.seed(ep_seed)
    np.random.seed(ep_seed)
    torch.manual_seed(ep_seed)
    env.reset(stance_offset_xy_yaw=offset, settle_ticks=30)
    hist = deque([env.get_zero_oracle_50hz_vec()]*PROP_HIST, maxlen=PROP_HIST)
    initial = capture_snapshot(env, judge_cls(env), hist, deque(), 0, 0)
    failure_monitor.physical = PhysicalMonitor(env)
    horizon = env.spec["max_steps_50hz"]
    base = run_reversible_handback(env, steerer, judge_cls, initial, failure_monitor.physical,
                                  failure_monitor, ep_seed, horizon, standalone=True)
    stats = dict(rollbacks=0, expansions=0, sim_steps=base["sim_steps"], teacher_ticks=0,
                 student_ticks=base["sim_steps"], salvages=0)
    records = base.pop("records")
    if base["stop"] == "success":
        return dict(status="base_success", stats=stats,
                    tree=ExplorationTree(initial, failure_monitor.physical, {}).to_dict())

    idx, info = failure_monitor.select_takeover_root(records, min_tick=20)
    root = records[idx]
    alert = next(r for r in records if r["tick"] == info["t_alert"])
    if info["alert_source"] == "risk":
        restore_snapshot(env, alert["snapshot"])
        base["failure_rgb"] = env._last_obs["_raw_ego_rgb"]
    context = dict(category=job["task_id"].split("/")[0], stage=root["stage"],
                   alert_source=info["alert_source"], phys_reason=alert["phys_reason"])
    tree = ExplorationTree(root["snapshot"], root["monitor"], context)
    tree.nodes[0].failure_rgb = (base["failure_rgb"] if base["failure_rgb"] is not None
                                 else env.get_gr00t_obs()["_raw_ego_rgb"])
    records.clear()
    t0 = info["t0_tick"]
    prefix = TreeEdge("prefix", actions=base["actions"][:t0], hashes=base["hashes"][:t0])
    budget = int(sim_budget_ratio * horizon)
    stack = [(0, None)]
    while stack and stats["expansions"] < max_expansions and stats["sim_steps"] < budget:
        uid, pending = stack.pop()
        u = tree.nodes[uid]
        if pending is None:
            restore_snapshot(env, u.snapshot)
            diag = teacher_proposer(u)
            u.context.update(diag["context"])
            rules, skills = match_library(library, u.context)
            if rules:
                diag["preferred_families"] = rules[0]["preferred_families"]
            candidates = propose_default_candidates(diag, diag["active_hand"], u.context["stage"], skills)
            candidates = candidates[:max_candidates_per_node]
            chunks = sample(steerer, env._last_obs, ep_seed, u.snapshot.query_idx, "teacher",
                            max(s.particle_idx for s in candidates)+1)
        else:
            candidates, chunks, diag = pending
        spec = candidates.pop(0)
        if candidates:
            stack.append((uid, (candidates, chunks, diag)))
        stats["expansions"] += 1
        judge, hist, _, query, tick = restore_snapshot(env, u.snapshot)
        mon = u.monitor.clone()
        repair, mask = synthesize_repair_chunk(spec, chunks, wb_basis, diag.get("projector"))
        hashes = []
        clean = None
        reason = None
        for i, action in enumerate(repair[:budget-stats["sim_steps"]], 1):
            physical = advance(env, action, judge, hist, mon)
            hashes.append(state_hash(env))
            stats["teacher_ticks"] += 1
            stats["sim_steps"] += 1
            if judge.stop != "success" and (physical["alert"] or judge.stop):
                reason = physical["reason"] or judge.stop
                break
            if i % 10 == 0 or i == len(repair) or judge.stop == "success":
                clean = i, capture_snapshot(env, judge, hist, [], query+1, tick+i), mon.clone()
            if judge.stop == "success":
                break
        if clean is None:
            tree.log_failed_edge(uid, TreeEdge("failed", spec, repair[:len(hashes)], hashes, reason=reason))
            stats["rollbacks"] += 1
            restore_snapshot(env, u.snapshot)
            continue
        n, snap, end_mon = clean
        stats["salvages"] += int(n < len(hashes))
        edge = TreeEdge("repair", spec, repair[:n], hashes[:n], mask[:n], reason=reason)
        v = tree.commit_child(uid, edge, snap, dict(monitor=end_mon, context={"stage": snap.judge.completed_steps}, depth=u.depth+1))
        remaining = min(branch_cap_ticks, budget-stats["sim_steps"])
        result = run_reversible_handback(env, steerer, judge_cls, snap, end_mon, failure_monitor, ep_seed,
                                         remaining, handback_window=min(handback_ticks, spec.handback_ticks))
        stats["student_ticks"] += result["sim_steps"]
        stats["sim_steps"] += result["sim_steps"]
        edge.outcome = result["outcome"]
        student = TreeEdge(edge.outcome, actions=result["actions"], hashes=result["hashes"],
                           reason=result["reason"], handback_ticks=result["handback_ticks"])
        if edge.outcome == "rollback":
            edge.reason = result["reason"]
            tree.log_failed_edge(v, student)
            stats["rollbacks"] += 1
            restore_snapshot(env, u.snapshot)
            continue
        end = result["end_snap"]
        reason = result["reason"]
        physical = result["phys_reason"]
        ctx = dict(category=context["category"], stage=end.judge.completed_steps,
                   alert_source="physical" if physical else reason, phys_reason=physical)
        leaf = tree.commit_child(v, student, end, dict(monitor=result["end_monitor"], context=ctx,
                                                      depth=u.depth+1))
        if edge.outcome == "partial":
            if u.depth+1 < max_depth:
                tree.nodes[leaf].failure_rgb = result["failure_rgb"]
                stack.append((leaf, None))
            continue
        path = [prefix] + tree.extract_root_to_leaf(leaf)
        video = nullcontext()
        if video_path is not None:
            import imageio.v2 as imageio
            video = imageio.get_writer(video_path, fps=50, codec="libx264", macro_block_size=8)
        with video as writer:
            trace = ReplayPath(env, path, writer)
            check = verify_end_to_end_replay(env, initial, trace, judge_cls,
                                             [h for e in path for h in e.hashes], render_obs=False)
        if check["ok"]:
            for part in path:
                part.verified = True
            episode = dict(**job, verified=True, rec_frames=trace.frames, replay=check)
            return dict(status="recovered_verified", verified_episode=episode, stats=stats,
                        tree=tree.to_dict(), takeover=info)
        if video_path is not None:
            video_path.unlink()
        edge.outcome = "failed"
        edge.reason = "replay_mismatch"
        stats["rollbacks"] += 1
    return dict(status="failed", stats=stats, tree=tree.to_dict(), takeover=info)
