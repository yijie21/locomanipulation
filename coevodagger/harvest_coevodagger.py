import argparse
import base64
import json
from pathlib import Path
import pickle
import time

import numpy as np
import torch

from .exploration_tree import recover_episode_with_tree
from .manifest import TARGET_TASKS, job_key
from .risk_predictor import FailureMonitor, FailureRiskPredictor
from .teacher_evolution import init_empty_library


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--target-per-task", type=int, default=30)
    p.add_argument("--round-idx", type=int, default=1)
    p.add_argument("--runtime-ckpt", type=Path, required=True)
    p.add_argument("--wb-basis-npz", type=Path, default=Path("basis/wholebody_empirical_basis_v2.npz"))
    p.add_argument("--risk-ckpt", type=Path, required=True)
    p.add_argument("--library-in", type=Path)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--shard-idx", type=int, required=True)
    p.add_argument("--num-shards", type=int, default=8)
    p.add_argument("--enable-sam3", action="store_true")
    p.add_argument("--vlm-url", default="http://127.0.0.1:18833/diagnose")
    args = p.parse_args()
    if not 0 <= args.shard_idx < args.num_shards <= len(TARGET_TASKS) or args.target_per_task <= 0:
        p.error("expected a valid target shard and a positive per-task target")
    library = json.loads(args.library_in.read_text()) if args.library_in else init_empty_library()
    assert library["version"] == args.round_idx - 1
    out = args.out_dir.resolve()
    for name in ("rescued", "trees", "metrics_shards"):
        (out / name).mkdir(parents=True, exist_ok=True)
    log = out / "metrics_shards" / f"shard_{args.shard_idx:02d}.jsonl"
    rows = list(map(json.loads, log.read_text().splitlines())) if log.exists() else []
    done = set(map(job_key, rows))

    import cv2
    from . import runtime_bridge as ref

    predictor = FailureRiskPredictor()
    predictor.load_state_dict(torch.load(args.risk_ckpt, weights_only=True, map_location="cpu"))
    predictor.cuda().eval()
    manifold = ref.build_or_load_sonic_manifold(ref.MVP / "checkpoints/sonic_manifold_basis.npz")
    policy = ref.Gr00tPolicy(embodiment_tag=ref.EmbodimentTag.UNITREE_G1_SONIC,
                             model_path=str(args.runtime_ckpt), device="cuda:0")
    steerer = ref.Gr00tFlowSteerer(policy, manifold=manifold)
    basis = dict(np.load(args.wb_basis_npz))
    agent = ref.EpisodeVisualRescueAgent36(sam3_port=18832, enable_vlm=False)
    agent.enable_vlm = True
    agent.vlm_http_url = args.vlm_url
    agent.projector.scaled_psi_np = manifold.scaled_psi_np

    def propose(node):
        rgb = env._last_obs["_raw_ego_rgb"]
        cfg = agent.get_task_cfg(tid)
        stage = node.context["stage"]
        prompts = cfg["secondary_prompts" if stage else "primary_prompts"]
        ground = agent.ground_target(rgb, prompts) if args.enable_sam3 else dict(visible=False, cx=.5, cy=.5)
        diagnosis = agent.query_vlm_diagnosis(
            task_prompt=env.spec["prompt"], anc_rgb_u8=rgb, fail_rgb_u8=node.failure_rgb, g_anc=ground,
            meta_anc={"p_z": env.mjData.xpos[env._pelvis_id, 2]},
            cf_reason=node.context["phys_reason"] or node.context["alert_source"], in_workspace_mode=stage > 0)
        cue = str(diagnosis.get("action") or "fine_manifold")
        context = dict(visual_cue=cue)
        for key, image in (("anc_b64", rgb), ("fail_b64", node.failure_rgb)):
            ok, jpg = cv2.imencode(".jpg", cv2.resize(image, (224, 224))[:, :, ::-1])
            assert ok
            context[key] = base64.b64encode(jpg).decode()
        side = "L" if ground["cx"] < .46 else "R" if ground["cx"] > .54 else "Bi"
        delta = np.clip([float(diagnosis.get("dx_cm") or 0)*.01, float(diagnosis.get("dy_cm") or 0)*.01,
                         float(diagnosis.get("dyaw_deg") or 0)],
                        [-.13, -.10, -18], [.14, .10, 18])
        return dict(context=context, visual_cue=cue, active_hand=side, dx_dy_dyaw=tuple(delta.tolist()),
                    category=node.context["category"], needs_floor_squat=cfg["needs_floor_squat"],
                    projector=agent.projector)

    manifest = ref.locoman_36tasks_env.get_disjoint_36_manifest()
    for tid in TARGET_TASKS[args.shard_idx::args.num_shards]:
        assert len(manifest[tid]) > 24
        saved = sum(r["status"] == "recovered_verified" for r in rows if r["task_id"] == tid)
        for i in range(48):
            if saved >= args.target_per_task:
                break
            scene, suite = i//2, ("nominal", "perturbed")[i%2]
            if (tid, scene, suite) in done:
                continue
            start = time.monotonic()
            pert = args.round_idx-1 if suite == "perturbed" else 0
            job = dict(task_id=tid, scene_idx=scene, suite=suite, pert_seed=pert, round_idx=args.round_idx)
            offset = ref.deterministic_stance_perturbation(scene, pert) if suite == "perturbed" else None
            env = ref.LocoMan36TasksEnv(tid, scene_idx=scene, split="train_raw", render_dual=False)
            key = f"{tid.replace('/', '_')}_s{scene:02d}_{suite}"
            video = out / "rescued" / (key + ".mp4")
            scratch = out / (key + ".mp4")
            result = recover_episode_with_tree(env, steerer, ref.OfficialJudge, FailureMonitor(env, predictor),
                                               propose, library, basis, job, offset, video_path=scratch)
            env.close()
            status = result["status"]
            (out / "trees" / (key + ".json")).write_text(json.dumps(result["tree"]))
            if status == "recovered_verified":
                scratch.replace(video)
                episode = dict(**result["verified_episode"], mp4_path=str(video))
                video.with_suffix(".pkl").write_bytes(pickle.dumps(episode))
                saved += 1
            stats = result["stats"]
            row = dict(**job, **stats, status=status, wall_sec=time.monotonic()-start,
                       corr_success=None if status == "base_success" else status == "recovered_verified",
                       teacher_frac=stats["teacher_ticks"]/stats["sim_steps"])
            rows.append(row)
            failures = [r["corr_success"] for r in rows if r["corr_success"] is not None]
            row["corr_sr"] = sum(failures)/len(failures) if failures else None
            log.with_suffix(".tmp").write_text("".join(json.dumps(r)+"\n" for r in rows))
            log.with_suffix(".tmp").replace(log)
            print(row, flush=True)
    ref.locoman_36tasks_env._cleanup_cached_renderers_36()


if __name__ == "__main__":
    main()
