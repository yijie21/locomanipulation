"""Round-Level VLM RSI Reflector Agent across All 36 LocoMan Tasks (Cosmos-Reason2-2B).

Reads strictly train_raw rescue telemetry after Round k, diagnoses per-category and per-task bottlenecks,
and generates round{k+1}_agent_plan_36tasks.json (replay_boost, manifold_gain, max_branches_per_anchor).
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

MVP = Path("/wuji-vefps-D/wuji-il/yijie/locoman_mvp")
VLM_PATH = "/wuji-vefps-D/wuji-il/lzicong/checkpoints/Cosmos-Reason2-2B"


def summarize_round_shards(metrics_glob: list[Path]) -> tuple[dict, dict]:
    by_task = defaultdict(lambda: {"eps": 0, "pure_succ": 0, "failed": 0, "rescued": 0, "falls": 0, "tries_on_resc": []})
    for mp in metrics_glob:
        if not mp.exists():
            continue
        for r in json.loads(mp.read_text()):
            tid = r["task_id"]
            d = by_task[tid]
            d["eps"] += 1
            if r.get("pure_vla_success"):
                d["pure_succ"] += 1
            else:
                d["failed"] += 1
                if r.get("rescued_success"):
                    d["rescued"] += 1
                    d["tries_on_resc"].append(int(r.get("cf_branches_attempted", 1)))
            if r.get("outcome") == "fall_down":
                d["falls"] += 1

    task_summary = {}
    cat_agg = defaultdict(lambda: {"eps": 0, "pure_succ": 0, "failed": 0, "rescued": 0, "falls": 0})
    for tid, d in sorted(by_task.items()):
        cat = tid.split("/")[0]
        for k in ("eps", "pure_succ", "failed", "rescued", "falls"):
            cat_agg[cat][k] += d[k]
        pure_sr = d["pure_succ"] / max(1, d["eps"])
        resc_rate = d["rescued"] / max(1, d["failed"]) if d["failed"] > 0 else 1.0
        mean_tries = sum(d["tries_on_resc"]) / len(d["tries_on_resc"]) if d["tries_on_resc"] else 0.0
        task_summary[tid] = {
            "eps": d["eps"],
            "pure_sr": round(pure_sr, 3),
            "failed": d["failed"],
            "rescued": d["rescued"],
            "rescue_rate": round(resc_rate, 3),
            "mean_tries": round(mean_tries, 2),
            "falls": d["falls"],
        }
    return dict(cat_agg), task_summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--round-idx", type=int, required=True, help="Finished round index (1 or 2)")
    ap.add_argument("--metrics-files", required=True, help="Comma-separated metrics.json paths from train_raw harvest")
    ap.add_argument("--out-plan", required=True)
    ap.add_argument("--out-report", required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    t0 = time.time()
    mfiles = [Path(x.strip()) for x in args.metrics_files.split(",") if x.strip()]
    cat_agg, task_sum = summarize_round_shards(mfiles)

    proc = AutoProcessor.from_pretrained(VLM_PATH)
    vlm = AutoModelForImageTextToText.from_pretrained(VLM_PATH, dtype=torch.bfloat16, device_map=args.device).eval()

    prompt = (
        f"You are the Round-Level RSI Reflector Agent for a 36-task humanoid whole-body VLA (SONIC + GR00T-N1.7). "
        f"Analyze the Round-{args.round_idx} train_raw category summary:\n{json.dumps(cat_agg, indent=2)}\n\n"
        f"Provide a concise reflection for Round-{args.round_idx + 1} covering: (1) highest-failure categories, "
        f"(2) semantic stance vs. in-place T_perp recovery lessons, and (3) replay & exploration allocation."
    )
    msgs = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    txt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = proc(text=[txt], return_tensors="pt").to(args.device)
    with torch.inference_mode():
        out = vlm.generate(**inp, max_new_tokens=280, do_sample=False)
    reflection_md = proc.batch_decode(out[:, inp.input_ids.shape[1]:], skip_special_tokens=True)[0].strip()
    dt = time.time() - t0

    tasks_plan = {}
    for tid, s in task_sum.items():
        psr = s["pure_sr"]
        rr = s["rescue_rate"]
        # Prioritize replay boost & slightly larger semantic stance exploration on low-SR / hard-deadlock tasks!
        if psr < 0.25:
            r_boost = 1.35
            m_gain = 1.12 if rr < 0.45 else 1.04
        elif psr < 0.55:
            r_boost = 1.15
            m_gain = 1.05 if rr < 0.45 else 1.00
        else:
            r_boost = 0.85
            m_gain = 0.95
        tasks_plan[tid] = {
            "replay_boost": round(r_boost, 2),
            "manifold_gain": round(m_gain, 2),
            "prev_pure_sr": psr,
            "prev_rescue_rate": rr,
        }

    plan = {
        "generated_by": f"Cosmos-Reason2-2B Round-{args.round_idx}->Round-{args.round_idx+1} 36-Task Reflector",
        "reflection_latency_s": round(dt, 2),
        "category_summary": cat_agg,
        "max_anchors_per_episode": 2,
        "max_branches_per_anchor": 3 if args.round_idx == 1 else 4,
        "tasks": tasks_plan,
    }

    Path(args.out_plan).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_plan).write_text(json.dumps(plan, indent=2) + "\n")
    Path(args.out_report).write_text(f"# Round-{args.round_idx + 1} 36-Task RSI Reflection Report\n\n{reflection_md}\n")
    print(f"[Reflect36] Saved {args.out_plan} and {args.out_report} ({dt:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
