#!/usr/bin/env python3
"""Aggregate all 1,080 zero-overlap eval_official episodes for official LocoMan checkpoint-70000
and generate JSON summary + Chinese Markdown technical report comparing against R0-R3 and train_raw.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path("/Users/zed/code/rsi")
RAW_JSONL = ROOT / "locoman_70k_eval_official_1080.jsonl"
R0_R3_JSON = ROOT / "locoman_36tasks_3round_summary.json"
OUT_JSON = ROOT / "locoman_70k_eval_official_36tasks_summary.json"
OUT_MD = ROOT / "locoman_70k_eval_official_36tasks_report.md"

TASK_META: dict[str, dict[str, Any]] = {
    "Bimanual-Coordination/task1": {"prompt": "Pick up the box from the table, then put it on the hand truck.", "timeout_s": 20.0},
    "Bimanual-Coordination/task2": {"prompt": "Lift the stool, then carry it.", "timeout_s": 18.0},
    "Bimanual-Coordination/task3": {"prompt": "Move the box to the lower shelf.", "timeout_s": 39.0},
    "Bimanual-Coordination/task4": {"prompt": "Pick up the box from the floor.", "timeout_s": 16.0},
    "Bimanual-Coordination/task5": {"prompt": "Move the box from the cabinet top to the table.", "timeout_s": 21.0},
    "Bimanual-Coordination/task6": {"prompt": "Pick up the box from the floor, then put it on the table.", "timeout_s": 17.0},
    "Long-Horizon-Execution/task1": {"prompt": "Open the toilet lid, then put the plunger in the toilet.", "timeout_s": 35.0},
    "Long-Horizon-Execution/task2": {"prompt": "Take the bottle out of the top drawer, then put it in the box, then move the box onto the table.", "timeout_s": 48.0},
    "Long-Horizon-Execution/task3": {"prompt": "Put the soap dispenser in the cabinet under the sink.", "timeout_s": 40.0},
    "Long-Horizon-Execution/task4": {"prompt": "Put the bottle from the cabinet top into the fridge, then close the fridge door.", "timeout_s": 42.0},
    "Long-Horizon-Execution/task5": {"prompt": "Put the candle in the bowl, then put the mug in the upper left drawer of the dresser, then close the drawer.", "timeout_s": 41.0},
    "Long-Horizon-Execution/task6": {"prompt": "Open the top drawer, then put the can inside.", "timeout_s": 20.0},
    "Lower-Body-Control/task1": {"prompt": "Push the door open.", "timeout_s": 10.0},
    "Lower-Body-Control/task2": {"prompt": "Kick the object forward along the floor.", "timeout_s": 10.0},
    "Lower-Body-Control/task3": {"prompt": "Kick the ball into the goal.", "timeout_s": 10.0},
    "Lower-Body-Control/task4": {"prompt": "Push the door open.", "timeout_s": 17.0},
    "Lower-Body-Control/task5": {"prompt": "Step over the obstacle.", "timeout_s": 12.0},
    "Lower-Body-Control/task6": {"prompt": "Step on the pedal to open the trash bin lid.", "timeout_s": 14.0},
    "Postural-Adaptation/task1": {"prompt": "Move the mug from the tabletop to the shelf below.", "timeout_s": 26.0},
    "Postural-Adaptation/task2": {"prompt": "Move the can to the lower shelf.", "timeout_s": 20.0},
    "Postural-Adaptation/task3": {"prompt": "Move the can to the upper shelf.", "timeout_s": 18.0},
    "Postural-Adaptation/task4": {"prompt": "Pick up the basket from the floor.", "timeout_s": 13.0},
    "Postural-Adaptation/task5": {"prompt": "Move the brush from the top shelf of the cart to the bottom shelf.", "timeout_s": 30.0},
    "Postural-Adaptation/task6": {"prompt": "Pick up the watering can from the floor, then put it on the table.", "timeout_s": 18.0},
    "Upper-Body-Manipulation/task1": {"prompt": "Open the microwave door, then close it.", "timeout_s": 20.0},
    "Upper-Body-Manipulation/task2": {"prompt": "Close the laptop on the workbench.", "timeout_s": 10.0},
    "Upper-Body-Manipulation/task3": {"prompt": "Open the top drawer.", "timeout_s": 13.0},
    "Upper-Body-Manipulation/task4": {"prompt": "Pick up the object from the table, then put it in the box.", "timeout_s": 13.0},
    "Upper-Body-Manipulation/task5": {"prompt": "Press the door handle down, then push the door open.", "timeout_s": 16.0},
    "Upper-Body-Manipulation/task6": {"prompt": "Pick up the candle from the cabinet top, then put it in the trash bin.", "timeout_s": 13.0},
    "Whole-Body-Coordination/task1": {"prompt": "Push the chair toward the desk.", "timeout_s": 42.0},
    "Whole-Body-Coordination/task2": {"prompt": "Pick up the hourglass from the workbench, then put it in the bottom drawer.", "timeout_s": 22.0},
    "Whole-Body-Coordination/task3": {"prompt": "Pick up the bottle from the cabinet, then put it in the trash bin.", "timeout_s": 36.0},
    "Whole-Body-Coordination/task4": {"prompt": "Pick up the bottle from the table, then put it in the trash bin.", "timeout_s": 20.0},
    "Whole-Body-Coordination/task5": {"prompt": "Pick up the yogurt bottle from the floor and stand up while holding it.", "timeout_s": 15.0},
    "Whole-Body-Coordination/task6": {"prompt": "Push the cart into the garage.", "timeout_s": 16.0},
}

CATEGORIES = [
    "Lower-Body-Control",
    "Upper-Body-Manipulation",
    "Bimanual-Coordination",
    "Postural-Adaptation",
    "Whole-Body-Coordination",
    "Long-Horizon-Execution",
]

# Collaborating agent's 8-task train_raw E1-E (20 eps/task = 160) & Recheck-E (6 eps/task = 48) official success counts
TRAIN_RAW_8TASKS: dict[str, dict[str, Any]] = {
    "Lower-Body-Control/task6": {"dev_succ": 20, "dev_tot": 20, "rec_succ": 6, "rec_tot": 6},
    "Upper-Body-Manipulation/task4": {"dev_succ": 15, "dev_tot": 20, "rec_succ": 5, "rec_tot": 6},
    "Whole-Body-Coordination/task2": {"dev_succ": 0, "dev_tot": 20, "rec_succ": 2, "rec_tot": 6},
    "Whole-Body-Coordination/task5": {"dev_succ": 1, "dev_tot": 20, "rec_succ": 0, "rec_tot": 6},
    "Bimanual-Coordination/task4": {"dev_succ": 17, "dev_tot": 20, "rec_succ": 5, "rec_tot": 6},
    "Bimanual-Coordination/task6": {"dev_succ": 20, "dev_tot": 20, "rec_succ": 5, "rec_tot": 6},
    "Postural-Adaptation/task6": {"dev_succ": 0, "dev_tot": 20, "rec_succ": 1, "rec_tot": 6},
    "Long-Horizon-Execution/task2": {"dev_succ": 2, "dev_tot": 20, "rec_succ": 0, "rec_tot": 6},
}


def pct(num: float, den: float) -> float:
    return round(100.0 * num / den, 2) if den > 0 else 0.0


def summarize_records(recs: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(recs)
    off_s = sum(1 for r in recs if r["official_success"])
    leg_s = sum(1 for r in recs if r["legacy_success"])
    norm_sum = sum(float(r["official_norm_score"]) for r in recs)
    fall_off = sum(1 for r in recs if r["fall_official"])
    fall_v5 = sum(1 for r in recs if r["fall_v5"])
    id_recs = [r for r in recs if r["suite"] == "nominal"]
    ood_recs = [r for r in recs if r["suite"] == "perturbed"]
    return {
        "total": n,
        "official_succ": off_s,
        "official_sr_pct": pct(off_s, n),
        "official_norm_score_pct": round(100.0 * norm_sum / n, 2) if n else 0.0,
        "legacy_succ": leg_s,
        "legacy_sr_pct": pct(leg_s, n),
        "id_total": len(id_recs),
        "id_official_succ": sum(1 for r in id_recs if r["official_success"]),
        "id_official_sr_pct": pct(sum(1 for r in id_recs if r["official_success"]), len(id_recs)),
        "id_legacy_succ": sum(1 for r in id_recs if r["legacy_success"]),
        "id_legacy_sr_pct": pct(sum(1 for r in id_recs if r["legacy_success"]), len(id_recs)),
        "ood_total": len(ood_recs),
        "ood_official_succ": sum(1 for r in ood_recs if r["official_success"]),
        "ood_official_sr_pct": pct(sum(1 for r in ood_recs if r["official_success"]), len(ood_recs)),
        "ood_legacy_succ": sum(1 for r in ood_recs if r["legacy_success"]),
        "ood_legacy_sr_pct": pct(sum(1 for r in ood_recs if r["legacy_success"]), len(ood_recs)),
        "falls_official": fall_off,
        "fall_rate_official_pct": pct(fall_off, n),
        "falls_v5": fall_v5,
        "fall_rate_v5_pct": pct(fall_v5, n),
    }


def classify_rsi_tier(nom20: dict[str, Any], r720: dict[str, Any]) -> str:
    off_sr = r720["official_sr_pct"]
    nom_sr = nom20["official_sr_pct"]
    norm_pct = nom20["official_norm_score_pct"]
    leg_sr = r720["legacy_sr_pct"]
    best_sr = max(off_sr, nom_sr)
    if nom_sr >= 70.0 and off_sr >= 65.0:
        return "Tier-A 强锚点任务 (>=70%)"
    if 10.0 <= best_sr < 70.0 or norm_pct >= 20.0 or leg_sr >= 20.0:
        return "Tier-B RSI 核心救活甜区"
    if best_sr > 0.0 or norm_pct >= 5.0 or leg_sr > 0.0:
        return "Tier-C 弱信号/边缘可救任务"
    return "Tier-D 零进展硬瓶颈任务"


def main() -> None:
    lines = [ln for ln in RAW_JSONL.read_text(encoding="utf-8").splitlines() if ln.strip()]
    dedup: dict[tuple[str, int, str], dict[str, Any]] = {}
    for ln in lines:
        r = json.loads(ln)
        key = (r["task_id"], int(r["scene_idx"]), r["suite"])
        dedup[key] = r

    assert len(dedup) == 1080, f"Expected 1080 unique (task_id, scene_idx, suite) records, got {len(dedup)}"
    all_recs = sorted(dedup.values(), key=lambda x: (x["task_id"], x["suite"], int(x["scene_idx"])))

    r0_r3_data = json.loads(R0_R3_JSON.read_text(encoding="utf-8"))["official_blind_evaluations"]
    r0_eval = r0_r3_data["r0_base"]
    r3_eval = r0_r3_data["r3_agent_rsi"]

    # Slice 1: Official 20-scene nominal benchmark (720 eps: scene_00..19 nominal)
    nom20_all = [r for r in all_recs if r["suite"] == "nominal"]
    assert len(nom20_all) == 720

    # Slice 2: Exact R0-R3 720-ep apples-to-apples slice (scene_00..09 nominal + scene_00..09 perturbed)
    r720_all = [r for r in all_recs if r["in_r0_r3_720"]]
    assert len(r720_all) == 720

    overall_nom20 = summarize_records(nom20_all)
    overall_r720 = summarize_records(r720_all)
    overall_1080 = summarize_records(all_recs)

    per_cat_nom20: dict[str, Any] = {}
    per_cat_r720: dict[str, Any] = {}
    for cat in CATEGORIES:
        per_cat_nom20[cat] = summarize_records([r for r in nom20_all if r["category"] == cat])
        per_cat_r720[cat] = summarize_records([r for r in r720_all if r["category"] == cat])

    per_task: dict[str, Any] = {}
    tier_buckets: dict[str, list[str]] = defaultdict(list)
    for tid in sorted(TASK_META.keys(), key=lambda t: (CATEGORIES.index(t.split("/")[0]), int(t.split("task")[1]))):
        t_nom20 = [r for r in nom20_all if r["task_id"] == tid]
        t_r720 = [r for r in r720_all if r["task_id"] == tid]
        t_all = [r for r in all_recs if r["task_id"] == tid]
        assert len(t_nom20) == 20 and len(t_r720) == 20 and len(t_all) == 30
        s_nom20 = summarize_records(t_nom20)
        s_r720 = summarize_records(t_r720)
        s_all = summarize_records(t_all)
        max_sc = int(round(float(t_nom20[0]["official_max"])))
        mean_sc_nom20 = round(sum(float(r["official_score"]) for r in t_nom20) / 20.0, 2)
        tier = classify_rsi_tier(s_nom20, s_r720)
        tier_buckets[tier].append(tid)

        r0_t = r0_eval["per_task"][tid]
        r3_t = r3_eval["per_task"][tid]
        per_task[tid] = {
            "prompt": TASK_META[tid]["prompt"],
            "timeout_s": TASK_META[tid]["timeout_s"],
            "official_max_stages": max_sc,
            "nom20_mean_stage_score": mean_sc_nom20,
            "official_20scene_nominal": s_nom20,
            "r0_r3_apples_to_apples_20ep": s_r720,
            "full_30ep": s_all,
            "prior_r0_legacy_sr_pct": r0_t["sr_pct"],
            "prior_r3_legacy_sr_pct": r3_t["sr_pct"],
            "rsi_tier": tier,
        }

    # 8-task leakage audit
    leakage_audit_rows = []
    dev_s_tot = dev_n_tot = rec_s_tot = rec_n_tot = 0
    eval_r720_off_tot = eval_r720_leg_tot = eval_nom20_off_tot = 0
    for tid, tr in TRAIN_RAW_8TASKS.items():
        pt = per_task[tid]
        dev_s, dev_n = tr["dev_succ"], tr["dev_tot"]
        rec_s, rec_n = tr["rec_succ"], tr["rec_tot"]
        dev_s_tot += dev_s
        dev_n_tot += dev_n
        rec_s_tot += rec_s
        rec_n_tot += rec_n
        r720_off = pt["r0_r3_apples_to_apples_20ep"]["official_succ"]
        r720_leg = pt["r0_r3_apples_to_apples_20ep"]["legacy_succ"]
        nom20_off = pt["official_20scene_nominal"]["official_succ"]
        eval_r720_off_tot += r720_off
        eval_r720_leg_tot += r720_leg
        eval_nom20_off_tot += nom20_off
        leakage_audit_rows.append({
            "task_id": tid,
            "train_raw_dev_20": f"{dev_s}/20 ({pct(dev_s, 20):.1f}%)",
            "train_raw_recheck_6": f"{rec_s}/6 ({pct(rec_s, 6):.1f}%)",
            "train_raw_combined_sr_pct": pct(dev_s + rec_s, dev_n + rec_n),
            "eval_official_r720_20_off": f"{r720_off}/20 ({pct(r720_off, 20):.1f}%)",
            "eval_official_r720_sr_pct": pct(r720_off, 20),
            "eval_official_nom20_off": f"{nom20_off}/20 ({pct(nom20_off, 20):.1f}%)",
            "eval_official_r720_20_leg": f"{r720_leg}/20 ({pct(r720_leg, 20):.1f}%)",
            "gap_dev_minus_eval_r720_pp": round(pct(dev_s, 20) - pct(r720_off, 20), 2),
        })

    covered_off_nom20 = sum(1 for pt in per_task.values() if pt["official_20scene_nominal"]["official_succ"] > 0)
    covered_off_30 = sum(1 for pt in per_task.values() if pt["full_30ep"]["official_succ"] > 0)
    covered_any_stage_30 = sum(
        1 for pt in per_task.values()
        if pt["full_30ep"]["official_norm_score_pct"] > 0.0 or pt["full_30ep"]["legacy_succ"] > 0
    )

    summary_payload = {
        "experiment": "Official LocoMan GR00T checkpoint-70000 Full 36-Task Zero-Overlap eval_official Benchmark",
        "checkpoint": "/wuji-vefps-D/wuji-il/yijie/locoman_mvp/checkpoints/locoman_official/checkpoint-70000",
        "protocol": {
            "split": "eval_official (strictly zero-overlap official test split)",
            "episodes_total": 1080,
            "slice_A_official_20scene_nominal": "36 tasks x 20 scenes (scene_00..19, nominal) = 720 episodes",
            "slice_B_r0_r3_apples_to_apples": "36 tasks x 10 scenes (scene_00..09, nominal ID + perturbed OOD) = 720 episodes",
            "online_critic": "OFF (mode=baseline, pure policy)",
            "dual_scorer": "Independent non-censoring latching of Official LocoMan Scorer + V5 Legacy Scorer",
        },
        "coverage_counts": {
            "tasks_with_official_success_in_nom20": covered_off_nom20,
            "tasks_with_official_success_in_all30": covered_off_30,
            "tasks_with_any_substage_or_legacy_progress_in_all30": covered_any_stage_30,
            "tier_counts": {k: len(v) for k, v in tier_buckets.items()},
        },
        "overall": {
            "official_20scene_nominal_720": overall_nom20,
            "r0_r3_apples_to_apples_720": overall_r720,
            "all_1080": overall_1080,
            "prior_r0_base_720_legacy": r0_eval["overall"],
            "prior_r3_agent_rsi_720_legacy": r3_eval["overall"],
        },
        "per_category": {
            "official_20scene_nominal_720": per_cat_nom20,
            "r0_r3_apples_to_apples_720": per_cat_r720,
        },
        "eight_task_train_raw_vs_eval_official_audit": {
            "train_raw_dev_160_official_sr_pct": pct(dev_s_tot, dev_n_tot),
            "train_raw_recheck_48_official_sr_pct": pct(rec_s_tot, rec_n_tot),
            "eval_official_r720_160_official_sr_pct": pct(eval_r720_off_tot, 160),
            "eval_official_nom20_160_official_sr_pct": pct(eval_nom20_off_tot, 160),
            "eval_official_r720_160_legacy_sr_pct": pct(eval_r720_leg_tot, 160),
            "per_task": leakage_audit_rows,
        },
        "rsi_triage_tiers": dict(tier_buckets),
        "per_task": per_task,
    }
    OUT_JSON.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build Markdown report
    md: list[str] = []
    md.append("# LocoMan 官方 `checkpoint-70000` 全量 36 任务零重叠官方测试集（`eval_official`）基线报告")
    md.append("")
    md.append("## 1. 实验协议与总体结论")
    md.append("")
    md.append("- **评测权重**：官方发布 `Zhutengjie/LocoMan` GR00T `checkpoint-70000`（纯策略闭环，`online Critic = OFF`，无任何测试期重试或外部干预）。")
    md.append("- **严格零重叠测试集（`split=\"eval_official\"`）**：共完成 **1,080 回合**盲测（36 任务 × [20 个官方标准测试场景 `scene_00..19` + 10 个与 R0–R3 完全同种子的站姿扰动 OOD 测试场景 `scene_00..09`]），单次运行同时覆盖：")
    md.append("  1. **官方 20 场景标准基准（720 回合）**：`36 × 20`（`scene_00..19` 标准站位）；")
    md.append("  2. **R0–R3 严格同口径 720 回合切片**：`36 × (10 ID + 10 OOD)`（`scene_00..09` 标准站位 + 同参数扰动站位）。")
    md.append("- **双判分器独立锁存**：每回合同时运行官方判分器（`OfficialJudge`，记录完整成功与子阶段得分）与历史第五代判分器（`V5 Legacy`），双方各自独立锁存结果，互不提前截断。")
    md.append("")
    md.append("### 核心总表（70k vs 历史 6.4k 基座 R0 / R3）")
    md.append("")
    md.append("| 评测切片与策略 | 判分口径 | 总成功率 (720) | 标准站位 ID (360) | 扰动站位 OOD (360) | 子阶段平均完成度 | 摔倒率 |")
    md.append("|---|---|---:|---:|---:|---:|---:|")
    md.append(
        f"| **70k 纯策略（官方 20 场景标准集）** | **官方判分器** | **{overall_nom20['official_succ']}/720 ({overall_nom20['official_sr_pct']:.2f}%)** | {overall_nom20['official_succ']}/720 ({overall_nom20['official_sr_pct']:.2f}%) | — | {overall_nom20['official_norm_score_pct']:.2f}% | {overall_nom20['fall_rate_official_pct']:.2f}% |"
    )
    md.append(
        f"| 70k 纯策略（官方 20 场景标准集） | V5 旧判分器 | {overall_nom20['legacy_succ']}/720 ({overall_nom20['legacy_sr_pct']:.2f}%) | {overall_nom20['legacy_succ']}/720 ({overall_nom20['legacy_sr_pct']:.2f}%) | — | — | {overall_nom20['fall_rate_v5_pct']:.2f}% |"
    )
    md.append(
        f"| **70k 纯策略（R0–R3 同口径切片）** | **官方判分器** | **{overall_r720['official_succ']}/720 ({overall_r720['official_sr_pct']:.2f}%)** | **{overall_r720['id_official_succ']}/360 ({overall_r720['id_official_sr_pct']:.2f}%)** | **{overall_r720['ood_official_succ']}/360 ({overall_r720['ood_official_sr_pct']:.2f}%)** | {overall_r720['official_norm_score_pct']:.2f}% | {overall_r720['fall_rate_official_pct']:.2f}% |"
    )
    md.append(
        f"| **70k 纯策略（R0–R3 同口径切片）** | **V5 旧判分器** | **{overall_r720['legacy_succ']}/720 ({overall_r720['legacy_sr_pct']:.2f}%)** | **{overall_r720['id_legacy_succ']}/360 ({overall_r720['id_legacy_sr_pct']:.2f}%)** | **{overall_r720['ood_legacy_succ']}/360 ({overall_r720['ood_legacy_sr_pct']:.2f}%)** | — | {overall_r720['fall_rate_v5_pct']:.2f}% |"
    )
    md.append(
        f"| 历史 R0 基座（6.4k 步，同切片） | V5 旧判分器 | {r0_eval['overall']['succ']}/720 ({r0_eval['overall']['sr_pct']:.2f}%) | {r0_eval['overall']['id_succ']}/360 ({r0_eval['overall']['id_sr_pct']:.2f}%) | {r0_eval['overall']['ood_succ']}/360 ({r0_eval['overall']['ood_sr_pct']:.2f}%) | — | {r0_eval['overall']['fall_rate_pct']:.2f}% |"
    )
    md.append(
        f"| 历史 R3 Agent-RSI（同切片） | V5 旧判分器 | {r3_eval['overall']['succ']}/720 ({r3_eval['overall']['sr_pct']:.2f}%) | {r3_eval['overall']['id_succ']}/360 ({r3_eval['overall']['id_sr_pct']:.2f}%) | {r3_eval['overall']['ood_succ']}/360 ({r3_eval['overall']['ood_sr_pct']:.2f}%) | — | {r3_eval['overall']['fall_rate_pct']:.2f}% |"
    )
    md.append("")
    md.append(
        f"- **任务覆盖度**：在全部 36 项任务中，70k 在 `eval_official`（30 回合/任务）上至少取得 1 次**官方完整成功**的任务有 **{covered_off_30}/36 项**（在 20 场景标准集上为 **{covered_off_nom20}/36 项**）；至少完成部分子阶段或旧判分成功的任务有 **{covered_any_stage_30}/36 项**。"
    )
    md.append("")
    md.append("## 2. 六大类别对比（R0–R3 同口径 720 回合 & 官方 20 场景标准集）")
    md.append("")
    md.append("| 类别 (每类 6 项 / 120 回合) | 历史 R0 (旧判分) | 历史 R3 (旧判分) | 70k 同切片 (旧判分) | 70k 同切片 (**官方判分**) | 70k 官方 20 场景 (**官方判分**) | 70k 子阶段完成度 |")
    md.append("|---|---:|---:|---:|---:|---:|---:|")
    for cat in CATEGORIES:
        c_r0 = r0_eval["per_category"][cat]["sr_pct"]
        c_r3 = r3_eval["per_category"][cat]["sr_pct"]
        c_720 = per_cat_r720[cat]
        c_nom = per_cat_nom20[cat]
        md.append(
            f"| `{cat}` | {c_r0:.2f}% | {c_r3:.2f}% | **{c_720['legacy_sr_pct']:.2f}%** | **{c_720['official_sr_pct']:.2f}%** (ID {c_720['id_official_sr_pct']:.1f}% / OOD {c_720['ood_official_sr_pct']:.1f}%) | **{c_nom['official_sr_pct']:.2f}%** | {c_nom['official_norm_score_pct']:.2f}% |"
        )
    md.append("")
    md.append("## 3. 协作 Agent 八项开发集（`train_raw`）vs 零重叠测试集（`eval_official`）核查")
    md.append("")
    md.append("| 任务 | 协作 Agent `train_raw` 开发 (/20) | 协作 Agent `train_raw` 复核 (/6) | `eval_official` 同切片官方判分 (/20) | `eval_official` 20 场景标准官方判分 (/20) | `eval_official` 同切片旧判分 (/20) | 开发集 − 官方测试集差值 |")
    md.append("|---|---:|---:|---:|---:|---:|---:|")
    for row in leakage_audit_rows:
        md.append(
            f"| `{row['task_id']}` | {row['train_raw_dev_20']} | {row['train_raw_recheck_6']} | **{row['eval_official_r720_20_off']}** | {row['eval_official_nom20_off']} | {row['eval_official_r720_20_leg']} | {row['gap_dev_minus_eval_r720_pp']:+.1f} pp |"
        )
    gap_tot = round(pct(dev_s_tot, dev_n_tot) - pct(eval_r720_off_tot, 160), 2)
    md.append(
        f"| **八项合计** | **{dev_s_tot}/160 ({pct(dev_s_tot, 160):.2f}%)** | **{rec_s_tot}/48 ({pct(rec_s_tot, 48):.2f}%)** | **{eval_r720_off_tot}/160 ({pct(eval_r720_off_tot, 160):.2f}%)** | **{eval_nom20_off_tot}/160 ({pct(eval_nom20_off_tot, 160):.2f}%)** | **{eval_r720_leg_tot}/160 ({pct(eval_r720_leg_tot, 160):.2f}%)** | **{gap_tot:+.2f} pp** |"
    )
    md.append("")
    md.append("## 4. 全量 36 任务逐项明细表")
    md.append("")
    md.append("| 任务 | 指令摘要 | 历史 R0 -> R3 (旧判分) | 70k 同切片旧判分 (/20) | 70k 同切片**官方判分** (ID/10, OOD/10) | 70k 20场景标准**官方判分** (/20) | 子阶段均分 | 第二步 RSI 分层 |")
    md.append("|---|---|---:|---:|---:|---:|---:|---|")
    for tid, pt in per_task.items():
        s720 = pt["r0_r3_apples_to_apples_20ep"]
        snom = pt["official_20scene_nominal"]
        md.append(
            f"| `{tid}` | {pt['prompt']} | {pt['prior_r0_legacy_sr_pct']:.0f}% -> {pt['prior_r3_legacy_sr_pct']:.0f}% | {s720['legacy_succ']}/20 ({s720['legacy_sr_pct']:.0f}%) | **{s720['official_succ']}/20 ({s720['official_sr_pct']:.0f}%)** [{s720['id_official_succ']}/10, {s720['ood_official_succ']}/10] | **{snom['official_succ']}/20 ({snom['official_sr_pct']:.0f}%)** | {pt['nom20_mean_stage_score']:.2f}/{pt['official_max_stages']} | {pt['rsi_tier']} |"
        )
    md.append("")
    md.append("## 5. 面向第二步（基于 70k 的 Agent-RSI 闭环微调）的 36 任务分层诊断")
    md.append("")
    for tier_name in [
        "Tier-A 强锚点任务 (>=70%)",
        "Tier-B RSI 核心救活甜区",
        "Tier-C 弱信号/边缘可救任务",
        "Tier-D 零进展硬瓶颈任务",
    ]:
        t_list = tier_buckets.get(tier_name, [])
        md.append(f"### {tier_name}（共 {len(t_list)} 项）")
        if not t_list:
            md.append("- 无")
        else:
            for tid in t_list:
                pt = per_task[tid]
                s720 = pt["r0_r3_apples_to_apples_20ep"]
                snom = pt["official_20scene_nominal"]
                md.append(
                    f"- `{tid}`：官方 20 场景 **{snom['official_sr_pct']:.0f}%**（子阶段 `{pt['nom20_mean_stage_score']:.2f}/{pt['official_max_stages']}`），同切片官方 **{s720['official_sr_pct']:.0f}%** / 旧判分 **{s720['legacy_sr_pct']:.0f}%** — _{pt['prompt']}_"
                )
        md.append("")

    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[ReportOK] Wrote {OUT_JSON} and {OUT_MD}")


if __name__ == "__main__":
    main()
