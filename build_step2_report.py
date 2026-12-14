#!/usr/bin/env python3
"""Generate Step 2 Paired Zero-Overlap eval_official Comparison Report:
Official LocoMan checkpoint-70000 Base vs 70k + Step 2 Whole-Body & Sub-Stage Ratchet Agent-RSI.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path("/Users/zed/code/rsi")
BASE_1080_JSONL = ROOT / "locoman_70k_eval_official_1080.jsonl"

TARGET_6_TASKS = [
    "Upper-Body-Manipulation/task6",
    "Postural-Adaptation/task5",
    "Postural-Adaptation/task6",
    "Whole-Body-Coordination/task2",
    "Long-Horizon-Execution/task3",
    "Long-Horizon-Execution/task2",
]

ANCHOR_6_TASKS = [
    "Lower-Body-Control/task6",
    "Upper-Body-Manipulation/task3",
    "Bimanual-Coordination/task4",
    "Postural-Adaptation/task4",
    "Whole-Body-Coordination/task6",
    "Long-Horizon-Execution/task6",
]


def pct(num: float, den: float) -> float:
    return round(100.0 * num / den, 2) if den > 0 else 0.0


def paired_stats(base_recs: list[dict[str, Any]], new_map: dict[tuple[str, int, str], dict[str, Any]], field: str = "official_success") -> dict[str, Any]:
    n = len(base_recs)
    b_succ = 0
    a_succ = 0
    l2w = 0
    w2l = 0
    b_norm = 0.0
    a_norm = 0.0

    # Group diffs by (task_id, scene_idx) for cluster-paired bootstrap CI
    by_scene: dict[tuple[str, int], list[float]] = defaultdict(list)
    for br in base_recs:
        key = (br["task_id"], int(br["scene_idx"]), br["suite"])
        ar = new_map[key]
        bv = int(bool(br[field]))
        av = int(bool(ar[field]))
        b_succ += bv
        a_succ += av
        if bv == 0 and av == 1:
            l2w += 1
        elif bv == 1 and av == 0:
            w2l += 1
        b_norm += float(br["official_norm_score"])
        a_norm += float(ar["official_norm_score"])
        by_scene[(br["task_id"], int(br["scene_idx"]))].append(float(av - bv))

    rng = np.random.default_rng(20261214)
    clusters = list(by_scene.values())
    m = len(clusters)
    boot_diffs = []
    if m > 1:
        for _ in range(5000):
            idxs = rng.integers(0, m, size=m)
            vals = [x for ii in idxs for x in clusters[int(ii)]]
            boot_diffs.append(100.0 * float(np.mean(vals)))
        ci_low, ci_high = round(float(np.percentile(boot_diffs, 2.5)), 2), round(float(np.percentile(boot_diffs, 97.5)), 2)
    else:
        ci_low = ci_high = round(pct(a_succ, n) - pct(b_succ, n), 2)

    return {
        "n": n,
        "base_succ": b_succ,
        "base_sr_pct": pct(b_succ, n),
        "new_succ": a_succ,
        "new_sr_pct": pct(a_succ, n),
        "delta_pp": round(pct(a_succ, n) - pct(b_succ, n), 2),
        "ci95_pp": [ci_low, ci_high],
        "lose_to_win": l2w,
        "win_to_lose": w2l,
        "base_norm_pct": round(100.0 * b_norm / max(1, n), 2),
        "new_norm_pct": round(100.0 * a_norm / max(1, n), 2),
        "delta_norm_pp": round(100.0 * (a_norm - b_norm) / max(1, n), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-jsonl", type=Path, required=True)
    ap.add_argument("--harvest-jsonl", type=Path, required=True)
    ap.add_argument("--tag", default="step2")
    ap.add_argument("--out-json", type=Path, default=ROOT / "locoman_70k_step2_rsi_summary.json")
    ap.add_argument("--out-md", type=Path, default=ROOT / "locoman_70k_step2_rsi_report.md")
    args = ap.parse_args()

    base_map: dict[tuple[str, int, str], dict[str, Any]] = {}
    for ln in BASE_1080_JSONL.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            base_map[(r["task_id"], int(r["scene_idx"]), r["suite"])] = r

    new_map: dict[tuple[str, int, str], dict[str, Any]] = {}
    for ln in args.eval_jsonl.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            new_map[(r["task_id"], int(r["scene_idx"]), r["suite"])] = r

    assert len(new_map) == 360, f"Expected 360 paired eval records, got {len(new_map)}"

    # Harvest summary
    harvest_by_task: dict[str, dict[str, Any]] = defaultdict(lambda: {"total": 0, "pure": 0, "rescued": 0, "saved": 0, "labels": Counter()})
    for ln in args.harvest_jsonl.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            ht = harvest_by_task[r["task_id"]]
            ht["total"] += 1
            ht["pure"] += int(bool(r["pure_success"]))
            ht["rescued"] += int(bool(r["rescued_success"]))
            ht["saved"] += int(bool(r["accepted_for_train"]))
            if r.get("win_label"):
                ht["labels"][r["win_label"]] += 1

    def slice_recs(tasks: list[str], mode: str) -> list[dict[str, Any]]:
        out = []
        for (tid, sc, suite), br in sorted(base_map.items()):
            if tid not in tasks or (tid, sc, suite) not in new_map:
                continue
            if mode == "all30":
                out.append(br)
            elif mode == "nom20" and suite == "nominal":
                out.append(br)
            elif mode == "r720" and sc < 10:
                out.append(br)
            elif mode == "id10" and suite == "nominal" and sc < 10:
                out.append(br)
            elif mode == "ood10" and suite == "perturbed" and sc < 10:
                out.append(br)
        return out

    tgt_summary = {
        "all_180": paired_stats(slice_recs(TARGET_6_TASKS, "all30"), new_map),
        "official_20scene_nominal_120": paired_stats(slice_recs(TARGET_6_TASKS, "nom20"), new_map),
        "r0_r3_slice_120": paired_stats(slice_recs(TARGET_6_TASKS, "r720"), new_map),
        "id_60": paired_stats(slice_recs(TARGET_6_TASKS, "id10"), new_map),
        "ood_60": paired_stats(slice_recs(TARGET_6_TASKS, "ood10"), new_map),
        "legacy_r0_r3_slice_120": paired_stats(slice_recs(TARGET_6_TASKS, "r720"), new_map, field="legacy_success"),
    }
    anc_summary = {
        "all_180": paired_stats(slice_recs(ANCHOR_6_TASKS, "all30"), new_map),
        "official_20scene_nominal_120": paired_stats(slice_recs(ANCHOR_6_TASKS, "nom20"), new_map),
        "r0_r3_slice_120": paired_stats(slice_recs(ANCHOR_6_TASKS, "r720"), new_map),
        "id_60": paired_stats(slice_recs(ANCHOR_6_TASKS, "id10"), new_map),
        "ood_60": paired_stats(slice_recs(ANCHOR_6_TASKS, "ood10"), new_map),
    }

    per_task_stats: dict[str, Any] = {}
    for tid in TARGET_6_TASKS + ANCHOR_6_TASKS:
        per_task_stats[tid] = {
            "group": "target_tierB" if tid in TARGET_6_TASKS else "anchor_holdout",
            "all_30": paired_stats(slice_recs([tid], "all30"), new_map),
            "nom_20": paired_stats(slice_recs([tid], "nom20"), new_map),
            "r720_20": paired_stats(slice_recs([tid], "r720"), new_map),
            "id_10": paired_stats(slice_recs([tid], "id10"), new_map),
            "ood_10": paired_stats(slice_recs([tid], "ood10"), new_map),
        }

    harvest_serializable = {
        tid: {**{k: v for k, v in d.items() if k != "labels"}, "win_labels": dict(d["labels"])}
        for tid, d in harvest_by_task.items()
    }

    payload = {
        "tag": args.tag,
        "harvest_train_raw_summary": harvest_serializable,
        "target_6_tasks_eval_official": tgt_summary,
        "anchor_6_tasks_eval_official": anc_summary,
        "per_task_eval_official": per_task_stats,
    }
    args.out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md: list[str] = []
    md.append("# 第二步实验报告：基于官方 `checkpoint-70000` 的全身流形 + 子阶段棘轮 Agent-RSI 闭环验证")
    md.append("")
    md.append("## 1. 零重叠训练池（`train_raw`）Agent 救活采集统计")
    md.append("")
    md.append("| 目标任务 | 采集回合数 | 70k 自然成功 | **Agent 败转胜救活** | 通过质量门控入库 | 主要获胜纠偏原语 |")
    md.append("|---|---:|---:|---:|---:|---|")
    tot_h = tot_p = tot_r = tot_s = 0
    for tid in TARGET_6_TASKS:
        hd = harvest_by_task[tid]
        tot_h += hd["total"]
        tot_p += hd["pure"]
        tot_r += hd["rescued"]
        tot_s += hd["saved"]
        top_lbls = ", ".join(f"`{k}`×{v}" for k, v in hd["labels"].most_common(3)) or "—"
        md.append(f"| `{tid}` | {hd['total']} | {hd['pure']} ({pct(hd['pure'], hd['total']):.1f}%) | **{hd['rescued']}** | **{hd['saved']}** | {top_lbls} |")
    fail_pool = max(1, tot_h - tot_p)
    md.append(f"| **六项合计** | **{tot_h}** | **{tot_p} ({pct(tot_p, tot_h):.1f}%)** | **{tot_r} (占失败样本 {pct(tot_r, fail_pool):.1f}%)** | **{tot_s}** | — |")
    md.append("")
    md.append("## 2. 零重叠官方测试集（`eval_official`）配对盲测总表（纯策略闭环，零在线干预）")
    md.append("")
    md.append("| 任务组与评测切片 | 70k 原始基座 | **70k + Agent-RSI** | **净提升 (百分点)** | 配对 95% CI | 败转胜 / 胜转败 | 子阶段完成度变化 |")
    md.append("|---|---:|---:|---:|---:|---:|---:|")
    for label, st in [
        ("**目标 6 项 · 全量 180 回合 (20标准+10扰动)**", tgt_summary["all_180"]),
        ("目标 6 项 · 官方 20 场景标准集 (120 回合)", tgt_summary["official_20scene_nominal_120"]),
        ("**目标 6 项 · R0–R3 同口径切片 (120 回合)**", tgt_summary["r0_r3_slice_120"]),
        ("　├ 标准站位 ID (60 回合)", tgt_summary["id_60"]),
        ("　└ 扰动站位 OOD (60 回合)", tgt_summary["ood_60"]),
        ("锚点保留 6 项 (跨 6 大类) · 全量 180 回合", anc_summary["all_180"]),
        ("锚点保留 6 项 · 官方 20 场景标准集 (120 回合)", anc_summary["official_20scene_nominal_120"]),
    ]:
        md.append(
            f"| {label} | {st['base_succ']}/{st['n']} ({st['base_sr_pct']:.2f}%) | **{st['new_succ']}/{st['n']} ({st['new_sr_pct']:.2f}%)** | "
            f"**{st['delta_pp']:+.2f} pp** | [{st['ci95_pp'][0]:+.2f}, {st['ci95_pp'][1]:+.2f}] | "
            f"{st['lose_to_win']} / {st['win_to_lose']} | {st['base_norm_pct']:.1f}% -> {st['new_norm_pct']:.1f}% ({st['delta_norm_pp']:+.1f} pp) |"
        )
    md.append("")
    md.append("## 3. 逐任务前后配对对比（`eval_official` 官方判分器）")
    md.append("")
    md.append("| 任务 | 组别 | 官方 20 场景标准集 (/20) | R0–R3 同切片 (/20) | 扰动站位 OOD (/10) | 全量 30 回合净变化 | 败转胜 / 胜转败 |")
    md.append("|---|---|---:|---:|---:|---:|---:|")
    for tid in TARGET_6_TASKS + ANCHOR_6_TASKS:
        pt = per_task_stats[tid]
        g_lbl = "目标救活" if pt["group"] == "target_tierB" else "锚点防遗忘"
        n20, r20, o10, a30 = pt["nom_20"], pt["r720_20"], pt["ood_10"], pt["all_30"]
        md.append(
            f"| `{tid}` | {g_lbl} | {n20['base_succ']} -> **{n20['new_succ']}** ({n20['delta_pp']:+.0f} pp) | "
            f"{r20['base_succ']} -> **{r20['new_succ']}** ({r20['delta_pp']:+.0f} pp) | "
            f"{o10['base_succ']} -> **{o10['new_succ']}** ({o10['delta_pp']:+.0f} pp) | "
            f"{a30['base_sr_pct']:.1f}% -> **{a30['new_sr_pct']:.1f}%** (**{a30['delta_pp']:+.1f} pp**) | "
            f"{a30['lose_to_win']} / {a30['win_to_lose']} |"
        )

    args.out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[Step2ReportOK] Wrote {args.out_json} and {args.out_md}")


if __name__ == "__main__":
    main()
