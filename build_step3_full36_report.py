"""Pair the two blind runs and report episode-level uncertainty."""
import json
from pathlib import Path

import numpy as np

root = Path(__file__).parent
dataset = json.loads((root / "locoman_70k_step3_dataset_summary.json").read_text())
harvest = json.loads((root / "locoman_70k_step3_harvest_summary.json").read_text())
prior = json.loads((root / "locoman_36tasks_3round_summary.json").read_text())["official_blind_evaluations"]
tiers = json.loads((root / "locoman_70k_eval_official_36tasks_summary.json").read_text())["rsi_triage_tiers"]
tier = {tid: name.split()[0].removeprefix("Tier-") for name, tasks in tiers.items() for tid in tasks}
rng = np.random.default_rng(20261214)


def load_run(name):
    rows = (root / name).read_text().splitlines()
    run = {(r["task_id"], r["scene_idx"], r["suite"]): r for r in map(json.loads, rows)}
    assert len(rows) == len(run) == 1080
    return run


def paired(keys):
    n = len(keys)
    a = [before[k] for k in keys]
    b = [after[k] for k in keys]
    change = np.array([y["official_success"] - x["official_success"] for x, y in zip(a, b)])
    losses, ties, wins = np.bincount(change + 1, minlength=3).tolist()
    # Resampling paired differences is equivalent to sampling their three counts.
    draws = rng.multinomial(n, np.array([losses, ties, wins]) / n, size=10000)
    ci = np.percentile(100 * (draws[:, 2] - draws[:, 0]) / n, [2.5, 97.5])
    result = dict(n=n, wins=wins, losses=losses, ties=ties, delta_pp=round(100 * (wins-losses)/n, 2),
                  ci95_pp=ci.round(2).tolist())
    for label, rows in (("before", a), ("after", b)):
        result[label] = {"successes": sum(r["official_success"] for r in rows)}
        for metric in ("official_success", "official_norm_score", "legacy_success", "fall_official"):
            result[label][metric] = round(100 * sum(r[metric] for r in rows) / n, 2)
    return result


def table(groups):
    rows = ["| 范围 | 回合 | 官方成功率 | 变化 [95% CI] | 胜 / 负 | 阶段得分 | V5 成功率 | 官方跌倒率 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for label, r in groups.items():
        a, b = r["before"], r["after"]
        lo, hi = r["ci95_pp"]
        rows.append(f"| {label} | {r['n']} | {a['official_success']:.2f} → {b['official_success']:.2f} "
                    f"| {r['delta_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}] | {r['wins']} / {r['losses']} "
                    f"| {a['official_norm_score']:.2f} → {b['official_norm_score']:.2f} "
                    f"| {a['legacy_success']:.2f} → {b['legacy_success']:.2f} "
                    f"| {a['fall_official']:.2f} → {b['fall_official']:.2f} |")
    return "\n".join(rows)


before = load_run("locoman_70k_eval_official_1080.jsonl")
after = load_run("locoman_70k_step3_full36_eval_1080.jsonl")
keys = sorted(before)
assert before.keys() == after.keys()
for k in keys:
    for field in ("job_id", "shard_idx", "host", "gpu", "policy_seed", "stance_offset", "pert_seed", "in_r0_r3_720"):
        assert before[k][field] == after[k][field], (k, field)

overall = {
    "官方标称场景": paired([k for k in keys if k[2] == "nominal"]),
    "R0–R3 同口径": paired([k for k in keys if k[1] < 10]),
    "同口径 ID": paired([k for k in keys if k[1] < 10 and k[2] == "nominal"]),
    "同口径 OOD": paired([k for k in keys if k[2] == "perturbed"]),
    "全部回合": paired(keys),
}
active = set(dataset["copies_by_task"])
groups = {
    "B 类 · 加入救援数据": active,
    "B 类 · 仅保留基座数据": {t for t in tier if tier[t] == "B"} - active,
    "A 类 · 锚点": {t for t in tier if tier[t] == "A"},
    "C / D 类": {t for t in tier if tier[t] in ("C", "D")},
}
by_tier = {label: paired([k for k in keys if k[0] in tasks]) for label, tasks in groups.items()}
by_category = {c: paired([k for k in keys if before[k]["category"] == c])
               for c in sorted({r["category"] for r in before.values()})}
by_task = {t: paired([k for k in keys if k[0] == t]) for t in sorted(tier)}
history = {k: prior[k]["overall"] for k in ("r0_base", "r3_agent_rsi")}
summary = dict(paired_episodes=len(keys), bootstrap_resamples=10000, seed=20261214, overall=overall,
               per_tier=by_tier, per_category=by_category, per_task=by_task, baseline_tiers=tier,
               prior_legacy=history, dataset=dataset, harvest=harvest)
(root / "locoman_70k_step3_full36_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

full = overall["全部回合"]
nom = overall["官方标称场景"]
anchor = by_tier["A 类 · 锚点"]
raw = sum(r["rescued_saved_raw"] for r in harvest.values())
used = sum(harvest[t]["rescued_strict_zero_planner"] for t in active)
bi = by_category["Bimanual-Coordination"]
p6 = dataset["hand_counts"]["Postural-Adaptation/task6"]
report = f"""# LocoMan 36 项任务盲测｜70k 基座与 Step 3

全部 1,080 个配对回合中，官方判定的成功次数从 **{full['before']['successes']} 变为 {full['after']['successes']}**，
成功率变化 **{full['delta_pp']:+.2f} 个百分点**，95% 置信区间为 [{full['ci95_pp'][0]:+.2f}, {full['ci95_pp'][1]:+.2f}]。
区间跨过零，现有结果不足以确认整体成功率稳定提升。
官方 20 场景标称集变化 {nom['delta_pp']:+.2f} 个百分点，10 项 A 类锚点任务变化 {anchor['delta_pp']:+.2f} 个百分点。

## 评测范围

{table(overall)}

表中箭头从 70k 基座指向 Step 3。成功率、归一化阶段得分与跌倒率均以百分比表示，变化量和区间以百分点表示。
胜指原失败、现成功，负指原成功、现失败。按回合配对重采样 10,000 次，取成功率差的第 2.5 和 97.5 百分位。
各切片有重叠，不能相加。单任务仅 30 个回合，区间未做多重比较校正。

同口径切片包含场景 0–9 的 360 个标称回合和 360 个扰动回合。历史 R0 和 R3 的 V5 成功率分别为
{history['r0_base']['sr_pct']:.2f}% 和 {history['r3_agent_rsi']['sr_pct']:.2f}%，可与表中同口径行的 V5 列比较。

## 训练与盲测协议

保留全部 {dataset['base_episodes']:,} 条基座演示各一次。去重后的 {raw} 条救援轨迹中，{dataset['strict_rescues']} 条通过零规划器筛选，
{used} 条通过用手一致性筛选，按任务加入 {dataset['rescued_episode_copies']} 份，合计 {dataset['total_episodes']:,} 条、{dataset['total_frames']:,} 帧。
Postural-Adaptation/task6 的基座样本左手 {p6["base_sample"]["L"]} 条、右手 {p6["base_sample"]["R"]} 条，{p6["strict"]["R"]} 条合格救援轨迹全为右手，因此该任务仅使用原始演示。

从 checkpoint-70000 微调 1,200 步，全局批量 48，学习率 2×10⁻⁵。归一化统计文件与原模型逐字节一致。
WiSE-FT 采用 55% 微调权重与 45% 基座权重。救援数据仅来自 train_raw。
盲测仅使用 eval_official，沿用基座的任务、场景、扰动与策略种子。两套判分器独立记录结果，推理时无在线干预或回退。

## 分层表现

{table(by_tier)}

## 六类任务

双手协作贡献了大部分净增成功回合（{bi['wins']} 胜、{bi['losses']} 负，净增 {bi['wins']-bi['losses']} 次）。
长时序执行和全身协调的成功率分别变化 {by_category['Long-Horizon-Execution']['delta_pp']:+.2f} 和 {by_category['Whole-Body-Coordination']['delta_pp']:+.2f} 个百分点。

{table(by_category)}

## 逐项结果

{table({f"{tier[t]} · {t}": r for t, r in by_task.items()})}
"""
(root / "locoman_70k_step3_full36_report.md").write_text(report)
