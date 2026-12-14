"""Recompute paired blind success differences from local episode records."""
import json
from pathlib import Path

import numpy as np

root = Path(__file__).parent
tiers = json.loads((root / "locoman_70k_eval_official_36tasks_summary.json").read_text())["rsi_triage_tiers"]
tier = {task: name.split()[0] for name, tasks in tiers.items() for task in tasks}
streams = json.loads((root / "locoman_70k_step4c_clean_streams_summary.json").read_text())
targets = {t for t in tier if tier[t] == "Tier-B"}
assert set(streams["continuations"]["copies"]) == set(streams["transitions"]["copies"]) == targets
assert not streams["gated"] and streams["pre_failure_drift_frames"] == 0
assert streams["continuation_count"] - sum(t.get("legacy_sliced", 0) for t in streams["tasks"].values()) == 248

runs = {}
for label, stem in (("70k", "eval_official"), ("Step3", "step3_full36_eval"),
                    ("R2", "step4_r2_eval"), ("Clean", "step4c_clean_eval")):
    rows = map(json.loads, (root / f"locoman_70k_{stem}_1080.jsonl").open())
    runs[label] = sorted(rows, key=lambda r: r["job_id"])
base = runs["70k"]
assert len(base) == len({(r["task_id"], r["scene_idx"], r["suite"]) for r in base}) == 1080
fields = ("job_id", "shard_idx", "task_id", "category", "scene_idx", "suite", "policy_seed", "stance_offset", "pert_seed")
for i, (a, b, c, d) in enumerate(zip(*runs.values(), strict=True)):
    assert a["job_id"] == i and all(a[k] == b[k] == c[k] == d[k] for k in fields), i

rng = np.random.default_rng(20261214)
metrics = ("official_success", "official_norm_score", "legacy_success", "fall_official")
data = np.array([[[r[k] for k in metrics] for r in rows] for rows in runs.values()])
summary = {}
lines = [
    "# Step 4C 配对盲测",
    "",
    "四项指标按 70k → Step 3 → R2（保留 SONIC 步态窗口）→ Clean（70/15/15，融合 0.58/0.45）排列，单位为 %。阶段分为每回合官方归一化分的均值。",
    "后三列为 Clean 相对各参照的官方成功率差（百分点）、95% 区间和胜/负回合数。胜指参照失败且 Clean 成功，负则相反。",
    "按回合配对重采样 10,000 次（种子 20261214），取 2.5% 和 97.5% 分位数。区间未校正多重比较。",
    "分层沿用 70k 盲测结果。标称含场景 00–19，ID 为其前十个，OOD 为前十个的站姿扰动版。R0–R3 口径合并 ID 与 OOD。",
    "各切片有重叠。过滤规则、复制上限、混合比例、训练步数和融合系数同时变化，无法单独归因。",
]


def section(name):
    lines.extend(["", f"## {name}", "",
                  "| 范围 | 回合 | 官方成功率 | 阶段分 | V5 成功率 | 官方跌倒率 | 相对 70k | 相对 Step 3 | 相对 R2 |",
                  "|---|---:|---|---|---|---|---|---|---|"])


def report(name, mask, n):
    assert mask.sum() == n, name
    scores = data[:, mask]
    means = (100 * scores.mean(axis=1)).round(2)
    result = summary[name] = {"n": n}
    for label, values, episodes in zip(runs, means, scores):
        result[label] = dict(zip(metrics, values.tolist()), successes=int(episodes[:, 0].sum()))
    cells = [name, str(n)] + [" → ".join(f"{v:.2f}" for v in column) for column in means.T]
    for i, ref in enumerate(("70k", "Step3", "R2")):
        diff = scores[-1, :, 0] - scores[i, :, 0]
        losses, ties, wins = np.bincount(diff.astype(int) + 1, minlength=3).tolist()
        # Sampling the three difference counts exactly reproduces paired episode resampling.
        draws = rng.multinomial(n, np.array([losses, ties, wins]) / n, size=10000)
        lo, hi = np.percentile(100 * (draws[:, 2] - draws[:, 0]) / n, [2.5, 97.5]).round(2).tolist()
        delta = round(100 * (wins - losses) / n, 2)
        result[f"vs_{ref}"] = dict(delta_pp=delta, ci95_pp=[lo, hi], wins=wins, losses=losses, ties=ties)
        cells.append(f"{delta:+.2f} [{lo:+.2f}, {hi:+.2f}] {wins}/{losses}")
    lines.append("| " + " | ".join(cells) + " |")


tasks = np.array([r["task_id"] for r in base])
categories = np.array([r["category"] for r in base])
groups = np.array([tier[t] for t in tasks])
nominal = np.array([r["suite"] == "nominal" for r in base])
first_ten = np.array([r["scene_idx"] < 10 for r in base])
for name, title, mask, count in (
    ("Tier-B", "主评测 · 23 项目标任务", groups == "Tier-B", 23),
    ("Tier-A", "保留能力 · 10 项锚点", groups == "Tier-A", 10),
    ("Full", "全部 36 项", np.ones(len(base), dtype=bool), 36),
):
    section(title)
    report(name, mask, count * 30)
    report(name + " 标称", mask & nominal, count * 20)
    report(name + " OOD", mask & ~nominal, count * 10)
    if name != "Tier-A":
        report(name + " ID", mask & first_ten & nominal, count * 10)
        report(name + " R0–R3", mask & first_ten, count * 20)

section("六类动作")
for category in np.unique(categories):
    report(category, categories == category, 180)
section("逐任务")
for task in np.unique(tasks):
    report(task, tasks == task, 30)

(root / "locoman_70k_step4c_clean_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
(root / "locoman_70k_step4c_clean_report.md").write_text("\n".join(lines) + "\n")
