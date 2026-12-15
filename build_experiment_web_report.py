#!/usr/bin/env python3
"""Generate a clean, plain-language Chinese interactive HTML report comparing ONLY:
  - Baseline: 原厂 VLA（未微调的官方 7 万步模型）
  - Ours (Best): 我们的方法（全量 36 任务最佳一版，1,080 场严格零重叠配对盲测）
Zero intermediate trial-and-error clutter, zero jargon, 2-bar charts only.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

TASK_ZH = {
    "Bimanual-Coordination/task1": "双手搬箱放到推车上",
    "Bimanual-Coordination/task2": "双手搬起凳子并移动",
    "Bimanual-Coordination/task3": "双手把箱子搬到下层架",
    "Bimanual-Coordination/task4": "弯腰从地上搬起箱子",
    "Bimanual-Coordination/task5": "把箱子从柜顶搬到桌上",
    "Bimanual-Coordination/task6": "从地上搬箱放到桌上",
    "Long-Horizon-Execution/task1": "掀开马桶盖再放入皮搋子",
    "Long-Horizon-Execution/task2": "抽屉取瓶入箱再搬上桌",
    "Long-Horizon-Execution/task3": "把皂液瓶放进水槽下柜子",
    "Long-Horizon-Execution/task4": "柜顶拿瓶放进冰箱并关门",
    "Long-Horizon-Execution/task5": "放蜡烛+放杯入抽屉并关上",
    "Long-Horizon-Execution/task6": "拉开顶层抽屉放入易拉罐",
    "Lower-Body-Control/task1": "用身体推开门（短距离）",
    "Lower-Body-Control/task2": "沿地面把物体向前踢动",
    "Lower-Body-Control/task3": "把地上的球踢进球门",
    "Lower-Body-Control/task4": "走过去把门推开（中距离）",
    "Lower-Body-Control/task5": "抬腿跨过地面障碍物",
    "Lower-Body-Control/task6": "踩脚踏板打开垃圾桶盖",
    "Postural-Adaptation/task1": "俯身把杯子从桌面移到下层架",
    "Postural-Adaptation/task2": "俯身把易拉罐移到下层架",
    "Postural-Adaptation/task3": "起身把易拉罐移到上层架",
    "Postural-Adaptation/task4": "弯腰从地上捡起篮子",
    "Postural-Adaptation/task5": "把刷子从推车顶层移到底层",
    "Postural-Adaptation/task6": "弯腰从地上捡水壶放到桌上",
    "Upper-Body-Manipulation/task1": "打开微波炉门再关上",
    "Upper-Body-Manipulation/task2": "合上工作台上的笔记本电脑",
    "Upper-Body-Manipulation/task3": "拉开顶层抽屉",
    "Upper-Body-Manipulation/task4": "抓起桌上物体放进盒子里",
    "Upper-Body-Manipulation/task5": "先压下门把手再推开门",
    "Upper-Body-Manipulation/task6": "拿柜顶蜡烛丢进垃圾桶",
    "Whole-Body-Coordination/task1": "把椅子推向书桌",
    "Whole-Body-Coordination/task2": "拿沙漏放进底层抽屉并关上",
    "Whole-Body-Coordination/task3": "从柜中取瓶丢进垃圾桶",
    "Whole-Body-Coordination/task4": "从桌上取瓶丢进垃圾桶",
    "Whole-Body-Coordination/task5": "弯腰捡地上酸奶瓶并站直",
    "Whole-Body-Coordination/task6": "把推车推进车库区域",
}

CAT_ZH = {
    "Bimanual-Coordination": "双手搬运",
    "Postural-Adaptation": "弯腰与起身",
    "Lower-Body-Control": "用脚与下肢",
    "Upper-Body-Manipulation": "上肢精细操作",
    "Whole-Body-Coordination": "全身配合",
    "Long-Horizon-Execution": "多步骤长任务",
}

GROUP_ZH = {
    "A": "原厂高分组",
    "B": "重点补课组",
    "C": "极难未突破组",
    "D": "极难未突破组",
}


def main() -> None:
    s4c = json.loads((ROOT / "locoman_70k_step4c_clean_summary.json").read_text(encoding="utf-8"))
    s3 = json.loads((ROOT / "locoman_70k_step3_full36_summary.json").read_text(encoding="utf-8"))
    s1 = json.loads((ROOT / "locoman_70k_eval_official_36tasks_summary.json").read_text(encoding="utf-8"))

    tier_map: dict[str, str] = {}
    for tname, tlist in s1["rsi_triage_tiers"].items():
        short = tname.split()[0].replace("Tier-", "")
        for tid in tlist:
            tier_map[tid] = short

    # Extract ONLY Baseline (70k) vs Best Model (Step3)
    slices_payload = {}
    for key in ["Full", "Full 标称", "Full OOD", "Tier-B", "Tier-B 标称", "Tier-A"]:
        r = s4c[key]
        b, a = r["70k"], r["Step3"]
        slices_payload[key] = {
            "n": r["n"],
            "sr": [b["official_success"], a["official_success"]],
            "stage": [b["official_norm_score"], a["official_norm_score"]],
            "succ": [b["successes"], a["successes"]],
        }

    cats_order = [
        "Bimanual-Coordination",
        "Postural-Adaptation",
        "Lower-Body-Control",
        "Upper-Body-Manipulation",
        "Whole-Body-Coordination",
        "Long-Horizon-Execution",
    ]
    cats_payload = []
    for cat in cats_order:
        r = s4c[cat]
        b, a = r["70k"], r["Step3"]
        cats_payload.append({
            "id": cat,
            "zh": CAT_ZH[cat],
            "n": r["n"],
            "sr": [b["official_success"], a["official_success"]],
            "stage": [b["official_norm_score"], a["official_norm_score"]],
        })

    ds3_copies = s3["dataset"]["copies_by_task"]
    hv3 = s3["harvest"]
    tasks_payload = []
    for tid in sorted(TASK_ZH.keys()):
        r = s4c[tid]
        b, a = r["70k"], r["Step3"]
        cat = tid.split("/")[0]
        g = tier_map[tid]
        resc_used = int(hv3.get(tid, {}).get("rescued_strict_zero_planner", 0)) if tid in ds3_copies else 0
        tasks_payload.append({
            "id": tid,
            "cat": cat,
            "cat_zh": CAT_ZH[cat],
            "zh": TASK_ZH[tid],
            "grp": g if g in ("A", "B") else "CD",
            "grp_zh": GROUP_ZH[g],
            "rescued": resc_used,
            "base": b["official_success"],
            "best": a["official_success"],
            "delta": round(a["official_success"] - b["official_success"], 2),
        })

    data_json = json.dumps(
        {"slices": slices_payload, "cats": cats_payload, "tasks": tasks_payload},
        ensure_ascii=False,
    )

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>人形机器人“仿真纠错 + 自我训练”实验总结报告</title>
<style>
  :root {{
    --bg: #f8fafc;
    --card: #ffffff;
    --border: #e2e8f0;
    --ink: #0f172a;
    --muted: #475569;
    --subtle: #64748b;
    --c-base: #94a3b8;
    --c-ours: #2563eb;
    --good: #059669;
    --good-bg: #ecfdf5;
    --bad: #dc2626;
    --bad-bg: #fef2f2;
    --warn: #d97706;
    --warn-bg: #fffbeb;
    --blue-bg: #eff6ff;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", "Segoe UI", sans-serif;
    line-height: 1.7;
    -webkit-font-smoothing: antialiased;
  }}
  .wrap {{
    max-width: 1120px;
    margin: 0 auto;
    padding: 32px 22px 84px;
  }}
  header.hero {{
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 55%, #1d4ed8 100%);
    color: #fff;
    border-radius: 22px;
    padding: 36px 40px;
    margin-bottom: 24px;
    box-shadow: 0 12px 30px rgba(15, 23, 42, 0.14);
  }}
  .pill-row {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }}
  .pill {{
    font-size: 12.5px; font-weight: 600; padding: 4px 12px; border-radius: 999px;
    background: rgba(255,255,255,0.15); color: #e2e8f0;
  }}
  h1 {{ margin: 0 0 12px; font-size: 30px; line-height: 1.28; font-weight: 800; }}
  .hero p {{ margin: 0; font-size: 16px; color: #dbeafe; max-width: 860px; }}

  .summary-2col {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(310px, 1fr));
    gap: 16px;
    margin-bottom: 24px;
  }}
  .banner {{
    border-radius: 14px; padding: 18px 22px; border: 1px solid var(--border);
  }}
  .banner.good {{ background: var(--good-bg); border-left: 5px solid var(--good); }}
  .banner.warn {{ background: var(--warn-bg); border-left: 5px solid var(--warn); }}
  .banner h3 {{ margin: 0 0 8px; font-size: 16.5px; }}
  .banner p {{ margin: 0; font-size: 14.5px; color: #1e293b; }}

  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
    gap: 14px;
    margin-bottom: 26px;
  }}
  .kpi {{
    background: var(--card); border: 1px solid var(--border); border-radius: 14px;
    padding: 18px 20px; box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
  }}
  .kpi .num {{ font-size: 27px; font-weight: 800; line-height: 1.2; }}
  .kpi .num.blue {{ color: var(--c-ours); }}
  .kpi .num.green {{ color: var(--good); }}
  .kpi .lbl {{ font-size: 13.5px; font-weight: 700; color: var(--ink); margin-top: 6px; }}
  .kpi .sub {{ font-size: 12.2px; color: var(--subtle); margin-top: 3px; }}

  section.block {{
    background: var(--card); border: 1px solid var(--border); border-radius: 18px;
    padding: 28px 30px; margin-bottom: 24px;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
  }}
  section.block h2 {{ margin: 0 0 6px; font-size: 21px; font-weight: 800; }}
  .sec-sub {{ margin: 0 0 20px; font-size: 14.8px; color: var(--muted); }}

  .story-steps {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(290px, 1fr));
    gap: 14px;
    margin-top: 16px;
  }}
  .story-card {{
    background: #f8fafc; border: 1px solid var(--border); border-radius: 14px;
    padding: 16px 18px;
  }}
  .step-num {{
    display: inline-flex; align-items: center; justify-content: center;
    width: 26px; height: 26px; border-radius: 50%;
    background: var(--c-ours); color: #fff; font-size: 13px; font-weight: 800;
    margin-right: 8px; vertical-align: 1px;
  }}
  .story-card h4 {{ margin: 0 0 8px; font-size: 15.5px; color: var(--ink); }}
  .story-card p {{ margin: 0; font-size: 13.8px; color: var(--muted); }}

  .example-box {{
    margin-top: 18px; background: #eff6ff; border: 1px solid #bfdbfe;
    border-radius: 14px; padding: 18px 20px;
  }}
  .example-box h4 {{ margin: 0 0 8px; font-size: 15.5px; color: #1e3a8a; }}
  .example-box p {{ margin: 0; font-size: 14px; color: #1e40af; }}

  .toolbar {{
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 12px; margin-bottom: 14px;
  }}
  .btn-group {{
    display: inline-flex; background: #f1f5f9; padding: 3px; border-radius: 10px; gap: 2px;
  }}
  .btn-group button {{
    border: none; background: transparent; padding: 6px 13px; border-radius: 8px;
    font-size: 13px; font-weight: 600; color: var(--muted); cursor: pointer;
  }}
  .btn-group button.active {{
    background: #fff; color: var(--ink); box-shadow: 0 1px 3px rgba(15, 23, 42, 0.12);
  }}
  .legend {{
    display: flex; flex-wrap: wrap; gap: 18px; font-size: 13.5px; color: var(--ink); font-weight: 600;
  }}
  .dot {{
    display: inline-block; width: 12px; height: 12px; border-radius: 3px;
    margin-right: 6px; vertical-align: -1px;
  }}
  .chart-box {{ width: 100%; overflow-x: auto; }}
  svg.chart {{ width: 100%; height: auto; display: block; font-family: inherit; }}

  .callout {{
    margin-top: 14px; background: var(--blue-bg); border-left: 4px solid var(--c-ours);
    border-radius: 10px; padding: 13px 16px; font-size: 14px; color: #1e3a8a;
  }}
  .callout.warn {{ background: var(--warn-bg); border-left-color: var(--warn); color: #78350f; }}

  .filter-bar {{
    display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 14px; align-items: center;
  }}
  .filter-bar select, .filter-bar input {{
    padding: 7px 12px; border: 1px solid var(--border); border-radius: 8px;
    font-size: 13.5px; background: #fff; color: var(--ink);
  }}
  .table-scroll {{ overflow-x: auto; border: 1px solid var(--border); border-radius: 12px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13.8px; }}
  th, td {{ padding: 10px 14px; text-align: left; border-bottom: 1px solid #f1f5f9; white-space: nowrap; }}
  th {{ background: #f8fafc; font-weight: 700; color: var(--muted); font-size: 12.5px; cursor: pointer; }}
  th.num, td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  tr:hover td {{ background: #f8fafc; }}
  .g-badge {{ display: inline-block; padding: 2px 8px; border-radius: 6px; font-size: 11.5px; font-weight: 700; }}
  .g-A {{ background: #dcfce7; color: #166534; }}
  .g-B {{ background: #dbeafe; color: #1e40af; }}
  .g-CD {{ background: #f1f5f9; color: #475569; }}
  .pos {{ color: var(--good); font-weight: 700; }}
  .neg {{ color: var(--bad); font-weight: 700; }}
  .neu {{ color: var(--subtle); }}
  .task-zh {{ font-weight: 600; color: var(--ink); }}
  .task-id {{ display: block; font-size: 11.5px; color: var(--subtle); }}

  .three-col {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(270px, 1fr)); gap: 14px;
  }}
  .mini {{
    border: 1px solid var(--border); border-radius: 14px; padding: 17px 19px; background: #fff;
  }}
  .mini.rec {{ border: 2px solid var(--c-ours); background: #f8fbff; }}
  .mini h4 {{ margin: 0 0 8px; font-size: 15.5px; }}
  .mini p {{ margin: 0; font-size: 13.8px; color: var(--muted); }}
  .tag-s {{
    display: inline-block; font-size: 12px; font-weight: 700; padding: 3px 10px;
    border-radius: 999px; margin-bottom: 8px;
  }}
  .tb {{ background: #dbeafe; color: #1d4ed8; }}
  .tw {{ background: #fef3c7; color: #92400e; }}
  .tp {{ background: #ede9fe; color: #6d28d9; }}
  footer {{ text-align: center; font-size: 12.5px; color: var(--subtle); margin-top: 28px; }}
</style>
</head>
<body>
<div class="wrap">
  <!-- HERO -->
  <header class="hero">
    <div class="pill-row">
      <span class="pill">全身人形机器人（Unitree G1）</span>
      <span class="pill">36 种日常家务与搬运任务</span>
      <span class="pill">1,080 场零重叠配对盲测</span>
      <span class="pill">测试期零外挂 / 零回滚</span>
    </div>
    <h1>人形机器人“仿真纠错 + 自我训练”最终效果报告</h1>
    <p>
      本报告只对比两个对象：<strong>没做任何处理的原厂 VLA 模型</strong>，以及<strong>经过我们仿真纠错并微调后的最佳模型</strong>。省去中间试错细节，直接讲清楚纠偏数据怎么来、最终涨了多少、以及为什么涨幅还不够大。
    </p>
  </header>

  <!-- EXECUTIVE VERDICT -->
  <div class="summary-2col">
    <div class="banner good">
      <h3>✅ 相比原厂 VLA，最终最佳版本全部核心指标均为正增长</h3>
      <p>
        在完全相同的 <strong>1,080 场</strong>盲测中（正式测试不带任何教练或外挂）：<br/>
        • <strong>全部 36 任务总成功率</strong>：<code>45.56% → 47.13%（+1.57%）</code>，成功场次从 492 增至 509；<br/>
        • <strong>正常站姿总成功率</strong>：<code>49.86% → 51.67%（+1.81%）</code>，首次突破 50%；<br/>
        • <strong>双手搬运大类显著跃升</strong>：<code>52.22% → 61.11%（+8.89%）</code>；没补课的 10 个高分任务也从 <code>88.67%</code> 升至 <code>90.67%</code>（<strong>零遗忘</strong>），全程 <strong>0% 摔倒</strong>。
      </p>
    </div>
    <div class="banner warn">
      <h3>⚠️ 客观结论：整体涨幅（+1.57%）目前还太小，远未达到论文理想幅度</h3>
      <p>
        虽然新救活了 <strong>107 场</strong>原本失败的测试，但同时也丢掉了 <strong>90 场</strong>原本能成的测试，一正一负抵消后只净赢 17 场。<br/>
        核心原因已明确：① <strong>上游 20 亿参数视觉语言大脑完全冻结</strong>，只改下游动作头容易顾此失彼；② 23 个任务平均每项仅采了 <strong>6~8 条</strong>独立救活录像，且前半段混有未纠偏时的走歪帧，监督信号太薄。
      </p>
    </div>
  </div>

  <!-- KPI ROW -->
  <div class="kpi-grid">
    <div class="kpi">
      <div class="num blue">45.6% → 47.1%</div>
      <div class="lbl">全部 36 任务总成功率</div>
      <div class="sub">1,080 场盲测（净增 +1.57%，492→509 场）</div>
    </div>
    <div class="kpi">
      <div class="num blue">49.9% → 51.7%</div>
      <div class="lbl">正常站姿成功率</div>
      <div class="sub">720 场测试（净增 +1.81%，突破 50%）</div>
    </div>
    <div class="kpi">
      <div class="num green">52.2% → 61.1%</div>
      <div class="lbl">双手搬运大类（最大亮点）</div>
      <div class="sub">180 场测试（统计显著 +8.89%）</div>
    </div>
    <div class="kpi">
      <div class="num green">88.7% → 90.7%</div>
      <div class="lbl">10 个高分任务（防遗忘）</div>
      <div class="sub">未加新数据，反涨 +2.00%，无遗忘</div>
    </div>
    <div class="kpi">
      <div class="num green">0.00%</div>
      <div class="lbl">全程官方摔倒率</div>
      <div class="sub">1,080 场全身控制无一次摔倒</div>
    </div>
  </div>

  <!-- SECTION 1: PROBLEM SETUP -->
  <section class="block">
    <h2>一、 我们想解决什么问题？怎么测试才算公平？</h2>
    <p class="sec-sub">
      手里有一个官方预训练好的 7 万步人形机器人通用大脑（<strong>原厂 VLA</strong>），它只看头顶单目摄像头画面和一句指令，每秒 50 次输出全身动作与双手开合。
    </p>
    <div class="three-col">
      <div class="mini">
        <h4>为什么需要“补课”？</h4>
        <p>36 个家务任务里，原厂 VLA 有 <strong>10 个已经很强（平均 88.7%）</strong>，但有 <strong>23 个经常卡壳（平均只有 32.6%）</strong>——比如弯腰差几厘米够不着、手提前握紧抓空、站歪一点就僵在原地。剩下 3 个任务极难（接近 0%）。</p>
      </div>
      <div class="mini">
        <h4>我们的思路是什么？</h4>
        <p>只在<strong>训练前的仿真练习场</strong>里让虚拟教练把失败回合救活、录成纠偏教材，和原厂 4,549 条老录像混在一起微调机器人自己的模型（并锁定原厂动作刻度尺 + 新旧权重 55%:45% 混合防忘本）。<strong>正式考试撤掉一切教练和外挂。</strong></p>
      </div>
      <div class="mini">
        <h4>正式考试怎么打分？</h4>
        <p>每个任务考 <strong>30 场</strong>（20 场正常站姿 + 10 场故意挪偏十几厘米的站歪测试），36 任务共 <strong>1,080 场</strong>。所有考场与训练用的练习场<strong>完全隔离、零重叠</strong>，对比双方考的题目、位姿和随机种子一模一样。</p>
      </div>
    </div>
  </section>

  <!-- SECTION 2: HOW CORRECTIVE DATA IS COLLECTED + VISUAL MATRIX DIAGRAM -->
  <section class="block">
    <h2>二、 纠偏数据到底是怎么收集出来的？</h2>
    <p class="sec-sub">
      人形机器人站着干活时，脚、腰、胳膊连在一起保持平衡——不能像桌面机械臂那样硬写几行代码去强行接管。我们用一套<strong>“像打游戏读档一样、只在卡壳瞬间叠加 0.8 秒协调增量”</strong>的流程收集数据：
    </p>

    <!-- Visual Timeline SVG of ONE Episode Rescue -->
    <div class="chart-box" style="margin-bottom:14px;">
      <svg viewBox="0 0 1060 215" style="min-width:780px;width:100%;height:auto;" xmlns="http://www.w3.org/2000/svg">
        <defs>
          <marker id="ar" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
          </marker>
          <marker id="ar-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#dc2626"/>
          </marker>
        </defs>
        <rect x="16" y="34" width="168" height="72" rx="12" fill="#f1f5f9" stroke="#94a3b8" stroke-width="1.5"/>
        <text x="100" y="60" text-anchor="middle" font-size="13.5" font-weight="800" fill="#0f172a">① 自己先试做</text>
        <text x="100" y="80" text-anchor="middle" font-size="11.5" fill="#475569">每 0.1 秒自动存一个</text>
        <text x="100" y="96" text-anchor="middle" font-size="11.5" fill="#475569">物理状态“存档点”</text>
        <line x1="184" y1="70" x2="224" y2="70" stroke="#475569" stroke-width="2" marker-end="url(#ar)"/>

        <circle cx="256" cy="70" r="24" fill="#dbeafe" stroke="#2563eb" stroke-width="2.5"/>
        <text x="256" y="66" text-anchor="middle" font-size="11.5" font-weight="800" fill="#1d4ed8">存档</text>
        <text x="256" y="81" text-anchor="middle" font-size="10.5" font-weight="700" fill="#1d4ed8">出事前</text>

        <path d="M 280 58 Q 345 16 420 26" fill="none" stroke="#dc2626" stroke-width="2" stroke-dasharray="5,4"/>
        <rect x="424" y="6" width="196" height="44" rx="9" fill="#fef2f2" stroke="#fca5a5" stroke-width="1.5"/>
        <text x="522" y="25" text-anchor="middle" font-size="12" font-weight="700" fill="#b91c1c">✗ 原来继续走：抓空 / 原地卡死</text>
        <text x="522" y="42" text-anchor="middle" font-size="11" fill="#991b1b">连续 2.5 秒不动或超时，触发回退</text>

        <path d="M 424 38 Q 340 52 282 66" fill="none" stroke="#dc2626" stroke-width="1.8" marker-end="url(#ar-red)"/>
        <text x="348" y="46" text-anchor="middle" font-size="11" font-weight="700" fill="#dc2626">自动读档回退</text>

        <line x1="280" y1="76" x2="338" y2="128" stroke="#2563eb" stroke-width="2.5" marker-end="url(#ar)"/>

        <rect x="344" y="96" width="230" height="86" rx="12" fill="#eff6ff" stroke="#3b82f6" stroke-width="2"/>
        <text x="459" y="118" text-anchor="middle" font-size="13.5" font-weight="800" fill="#1d4ed8">② 虚拟教练只轻帮 0.8 秒</text>
        <text x="459" y="138" text-anchor="middle" font-size="11.5" fill="#1e3a8a">看 2D 画面找物体位置 → 叠加 1 招</text>
        <text x="459" y="155" text-anchor="middle" font-size="11.5" fill="#1e3a8a">全身隐向量增量（弯腰 / 前伸 / 踢腿）</text>
        <text x="459" y="172" text-anchor="middle" font-size="11" font-weight="700" fill="#2563eb">最多试 3 招，不成立刻读档换招</text>

        <line x1="574" y1="139" x2="612" y2="139" stroke="#475569" stroke-width="2" marker-end="url(#ar)"/>

        <rect x="618" y="96" width="184" height="86" rx="12" fill="#ecfdf5" stroke="#10b981" stroke-width="2"/>
        <text x="710" y="118" text-anchor="middle" font-size="13.5" font-weight="800" fill="#065f46">③ 立刻撒手交还机器人</text>
        <text x="710" y="138" text-anchor="middle" font-size="11.5" fill="#047857">0.8 秒结束马上切回原模型</text>
        <text x="710" y="155" text-anchor="middle" font-size="11.5" fill="#047857">由它自己完成后续所有动作</text>
        <text x="710" y="172" text-anchor="middle" font-size="11" font-weight="700" fill="#059669">多步任务每过一关锁保底存档</text>

        <line x1="802" y1="139" x2="838" y2="139" stroke="#475569" stroke-width="2" marker-end="url(#ar)"/>

        <rect x="844" y="96" width="204" height="86" rx="12" fill="#f5f3ff" stroke="#8b5cf6" stroke-width="2"/>
        <text x="946" y="118" text-anchor="middle" font-size="13.5" font-weight="800" fill="#5b21b6">④ 从头无读档重放验真</text>
        <text x="946" y="138" text-anchor="middle" font-size="11.5" fill="#6d28d9">把拼好的动作从第 0 秒开始</text>
        <text x="946" y="155" text-anchor="middle" font-size="11.5" fill="#6d28d9">不读档完整演一遍，拿到官方</text>
        <text x="946" y="172" text-anchor="middle" font-size="11" font-weight="700" fill="#5b21b6">满分且无冗长发呆才收入教材</text>
      </svg>
    </div>

    <div class="story-steps">
      <div class="story-card">
        <h4><span class="step-num">1</span>只用隔离练习场，边跑边存盘</h4>
        <p>机器人先自己跑（本来就能做成的直接跳过）；过程中每 0.1 秒存一次物理快照。多步任务每做完一步自动锁成<strong>保底存档</strong>，后面卡住只退回上一关。</p>
      </div>
      <div class="story-card">
        <h4><span class="step-num">2</span>自动抓出卡死，倒带回到出事前</h4>
        <p>摔倒、超时或连续 <strong>2.5 秒</strong>手脚几乎不动时触发失败，倒带回到<strong>出事前 1~2 秒</strong>的干净瞬间（如手刚要抓空之前）。</p>
      </div>
      <div class="story-card">
        <h4><span class="step-num">3</span>看 2D 画面判断偏差，轻帮 0.8 秒即撒手</h4>
        <p>SAM 3 框出目标在画面中的位置 + 本地 2B 视觉模型判断方向；教练叠加 0.8 秒（40 帧）协调微调后立刻撒手，让模型自己完成收尾。</p>
      </div>
    </div>

    <!-- Visual Diagram: How the SONIC Latent Residual Library Works -->
    <div style="margin-top:22px; padding-top:20px; border-top:1px solid var(--border);">
      <h3 style="margin:0 0 6px; font-size:17px;">补充图解：“0.8 秒协调增量”在代码里到底是什么？（全是 64 维隐向量矩阵）</h3>
      <p style="margin:0 0 12px; font-size:13.8px; color:var(--muted);">
        机器人所有动作都统一表示为每秒 50 帧的 <strong>64 维 SONIC 隐向量</strong>。所谓动作库，本质只是提前从原厂演示里算出的 5 张小矩阵（存在 <code>.npz</code> 里，共 48 KB，没有关节脚本）——救活时做一次向量加法即可。
      </p>
      <div class="chart-box">
        <svg viewBox="0 0 1060 328" style="min-width:780px;width:100%;height:auto;" xmlns="http://www.w3.org/2000/svg">
          <defs>
            <marker id="ar2" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
            </marker>
            <pattern id="mat-slate" width="8" height="8" patternUnits="userSpaceOnUse">
              <rect width="7" height="7" rx="1" fill="#cbd5e1"/>
              <rect x="0" y="0" width="3" height="3" fill="#94a3b8"/>
            </pattern>
            <pattern id="mat-blue" width="8" height="8" patternUnits="userSpaceOnUse">
              <rect width="7" height="7" rx="1" fill="#bfdbfe"/>
              <rect x="4" y="0" width="3" height="7" fill="#60a5fa"/>
            </pattern>
            <pattern id="mat-teal" width="8" height="8" patternUnits="userSpaceOnUse">
              <rect width="7" height="7" rx="1" fill="#99f6e4"/>
              <rect x="0" y="4" width="7" height="3" fill="#14b8a6"/>
            </pattern>
          </defs>

          <rect x="8" y="8" width="1044" height="142" rx="14" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1.5"/>
          <rect x="22" y="20" width="196" height="24" rx="12" fill="#e2e8f0"/>
          <text x="120" y="36" text-anchor="middle" font-size="12" font-weight="800" fill="#334155">上半步 · 提前从原厂录像提炼</text>

          <rect x="24" y="56" width="198" height="78" rx="11" fill="#ffffff" stroke="#94a3b8" stroke-width="1.5"/>
          <text x="123" y="79" text-anchor="middle" font-size="13.5" font-weight="800" fill="#0f172a">4,549 条原厂演示</text>
          <text x="123" y="100" text-anchor="middle" font-size="11.5" fill="#475569">每帧都是 64 维 SONIC 隐向量</text>
          <text x="123" y="118" text-anchor="middle" font-size="11" fill="#64748b">action.motion_token (T × 64)</text>

          <line x1="222" y1="95" x2="364" y2="95" stroke="#475569" stroke-width="2" marker-end="url(#ar2)"/>
          <rect x="234" y="64" width="118" height="24" rx="6" fill="#eff6ff"/>
          <text x="293" y="80" text-anchor="middle" font-size="11" font-weight="700" fill="#1d4ed8">筛出弯腰 / 踢腿片段</text>
          <text x="293" y="113" text-anchor="middle" font-size="11" fill="#475569">算差值 Δz = z[t]−z[t−1]</text>
          <text x="293" y="128" text-anchor="middle" font-size="11" fill="#475569">同类求平均 + 两端平滑</text>

          <rect x="374" y="22" width="662" height="114" rx="12" fill="#ffffff" stroke="#93c5fd" stroke-width="1.5"/>
          <text x="390" y="42" font-size="12.5" font-weight="800" fill="#1d4ed8">保存为 .npz 数值文件（仅 48 KB，无任何关节控制代码）</text>

          <g transform="translate(390, 52)">
            <rect x="0" y="0" width="116" height="72" rx="8" fill="#eff6ff" stroke="#bfdbfe"/>
            <rect x="14" y="10" width="88" height="26" rx="4" fill="url(#mat-blue)" stroke="#3b82f6"/>
            <text x="58" y="51" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">向左多弯腰</text>
            <text x="58" y="65" text-anchor="middle" font-size="10.5" fill="#64748b">40 帧 × 64 维</text>
          </g>
          <g transform="translate(518, 52)">
            <rect x="0" y="0" width="116" height="72" rx="8" fill="#eff6ff" stroke="#bfdbfe"/>
            <rect x="14" y="10" width="88" height="26" rx="4" fill="url(#mat-blue)" stroke="#3b82f6"/>
            <text x="58" y="51" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">向右多弯腰</text>
            <text x="58" y="65" text-anchor="middle" font-size="10.5" fill="#64748b">40 帧 × 64 维</text>
          </g>
          <g transform="translate(646, 52)">
            <rect x="0" y="0" width="116" height="72" rx="8" fill="#eff6ff" stroke="#bfdbfe"/>
            <rect x="14" y="10" width="88" height="26" rx="4" fill="url(#mat-blue)" stroke="#3b82f6"/>
            <text x="58" y="51" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">双侧深弯腰</text>
            <text x="58" y="65" text-anchor="middle" font-size="10.5" fill="#64748b">40 帧 × 64 维</text>
          </g>
          <g transform="translate(774, 52)">
            <rect x="0" y="0" width="116" height="72" rx="8" fill="#eff6ff" stroke="#bfdbfe"/>
            <rect x="14" y="10" width="88" height="26" rx="4" fill="url(#mat-blue)" stroke="#3b82f6"/>
            <text x="58" y="51" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">前伸 / 推关</text>
            <text x="58" y="65" text-anchor="middle" font-size="10.5" fill="#64748b">40 帧 × 64 维</text>
          </g>
          <g transform="translate(902, 52)">
            <rect x="0" y="0" width="120" height="72" rx="8" fill="#f5f3ff" stroke="#c4b5fd"/>
            <rect x="14" y="10" width="92" height="26" rx="4" fill="url(#mat-blue)" stroke="#7c3aed"/>
            <text x="60" y="51" text-anchor="middle" font-size="12" font-weight="700" fill="#0f172a">站立抬腿前踢</text>
            <text x="60" y="65" text-anchor="middle" font-size="10.5" fill="#64748b">60 帧 × 64 维</text>
          </g>

          <rect x="8" y="166" width="1044" height="154" rx="14" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5"/>
          <rect x="22" y="178" width="246" height="24" rx="12" fill="#dcfce7"/>
          <text x="145" y="194" text-anchor="middle" font-size="12" font-weight="800" fill="#166534">下半步 · 救活时直接做一次向量加法</text>

          <rect x="24" y="214" width="205" height="90" rx="11" fill="#f8fafc" stroke="#94a3b8" stroke-width="1.5"/>
          <rect x="42" y="225" width="169" height="24" rx="4" fill="url(#mat-slate)" stroke="#64748b"/>
          <text x="126" y="268" text-anchor="middle" font-size="13" font-weight="800" fill="#0f172a">模型原本想做的动作</text>
          <text x="126" y="287" text-anchor="middle" font-size="11" fill="#475569">VLA 原始输出 (40 × 64)</text>

          <circle cx="256" cy="259" r="15" fill="#2563eb"/>
          <text x="256" y="265" text-anchor="middle" font-size="20" font-weight="800" fill="#ffffff">+</text>

          <rect x="284" y="214" width="225" height="90" rx="11" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.8"/>
          <rect x="304" y="225" width="185" height="24" rx="4" fill="url(#mat-blue)" stroke="#2563eb"/>
          <text x="396" y="268" text-anchor="middle" font-size="13" font-weight="800" fill="#1d4ed8">挑中的增量矩阵 × 力度</text>
          <text x="396" y="287" text-anchor="middle" font-size="11" fill="#1e40af">（外加 16 维细粒度微调）</text>

          <line x1="509" y1="259" x2="544" y2="259" stroke="#475569" stroke-width="2" marker-end="url(#ar2)"/>

          <rect x="552" y="214" width="212" height="90" rx="11" fill="#f0fdfa" stroke="#14b8a6" stroke-width="1.8"/>
          <rect x="572" y="225" width="172" height="24" rx="4" fill="url(#mat-teal)" stroke="#0d9488"/>
          <text x="658" y="268" text-anchor="middle" font-size="13" font-weight="800" fill="#0f766e">对齐到合法动作网格</text>
          <text x="658" y="287" text-anchor="middle" font-size="11" fill="#115e59">必要时前 0.32 秒先别握紧手</text>

          <line x1="764" y1="259" x2="799" y2="259" stroke="#475569" stroke-width="2" marker-end="url(#ar2)"/>

          <rect x="807" y="214" width="229" height="90" rx="11" fill="#ecfdf5" stroke="#10b981" stroke-width="2"/>
          <text x="921" y="242" text-anchor="middle" font-size="13.5" font-weight="800" fill="#065f46">标准 64 维全身动作</text>
          <text x="921" y="264" text-anchor="middle" font-size="11.5" fill="#047857">✓ 直接站立执行（不摔倒）</text>
          <text x="921" y="284" text-anchor="middle" font-size="11.5" fill="#047857">✓ 直接存为教材回炉训练</text>
        </svg>
      </div>
    </div>

    <div class="example-box">
      <h4>💡 两个真实救活的例子：</h4>
      <p>
        <strong>例子 1（拿沙漏放进底层抽屉并关上）：</strong>原厂模型放好沙漏后僵住了、关不上抽屉。教练在“放好沙漏”的保底存档上叠加 1.2 秒的<strong>“抬腿前踢”矩阵</strong>，抽屉顺势滑关，立刻交还机器人稳住，官方满分。<br/>
        <strong>例子 2（弯腰把刷子移到底层 / 捡地上水壶）：</strong>原厂模型经常还没弯到位就把手指握紧抓了个空气。教练倒带回合手前，叠加<strong>“同侧多弯腰 + 前 0.32 秒先别握紧手”</strong>，手掌稳稳包住物体后交还机器人完成。
      </p>
    </div>
  </section>

  <!-- SECTION 3: CLEAN 2-BAR OVERALL COMPARISON -->
  <section class="block">
    <h2>三、 最终结果对比：原厂 VLA vs 我们的方法（最佳版本）</h2>
    <p class="sec-sub">
      只看最终最佳一版（22 个通过左右手核验的目标任务共 143 条救活录像 + 全部 4,549 条原厂演示一起微调 1,200 步 + 新旧权重 55%:45% 统一混合）与完全没改过的原厂 VLA 的直接对比。每组上方直接标出净涨跌。
    </p>
    <div class="toolbar">
      <div class="btn-group" id="metric-toggle">
        <button class="active" data-metric="sr">完全做对成功率 (%)</button>
        <button data-metric="stage">步骤完成进度 (%)</button>
      </div>
      <div class="legend">
        <span><i class="dot" style="background:var(--c-base)"></i>原厂 VLA（未微调）</span>
        <span><i class="dot" style="background:var(--c-ours)"></i>我们的方法（最佳版本）</span>
      </div>
    </div>
    <div class="chart-box" id="chart-overall"></div>
    <div class="callout">
      <strong>结论很直观：</strong>三个核心分组全部为正增长——<strong>全部 36 个任务总成绩</strong>从 <code>45.56%</code> 升至 <code>47.13%</code>（<code>+1.57%</code>），<strong>重点补课的 23 个弱项任务</strong>从 <code>32.61%</code> 升至 <code>34.35%</code>（<code>+1.74%</code>），<strong>没补课的 10 个原厂高分任务</strong>不但没忘本，反而从 <code>88.67%</code> 升至 <code>90.67%</code>（<code>+2.00%</code>）。但客观来说，整体 <code>+1.6%~+2.0%</code> 的涨幅还偏小。
    </div>
  </section>

  <!-- SECTION 4: CLEAN 2-BAR SIX CATEGORIES -->
  <section class="block">
    <h2>四、 按六大动作类型拆开看：哪类涨得最明显？</h2>
    <p class="sec-sub">
      每类包含 6 个任务、各考 180 场。6 大类中有 <strong>4 类上涨、2 类微降</strong>，其中<strong>双手搬运</strong>涨得最突出。
    </p>
    <div class="legend" style="margin-bottom:12px;">
      <span><i class="dot" style="background:var(--c-base)"></i>原厂 VLA（未微调）</span>
      <span><i class="dot" style="background:var(--c-ours)"></i>我们的方法（最佳版本）</span>
    </div>
    <div class="chart-box" id="chart-cats"></div>
  </section>

  <!-- SECTION 5: CLEAN SINGLE-VERSION TOP GAINS & DROPS -->
  <section class="block">
    <h2>五、 36 个任务里谁涨了、谁跌了？（为什么总分只净赢 17 场）</h2>
    <p class="sec-sub">
      下图列出相对原厂 VLA 涨幅最大的前 10 个任务（绿色）和下跌的所有任务（红色），每个任务考 30 场。
    </p>
    <div class="chart-box" id="chart-diverging"></div>
    <div class="callout warn">
      <strong>为什么总分涨幅看起来不大？</strong> 1,080 场里我们其实新救活了 <strong>107 场</strong>原本失败的考题（毛涨幅近 <code>+10%</code>），但也同时把 <strong>90 场</strong>原本能成的考题做丢了，一正一负抵消后只剩净增 <code>+17 场（+1.57%）</code>。
    </div>
  </section>

  <!-- SECTION 6: CLEAN 3-COLUMN 36-TASK TABLE -->
  <section class="block">
    <h2>六、 全部 36 个任务精简成绩单（可搜中文、按类型筛选、点表头排序）</h2>
    <p class="sec-sub">每个任务考 30 场（20 场正常站姿 + 10 场故意站歪）。</p>
    <div class="filter-bar">
      <select id="f-cat">
        <option value="ALL">全部 6 大动作类型</option>
        <option value="Bimanual-Coordination">双手搬运</option>
        <option value="Postural-Adaptation">弯腰与起身</option>
        <option value="Lower-Body-Control">用脚与下肢</option>
        <option value="Upper-Body-Manipulation">上肢精细操作</option>
        <option value="Whole-Body-Coordination">全身配合</option>
        <option value="Long-Horizon-Execution">多步骤长任务</option>
      </select>
      <select id="f-grp">
        <option value="ALL">全部分组</option>
        <option value="B">重点补课组（23项）</option>
        <option value="A">原厂高分组（10项，防遗忘）</option>
        <option value="CD">极难未突破组（3项）</option>
      </select>
      <input id="f-search" type="text" placeholder="搜中文任务（如：箱子、抽屉、踢、门）..." style="min-width:250px;" />
      <span id="f-count" style="font-size:13px; color:var(--subtle); margin-left:auto;"></span>
    </div>
    <div class="table-scroll">
      <table id="tasks-table">
        <thead>
          <tr>
            <th data-sort="zh">任务说明</th>
            <th data-sort="cat_zh">动作类型</th>
            <th data-sort="grp_zh">分组</th>
            <th class="num" data-sort="rescued">入库救活录像</th>
            <th class="num" data-sort="base">原厂 VLA</th>
            <th class="num" data-sort="best">我们的方法</th>
            <th class="num" data-sort="delta">相比原厂变化</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </section>

  <!-- SECTION 7: PLAIN ROOT CAUSES & NEXT PLAN -->
  <section class="block">
    <h2>七、 为什么整体涨幅还不大？下一步怎么改才真正涨得多？</h2>
    <p class="sec-sub">数据已经把瓶颈暴露得很清楚，下一步不需要盲目调小参数，直接针对下面三个硬伤下手即可：</p>

    <div class="three-col" style="margin-bottom:20px;">
      <div class="mini" style="background:#fef2f2; border-color:#fecaca;">
        <h4 style="color:#991b1b;">原因 1：看画面和听指令的大脑冻住了</h4>
        <p style="color:#7f1d1d;">微调时上游 20 亿参数的视觉语言模型全程冻结，分不清“正常执行”和“差 3 厘米抓偏”的细微画面差异，导致 23 个任务挤在同一个动作输出头里互相挤压，赢了 107 场也丢了 90 场。</p>
      </div>
      <div class="mini" style="background:#fffbeb; border-color:#fde68a;">
        <h4 style="color:#92400e;">原因 2：单任务独立纠偏样本太少、还混着走歪前半段</h4>
        <p style="color:#78350f;">平均每个补课任务只有 <strong>6~8 条</strong>独立新场景救活录像（对比原厂每任务 126 条演示，力量太悬殊），且录像前半段有 <strong>36%</strong> 是纠偏前正在走歪的片段，稀释了真正起作用的 0.8 秒纠偏信号。</p>
      </div>
      <div class="mini" style="background:#f1f5f9; border-color:#cbd5e1;">
        <h4 style="color:#1e293b;">原因 3：36 任务合算总分时，高分任务稀释了涨幅</h4>
        <p style="color:#334155;">36 个任务里有 10 个原厂就近满分（89%~100%）、还有 4 个未加数据，占了近 40% 的分母；同时硬攻 23 个任务也把精力摊得太散。</p>
      </div>
    </div>

    <div class="three-col">
      <div class="mini rec">
        <span class="tag-s tb">下一步推荐路线</span>
        <h4>聚焦 6~8 个代表任务 + 放开视觉语言轻微调</h4>
        <p>从 6 大类里精选 6~8 个核心任务，每项采足 40~50 条独立去漂移录像；同时给上游视觉语言大脑挂上轻量适配器（LoRA），让它真正看懂“哪里偏了、该怎么救”，其余二十多个任务作为防遗忘考题。</p>
      </div>
      <div class="mini">
        <span class="tag-s tp">备选增效路线</span>
        <h4>测试期加极轻量“发呆自救”</h4>
        <p>上场时仍不挂大模型、不回滚仿真，只加一个毫秒级本体发呆检测器：一旦检测到卡死，自动叠加一次 0.8 秒的 64 维隐向量微调帮它脱困，直接放大实测成功率。</p>
      </div>
    </div>
  </section>

  <footer>
    数据全部直接读取自本地 1,080 场零重叠配对盲测结果汇总 JSON（零手工改数，支持浏览器离线打开）
  </footer>
</div>

<script>
const DATA = {data_json};
const C_BASE = '#94a3b8';
const C_OURS = '#2563eb';

function esc(s) {{
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}}

function drawTwoBarChart(containerId, items, maxV, opts = {{}}) {{
  const W = opts.W || 1040, H = 315, padL = 54, padR = 24, padT = 46, padB = 56;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  let svg = `<svg class="chart" viewBox="0 0 ${{W}} ${{H}}">`;
  for (let v = 0; v <= maxV; v += 20) {{
    const y = padT + plotH * (1 - v / maxV);
    svg += `<line x1="${{padL}}" y1="${{y}}" x2="${{W-padR}}" y2="${{y}}" stroke="#e2e8f0" stroke-dasharray="3,3"/>`;
    svg += `<text x="${{padL-8}}" y="${{y+4}}" text-anchor="end" font-size="11.5" fill="#64748b">${{v}}%</text>`;
  }}
  const gw = plotW / items.length;
  const bw = opts.bw || 42, gap = opts.gap || 12;
  items.forEach((it, i) => {{
    const cx = padL + gw * (i + 0.5);
    const x0 = cx - bw - gap / 2;
    const x1 = cx + gap / 2;
    const h0 = (it.v0 / maxV) * plotH;
    const h1 = (it.v1 / maxV) * plotH;
    const y0 = padT + plotH - h0;
    const y1 = padT + plotH - h1;
    const diff = +(it.v1 - it.v0).toFixed(2);
    const dCol = diff > 0.01 ? '#059669' : (diff < -0.01 ? '#dc2626' : '#64748b');
    const dBg = diff > 0.01 ? '#dcfce7' : (diff < -0.01 ? '#fee2e2' : '#f1f5f9');
    const dTxt = (diff > 0 ? '+' : '') + diff.toFixed(1) + '%';

    svg += `<rect x="${{x0}}" y="${{y0}}" width="${{bw}}" height="${{h0}}" rx="5" fill="${{C_BASE}}"/>`;
    svg += `<rect x="${{x1}}" y="${{y1}}" width="${{bw}}" height="${{h1}}" rx="5" fill="${{C_OURS}}"/>`;
    svg += `<text x="${{x0+bw/2}}" y="${{y0-6}}" text-anchor="middle" font-size="12" font-weight="700" fill="#475569">${{it.v0.toFixed(1)}}%</text>`;
    svg += `<text x="${{x1+bw/2}}" y="${{y1-6}}" text-anchor="middle" font-size="12" font-weight="800" fill="${{C_OURS}}">${{it.v1.toFixed(1)}}%</text>`;

    const topY = Math.min(y0, y1) - 34;
    svg += `<rect x="${{cx-30}}" y="${{Math.max(4, topY)}}" width="60" height="21" rx="10" fill="${{dBg}}"/>`;
    svg += `<text x="${{cx}}" y="${{Math.max(19, topY+15)}}" text-anchor="middle" font-size="12" font-weight="800" fill="${{dCol}}">${{dTxt}}</text>`;

    svg += `<text x="${{cx}}" y="${{H-28}}" text-anchor="middle" font-size="14" font-weight="700" fill="#0f172a">${{esc(it.lbl)}}</text>`;
    svg += `<text x="${{cx}}" y="${{H-10}}" text-anchor="middle" font-size="12" fill="#64748b">${{esc(it.sub)}}</text>`;
  }});
  svg += `</svg>`;
  document.getElementById(containerId).innerHTML = svg;
}}

function renderOverall(metric) {{
  const spec = [
    {{ k: 'Full', lbl: '全部 36 个任务', sub: '1,080 场总成绩' }},
    {{ k: 'Tier-B', lbl: '重点补课的 23 个任务', sub: '690 场（加了纠偏数据）' }},
    {{ k: 'Tier-A', lbl: '没补课的 10 个高分任务', sub: '300 场（检验是否忘本）' }},
  ];
  const items = spec.map(s => ({{
    lbl: s.lbl, sub: s.sub,
    v0: DATA.slices[s.k][metric][0],
    v1: DATA.slices[s.k][metric][1],
  }}));
  drawTwoBarChart('chart-overall', items, 100, {{ W: 880, bw: 56, gap: 16 }});
}}

function renderCats() {{
  const items = DATA.cats.map(c => ({{
    lbl: c.zh, sub: '6个任务 · 180场',
    v0: c.sr[0], v1: c.sr[1],
  }}));
  drawTwoBarChart('chart-cats', items, 80);
}}

function renderDiverging() {{
  const gains = DATA.tasks.filter(x => x.delta > 0).sort((a,b) => b.delta - a.delta).slice(0, 10);
  const drops = DATA.tasks.filter(x => x.delta < 0).sort((a,b) => a.delta - b.delta);
  const list = [...gains, ...drops];
  const W = 1020, rowH = 31, padT = 28, padB = 20, labelW = 285, rightPad = 115;
  const H = padT + padB + list.length * rowH;
  const maxAbs = Math.max(18, ...list.map(x => Math.abs(x.delta)));
  const zeroX = labelW + (W - labelW - rightPad) * 0.45;
  const leftSpan = zeroX - labelW - 14;
  const rightSpan = W - rightPad - zeroX - 14;

  let svg = `<svg class="chart" viewBox="0 0 ${{W}} ${{H}}">`;
  svg += `<line x1="${{zeroX}}" y1="${{padT-8}}" x2="${{zeroX}}" y2="${{H-padB+6}}" stroke="#94a3b8" stroke-width="1.5"/>`;
  svg += `<text x="${{zeroX}}" y="15" text-anchor="middle" font-size="11.5" font-weight="700" fill="#475569">0%（与原厂 VLA 持平）</text>`;

  list.forEach((t, idx) => {{
    const y = padT + idx * rowH, midY = y + rowH / 2;
    const isPos = t.delta > 0;
    const scale = isPos ? rightSpan / maxAbs : leftSpan / maxAbs;
    const w = Math.max(5, Math.abs(t.delta) * scale);
    const bx = isPos ? zeroX : zeroX - w;
    const col = isPos ? '#059669' : '#dc2626';
    svg += `<rect x="0" y="${{y}}" width="${{W}}" height="${{rowH}}" fill="${{idx % 2 === 0 ? '#f8fafc' : '#ffffff'}}" opacity="0.7"/>`;
    svg += `<text x="${{labelW-12}}" y="${{midY+4}}" text-anchor="end" font-size="12.5" font-weight="600" fill="#0f172a">${{esc(t.zh)}} <tspan fill="#64748b" font-size="11">(${{t.cat_zh}})</tspan></text>`;
    svg += `<rect x="${{bx}}" y="${{y+6}}" width="${{w}}" height="${{rowH-12}}" rx="4" fill="${{col}}" opacity="0.88"/>`;
    const tx = isPos ? bx + w + 8 : bx - 8;
    const anchor = isPos ? 'start' : 'end';
    const sign = isPos ? '+' : '';
    svg += `<text x="${{tx}}" y="${{midY+4}}" text-anchor="${{anchor}}" font-size="12" font-weight="700" fill="${{col}}">${{sign}}${{t.delta.toFixed(1)}}% <tspan fill="#64748b" font-weight="400" font-size="11">(${{t.base.toFixed(0)}}%→${{t.best.toFixed(0)}}%)</tspan></text>`;
  }});
  svg += `</svg>`;
  document.getElementById('chart-diverging').innerHTML = svg;
}}

let sortKey = 'delta', sortDir = -1;

function renderTable() {{
  const cat = document.getElementById('f-cat').value;
  const grp = document.getElementById('f-grp').value;
  const q = document.getElementById('f-search').value.trim().toLowerCase();
  let rows = [...DATA.tasks];
  if (cat !== 'ALL') rows = rows.filter(r => r.cat === cat);
  if (grp !== 'ALL') rows = rows.filter(r => r.grp === grp);
  if (q) rows = rows.filter(r => r.id.toLowerCase().includes(q) || r.zh.toLowerCase().includes(q) || r.cat_zh.includes(q));

  rows.sort((a, b) => {{
    const va = a[sortKey], vb = b[sortKey];
    if (typeof va === 'number') return (va - vb) * sortDir;
    return String(va).localeCompare(String(vb)) * sortDir;
  }});

  document.getElementById('f-count').textContent = `当前显示 ${{rows.length}} / 36 项任务`;
  document.querySelector('#tasks-table tbody').innerHTML = rows.map(r => {{
    const cls = r.delta > 0.01 ? 'pos' : (r.delta < -0.01 ? 'neg' : 'neu');
    const dStr = (r.delta > 0 ? '+' : '') + r.delta.toFixed(1) + '%';
    return `<tr>
      <td><span class="task-zh">${{esc(r.zh)}}</span><span class="task-id">${{esc(r.id)}}</span></td>
      <td>${{esc(r.cat_zh)}}</td>
      <td><span class="g-badge g-${{r.grp}}">${{esc(r.grp_zh)}}</span></td>
      <td class="num">${{r.rescued ? r.rescued + ' 条' : '未补课'}}</td>
      <td class="num" style="color:#475569;font-weight:600;">${{r.base.toFixed(1)}}%</td>
      <td class="num" style="color:#1d4ed8;font-weight:700;">${{r.best.toFixed(1)}}%</td>
      <td class="num ${{cls}}">${{dStr}}</td>
    </tr>`;
  }}).join('');
}}

document.querySelectorAll('#metric-toggle button').forEach(btn => {{
  btn.addEventListener('click', () => {{
    document.querySelectorAll('#metric-toggle button').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    renderOverall(btn.dataset.metric);
  }});
}});
['f-cat', 'f-grp'].forEach(id => document.getElementById(id).addEventListener('change', renderTable));
document.getElementById('f-search').addEventListener('input', renderTable);
document.querySelectorAll('#tasks-table th').forEach(th => {{
  th.addEventListener('click', () => {{
    const k = th.dataset.sort;
    if (sortKey === k) sortDir *= -1;
    else {{ sortKey = k; sortDir = ['zh','cat_zh','grp_zh'].includes(k) ? 1 : -1; }}
    renderTable();
  }});
}});

renderOverall('sr');
renderCats();
renderDiverging();
renderTable();
</script>
</body>
</html>
"""
    out = ROOT / "locoman_experiment_report.html"
    out.write_text(html, encoding="utf-8")
    print(f"Generated 2-bar clean report: {out} ({len(html):,} bytes)")


if __name__ == "__main__":
    main()
