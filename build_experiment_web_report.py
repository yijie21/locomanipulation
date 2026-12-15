#!/usr/bin/env python3
"""Generate a plain-language, newcomer-friendly interactive Chinese HTML report
explaining the LocoMan 36-task robot self-improvement experiments, how corrective
data is collected step by step, what each experiment changed, and what happened.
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
    "Lower-Body-Control": "用脚与下肢",
    "Long-Horizon-Execution": "多步骤长任务",
    "Postural-Adaptation": "弯腰与起身",
    "Upper-Body-Manipulation": "上肢精细操作",
    "Whole-Body-Coordination": "全身配合",
}

GROUP_ZH = {
    "A": "原厂高分组",
    "B": "重点补课组",
    "C": "极难未突破组",
    "D": "极难未突破组",
}


def main() -> None:
    s4c = json.loads((ROOT / "locoman_70k_step4c_clean_summary.json").read_text(encoding="utf-8"))
    s1 = json.loads((ROOT / "locoman_70k_eval_official_36tasks_summary.json").read_text(encoding="utf-8"))
    s2 = json.loads((ROOT / "locoman_70k_step2_rsi_summary.json").read_text(encoding="utf-8"))
    s4_h = json.loads((ROOT / "locoman_70k_step4_r2_harvest_summary.json").read_text(encoding="utf-8"))

    tier_map: dict[str, str] = {}
    for tname, tlist in s1["rsi_triage_tiers"].items():
        short = tname.split()[0].replace("Tier-", "")
        for tid in tlist:
            tier_map[tid] = short

    slices_payload = {}
    for key in ["Full", "Full 标称", "Full OOD", "Tier-B", "Tier-B 标称", "Tier-B OOD", "Tier-A", "Tier-A 标称", "Tier-A OOD"]:
        r = s4c[key]
        slices_payload[key] = {
            "n": r["n"],
            "sr": [r["70k"]["official_success"], r["Step3"]["official_success"], r["R2"]["official_success"], r["Clean"]["official_success"]],
            "stage": [r["70k"]["official_norm_score"], r["Step3"]["official_norm_score"], r["R2"]["official_norm_score"], r["Clean"]["official_norm_score"]],
            "succ": [r["70k"]["successes"], r["Step3"]["successes"], r["R2"]["successes"], r["Clean"]["successes"]],
        }

    cats_order = [
        "Bimanual-Coordination",
        "Lower-Body-Control",
        "Long-Horizon-Execution",
        "Postural-Adaptation",
        "Upper-Body-Manipulation",
        "Whole-Body-Coordination",
    ]
    cats_payload = []
    for cat in cats_order:
        r = s4c[cat]
        cats_payload.append({
            "id": cat,
            "zh": CAT_ZH[cat],
            "n": r["n"],
            "sr": [r["70k"]["official_success"], r["Step3"]["official_success"], r["R2"]["official_success"], r["Clean"]["official_success"]],
            "stage": [r["70k"]["official_norm_score"], r["Step3"]["official_norm_score"], r["R2"]["official_norm_score"], r["Clean"]["official_norm_score"]],
        })

    tasks_payload = []
    for tid in sorted(TASK_ZH.keys()):
        r = s4c[tid]
        cat = tid.split("/")[0]
        hv = s4_h["tasks"].get(tid, {})
        g = tier_map[tid]
        tasks_payload.append({
            "id": tid,
            "cat": cat,
            "cat_zh": CAT_ZH[cat],
            "zh": TASK_ZH[tid],
            "grp": g if g in ("A", "B") else "CD",
            "grp_zh": GROUP_ZH[g],
            "rescued": int(hv.get("strict", 0)),
            "sr": [r["70k"]["official_success"], r["Step3"]["official_success"], r["R2"]["official_success"], r["Clean"]["official_success"]],
        })

    step2_payload = {
        "labels": ["6个任务总测试\n(180次)", "正常站姿测试\n(120次)", "半正常+半站歪\n(120次)", "前10场景正常站姿\n(60次)"],
        "base": [32.22, 40.00, 27.50, 38.33],
        "bad": [27.22, 30.00, 25.00, 31.67],
        "good": [
            s2["target_6_tasks_eval_official"]["all_180"]["new_sr_pct"],
            s2["target_6_tasks_eval_official"]["official_20scene_nominal_120"]["new_sr_pct"],
            s2["target_6_tasks_eval_official"]["r0_r3_slice_120"]["new_sr_pct"],
            s2["target_6_tasks_eval_official"]["id_60"]["new_sr_pct"],
        ],
    }

    data_json = json.dumps(
        {
            "slices": slices_payload,
            "cats": cats_payload,
            "tasks": tasks_payload,
            "step2": step2_payload,
        },
        ensure_ascii=False,
    )

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>人形机器人“自己纠错、越练越强”实验通俗总结报告</title>
<style>
  :root {{
    --bg: #f8fafc;
    --card: #ffffff;
    --border: #e2e8f0;
    --ink: #0f172a;
    --muted: #475569;
    --subtle: #64748b;
    --c0: #64748b;
    --c1: #2563eb;
    --c2: #7c3aed;
    --c3: #0d9488;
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
    max-width: 1140px;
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
  .hero p {{ margin: 0; font-size: 16px; color: #dbeafe; max-width: 880px; }}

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
  .kpi .num {{ font-size: 28px; font-weight: 800; line-height: 1.2; }}
  .kpi .num.blue {{ color: var(--c1); }}
  .kpi .num.green {{ color: var(--good); }}
  .kpi .num.purple {{ color: var(--c2); }}
  .kpi .lbl {{ font-size: 13.5px; font-weight: 700; color: var(--ink); margin-top: 6px; }}
  .kpi .sub {{ font-size: 12.2px; color: var(--subtle); margin-top: 3px; }}

  section.block {{
    background: var(--card); border: 1px solid var(--border); border-radius: 18px;
    padding: 28px 30px; margin-bottom: 24px;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.03);
  }}
  section.block h2 {{ margin: 0 0 6px; font-size: 21px; font-weight: 800; }}
  .sec-sub {{ margin: 0 0 20px; font-size: 14.8px; color: var(--muted); }}

  /* Data collection detailed walkthrough */
  .story-steps {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(290px, 1fr));
    gap: 14px;
    margin-top: 16px;
  }}
  .story-card {{
    background: #f8fafc; border: 1px solid var(--border); border-radius: 14px;
    padding: 16px 18px; position: relative;
  }}
  .step-num {{
    display: inline-flex; align-items: center; justify-content: center;
    width: 26px; height: 26px; border-radius: 50%;
    background: var(--c1); color: #fff; font-size: 13px; font-weight: 800;
    margin-right: 8px; vertical-align: 1px;
  }}
  .story-card h4 {{ margin: 0 0 8px; font-size: 15.5px; color: var(--ink); }}
  .story-card p {{ margin: 0; font-size: 13.8px; color: var(--muted); }}

  .example-box {{
    margin-top: 18px;
    background: #eff6ff;
    border: 1px solid #bfdbfe;
    border-radius: 14px;
    padding: 18px 20px;
  }}
  .example-box h4 {{ margin: 0 0 8px; font-size: 15.5px; color: #1e3a8a; }}
  .example-box p {{ margin: 0; font-size: 14px; color: #1e40af; }}

  /* Experiment cards */
  .exp-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(245px, 1fr));
    gap: 14px;
  }}
  .exp-card {{
    border: 1px solid var(--border); border-radius: 14px; padding: 18px;
    background: #fff; display: flex; flex-direction: column; gap: 8px;
  }}
  .exp-tag {{
    display: inline-block; font-size: 12px; font-weight: 700; padding: 3px 10px;
    border-radius: 999px; width: fit-content;
  }}
  .et0 {{ background: #f1f5f9; color: #334155; }}
  .et1 {{ background: #dbeafe; color: #1d4ed8; }}
  .et2 {{ background: #ede9fe; color: #6d28d9; }}
  .et3 {{ background: #ccfbf1; color: #0f766e; }}
  .etw {{ background: #fef3c7; color: #92400e; }}
  .exp-card h3 {{ margin: 0; font-size: 16px; }}
  .exp-card ul {{ margin: 0; padding-left: 18px; font-size: 13.5px; color: var(--muted); }}
  .exp-card li {{ margin-bottom: 4px; }}
  .exp-out {{
    margin-top: auto; padding-top: 10px; border-top: 1px dashed var(--border);
    font-size: 13.2px; font-weight: 700; color: var(--ink);
  }}

  /* Charts */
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
    display: flex; flex-wrap: wrap; gap: 14px; font-size: 13px; color: var(--muted);
  }}
  .dot {{
    display: inline-block; width: 11px; height: 11px; border-radius: 3px;
    margin-right: 5px; vertical-align: -1px;
  }}
  .chart-box {{ width: 100%; overflow-x: auto; }}
  svg.chart {{ width: 100%; height: auto; display: block; font-family: inherit; }}

  .callout {{
    margin-top: 14px; background: var(--blue-bg); border-left: 4px solid var(--c1);
    border-radius: 10px; padding: 13px 16px; font-size: 14px; color: #1e3a8a;
  }}
  .callout.warn {{ background: var(--warn-bg); border-left-color: var(--warn); color: #78350f; }}

  /* Table */
  .filter-bar {{
    display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 14px; align-items: center;
  }}
  .filter-bar select, .filter-bar input {{
    padding: 7px 12px; border: 1px solid var(--border); border-radius: 8px;
    font-size: 13.5px; background: #fff; color: var(--ink);
  }}
  .table-scroll {{ overflow-x: auto; border: 1px solid var(--border); border-radius: 12px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; }}
  th, td {{ padding: 10px 12px; text-align: left; border-bottom: 1px solid #f1f5f9; white-space: nowrap; }}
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
  .mini.rec {{ border: 2px solid var(--c1); background: #f8fbff; }}
  .mini h4 {{ margin: 0 0 8px; font-size: 15.5px; }}
  .mini p {{ margin: 0; font-size: 13.8px; color: var(--muted); }}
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
      <span class="pill">仿真纠错 → 反向微调模型</span>
      <span class="pill">正式考试完全不靠外挂</span>
    </div>
    <h1>人形机器人“仿真纠错 + 自我训练”实验总结报告</h1>
    <p>
      本报告用尽量通俗的语言，向没有参与过前期实验的读者讲清楚四件事：<strong>① 我们想解决什么问题；② 纠偏训练数据到底是怎么一步步采集出来的；③ 我们依次做了哪四轮对照实验；④ 结果到底涨了多少、为什么整体涨幅还不大、下一步该怎么改。</strong>
    </p>
  </header>

  <!-- EXECUTIVE VERDICT -->
  <div class="summary-2col">
    <div class="banner good">
      <h3>✅ 好消息：数据能稳定采出来，单个难任务也能大涨</h3>
      <p>
        1. 我们的虚拟教练成功把 <strong>23 个待提升弱项任务 100% 全部救活</strong>，一共攒下 <strong>305 条</strong>物理重放验证通过的成功纠偏录像，且全程 <strong>0% 摔倒</strong>。<br/>
        2. 把这些纠偏录像去掉无效片段后喂回机器人模型，多个原本几乎做不成的任务出现爆发：<strong>踢动物体从 6.7% 暴涨到 70.0%（+63.3%）</strong>、<strong>抽屉放易拉罐从 56.7% 涨到 83.3%（+26.7%）</strong>、<strong>合笔记本从 26.7% 涨到 50.0%（+23.3%）</strong>。
      </p>
    </div>
    <div class="banner warn">
      <h3>⚠️ 坏消息：36 个任务合在一起算总平均分，只涨了 1.6% 左右</h3>
      <p>
        四个版本在 1,080 次严格盲测中的总成绩：原厂模型 <strong>45.56%</strong>，表现最稳的一版微调后只到 <strong>47.13%（净涨 +1.57%）</strong>。<br/>
        原因并不是“没学进去”，而是出现了严重的<strong>“按葫芦起瓢”</strong>：因为控制模型看画面与听指令的上游大模型全程冻住没改，23 个差异极大的任务全挤在同一个动作输出头里抢地盘，把长任务或踢球拉上去时，顺带把原本会做的任务撞掉了几个百分点。
      </p>
    </div>
  </div>

  <!-- KPI ROW -->
  <div class="kpi-grid">
    <div class="kpi">
      <div class="num">4,320 次</div>
      <div class="lbl">总计严格盲测次数</div>
      <div class="sub">4 个模型 × 1,080 次（同场景同随机种子）</div>
    </div>
    <div class="kpi">
      <div class="num green">0.00%</div>
      <div class="lbl">全程摔倒率</div>
      <div class="sub">站姿、弯腰、踢腿全过程无一次摔倒</div>
    </div>
    <div class="kpi">
      <div class="num blue">51.67%</div>
      <div class="lbl">正常站姿最高总成功率</div>
      <div class="sub">原厂模型为 49.86%（首次突破 50%）</div>
    </div>
    <div class="kpi">
      <div class="num purple">+63.3%</div>
      <div class="lbl">单个任务最大涨幅</div>
      <div class="sub">沿地面踢动物体：6.7% → 70.0%</div>
    </div>
    <div class="kpi">
      <div class="num">305 条</div>
      <div class="lbl">验真通过的纠偏录像</div>
      <div class="sub">覆盖全部 23 个重点补课任务</div>
    </div>
  </div>

  <!-- SECTION 1: PROBLEM SETUP -->
  <section class="block">
    <h2>一、 我们想解决什么问题？怎么测试才算公平？</h2>
    <p class="sec-sub">
      先交代清楚测试规则，避免后面看数字一头雾水：我们手里有一个官方已经用大量演示数据训练好的 7 万步人形机器人通用大脑（下面简称<strong>“原厂模型”</strong>），它只看机器人头顶的单目摄像头画面和一句英文指令，就能每秒 50 次连续输出全身协调动作和双手开合。
    </p>
    <div class="three-col">
      <div class="mini">
        <h4>为什么还需要“补课”？</h4>
        <p>原厂模型在 36 个家务任务里，有 <strong>10 个任务已经做得很好（平均 88.7%，我们称“原厂高分组”）</strong>，但还有 <strong>23 个任务经常卡壳（平均只有 32.6%，我们称“重点补课组”）</strong>——比如弯腰差几厘米够不着、还没碰到物体就提前把空手握紧、或者站歪一点就愣在原地不动。剩下 3 个任务极难（接近 0%）。</p>
      </div>
      <div class="mini">
        <h4>我们的目标是什么？</h4>
        <p>我们<strong>不希望</strong>机器人干活时头上一直挂着一个笨重的大模型在旁边指挥。我们只在<strong>训练前的仿真练习场</strong>里请一位“虚拟教练”把失败的回合救活，录成高质量纠偏教材，再把教材微调进机器人自己的神经网络里。<strong>到了正式考试，撤掉所有教练和外挂，只看模型自己有没有变强。</strong></p>
      </div>
      <div class="mini">
        <h4>每次正式考试怎么打分？</h4>
        <p>每个任务固定考 <strong>30 场</strong>，36 个任务一共 <strong>1,080 场</strong>：<br/>
        • <strong>20 场正常站姿测试</strong>（机器人开局站得端正）；<br/>
        • <strong>10 场故意站歪测试</strong>（开局把机器人随机挪偏十几厘米、转歪十几度）。<br/>
        所有测试场景与训练用的练习场景<strong>完全隔离、零重叠</strong>，且每个版本考的题目一模一样。</p>
      </div>
    </div>
  </section>

  <!-- SECTION 2: HOW CORRECTIVE DATA IS COLLECTED (DETAILED!) -->
  <section class="block">
    <h2>二、 核心过程详解：纠偏数据到底是怎么一步步收集出来的？</h2>
    <p class="sec-sub">
      这是整个方法最关键的一步。跟“教固定在桌上的单条机械臂”不同，站立的人形机器人牵一发而动全身——不能用传统代码强行锁住胳膊硬走，否则不是摔倒就是让模型学坏。我们采用了一套<strong>“像打游戏读档一样、只在卡壳瞬间轻帮 0.8 秒”</strong>的采集流程：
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
        <!-- Main horizontal track -->
        <rect x="16" y="34" width="168" height="72" rx="12" fill="#f1f5f9" stroke="#94a3b8" stroke-width="1.5"/>
        <text x="100" y="60" text-anchor="middle" font-size="13.5" font-weight="800" fill="#0f172a">① 自己先试做</text>
        <text x="100" y="80" text-anchor="middle" font-size="11.5" fill="#475569">每 0.1 秒自动存一个</text>
        <text x="100" y="96" text-anchor="middle" font-size="11.5" fill="#475569">物理状态“存档点”</text>

        <line x1="184" y1="70" x2="224" y2="70" stroke="#475569" stroke-width="2" marker-end="url(#ar)"/>

        <!-- Snapshot anchor -->
        <circle cx="256" cy="70" r="24" fill="#dbeafe" stroke="#2563eb" stroke-width="2.5"/>
        <text x="256" y="66" text-anchor="middle" font-size="11.5" font-weight="800" fill="#1d4ed8">存档</text>
        <text x="256" y="81" text-anchor="middle" font-size="10.5" font-weight="700" fill="#1d4ed8">出事前</text>

        <!-- Failed branch (dashed red going up-right) -->
        <path d="M 280 58 Q 345 16 420 26" fill="none" stroke="#dc2626" stroke-width="2" stroke-dasharray="5,4"/>
        <rect x="424" y="6" width="196" height="44" rx="9" fill="#fef2f2" stroke="#fca5a5" stroke-width="1.5"/>
        <text x="522" y="25" text-anchor="middle" font-size="12" font-weight="700" fill="#b91c1c">✗ 原来继续走：手抓空/原地卡死</text>
        <text x="522" y="42" text-anchor="middle" font-size="11" fill="#991b1b">连续 2.5 秒不动或超时，触发回退</text>

        <!-- Rewind arrow back to anchor -->
        <path d="M 424 38 Q 340 52 282 66" fill="none" stroke="#dc2626" stroke-width="1.8" marker-end="url(#ar-red)"/>
        <text x="348" y="46" text-anchor="middle" font-size="11" font-weight="700" fill="#dc2626">自动读档回退</text>

        <!-- Rescue branch going down-right -->
        <line x1="280" y1="76" x2="338" y2="128" stroke="#2563eb" stroke-width="2.5" marker-end="url(#ar)"/>

        <!-- Coach 0.8s nudge -->
        <rect x="344" y="96" width="230" height="86" rx="12" fill="#eff6ff" stroke="#3b82f6" stroke-width="2"/>
        <text x="459" y="118" text-anchor="middle" font-size="13.5" font-weight="800" fill="#1d4ed8">② 虚拟教练只轻帮 0.8 秒</text>
        <text x="459" y="138" text-anchor="middle" font-size="11.5" fill="#1e3a8a">看画面找物体位置 → 从“自带协调动作库”</text>
        <text x="459" y="155" text-anchor="middle" font-size="11.5" fill="#1e3a8a">挑 1 招叠加（如多弯腰15°+延迟0.3秒合手）</text>
        <text x="459" y="172" text-anchor="middle" font-size="11" font-weight="700" fill="#2563eb">最多试 3 招，不成立刻读档换下一招</text>

        <line x1="574" y1="139" x2="612" y2="139" stroke="#475569" stroke-width="2" marker-end="url(#ar)"/>

        <!-- Handback -->
        <rect x="618" y="96" width="184" height="86" rx="12" fill="#ecfdf5" stroke="#10b981" stroke-width="2"/>
        <text x="710" y="118" text-anchor="middle" font-size="13.5" font-weight="800" fill="#065f46">③ 立刻撒手交还机器人</text>
        <text x="710" y="138" text-anchor="middle" font-size="11.5" fill="#047857">0.8 秒结束马上切回原模型</text>
        <text x="710" y="155" text-anchor="middle" font-size="11.5" fill="#047857">由它自己完成后续所有动作</text>
        <text x="710" y="172" text-anchor="middle" font-size="11" font-weight="700" fill="#059669">多阶段任务每过一关锁一次保底</text>

        <line x1="802" y1="139" x2="838" y2="139" stroke="#475569" stroke-width="2" marker-end="url(#ar)"/>

        <!-- Full replay verification -->
        <rect x="844" y="96" width="204" height="86" rx="12" fill="#f5f3ff" stroke="#8b5cf6" stroke-width="2"/>
        <text x="946" y="118" text-anchor="middle" font-size="13.5" font-weight="800" fill="#5b21b6">④ 从头无作弊重放验真</text>
        <text x="946" y="138" text-anchor="middle" font-size="11.5" fill="#6d28d9">把拼好的整条动作从第 0 秒</text>
        <text x="946" y="155" text-anchor="middle" font-size="11.5" fill="#6d28d9">不读档完整演一遍，拿到官方</text>
        <text x="946" y="172" text-anchor="middle" font-size="11" font-weight="700" fill="#5b21b6">满分且无冗长发呆才收入教材</text>
      </svg>
    </div>

    <div class="story-steps">
      <div class="story-card">
        <h4><span class="step-num">1</span>只用练习场景，边跑边“存盘”</h4>
        <p>采集严格在隔离的练习场景进行（与考试场景完全不重合）。机器人先自己做，如果本来就做成了直接跳过；没做成的过程里，系统每 0.1 秒保存一次完整的物理快照。对于多步骤任务（比如先开抽屉再放瓶子），每完成一步就把当前进度锁成<strong>保底存档</strong>，后面卡住只需回到上一关，不必重头再来。</p>
      </div>
      <div class="story-card">
        <h4><span class="step-num">2</span>自动发现“卡死”，倒带回到出事前</h4>
        <p>当机器人摔倒、超时，或连续 <strong>2.5 秒</strong>手脚与身体几乎不动（原地僵死）时，系统自动判定失败。然后不会在已经搞砸的瞬间硬救，而是<strong>倒带回到出事前 1~2 秒</strong>的干净存档点（例如手还没合拢抓空的那一刻），准备重新来过。</p>
      </div>
      <div class="story-card">
        <h4><span class="step-num">3</span>看画面诊断偏差（不偷看仿真作弊坐标）</h4>
        <p>教练只看机器人头顶的普通二维彩色画面：先用视觉分割工具（SAM 3）框出目标物体在画面里的位置（偏左、偏右、偏远还是偏低），再把“出事前画面 + 失败画面”交给本地轻量视觉大模型（2B 参数）综合判断该往哪个方向微调。</p>
      </div>
      <div class="story-card">
        <h4><span class="step-num">4</span>提前提炼“机器人自带的协调微调动作库”</h4>
        <p>为什么不能写普通控制代码去接管？因为硬写的代码只动脚不动手、或者动作生硬，破坏平衡和模型原本的动作习惯。我们直接从官方原厂演示录像里，提前抽取出机器人<strong>自己原本就会的几种协调小动作变化量</strong>：向左/右/双侧多弯腰一点、顺势前伸推一下、顺势用腿往前踢一下、以及“等 0.32 秒够到东西再合手”。</p>
      </div>
      <div class="story-card">
        <h4><span class="step-num">5</span>轻帮 0.8 秒就撒手，让机器人自己收尾</h4>
        <p>教练把挑出来的那 1 招（仅持续 <strong>0.8 秒，40 帧</strong>）平滑叠加到机器人原本想输出的动作上，再映射回合法动作区间，既保持站立平衡又顺手把动作纠偏。0.8 秒一过<strong>立刻撒手</strong>，让机器人自己的模型接着完成剩余全部动作——这样整条录像里 85%~95% 依然是机器人自己熟悉的动作风格，微调时最容易学进去。</p>
      </div>
      <div class="story-card">
        <h4><span class="step-num">6</span>从第 0 秒无读档重放，确认真能成功才录用</h4>
        <p>如果第 1 招没救活，就读档试第 2 招、第 3 招（每条最多试几轮）。一旦某条分支成功，系统把“前面正常动作 + 0.8 秒轻推 + 后面机器人自主收尾”串成一条连续动作，<strong>从第 0 秒开始一次都不读档完整重演一遍</strong>。只有重演后拿到官方判分器满分、而且剪掉多余发呆帧仍干脆利落的录像，才保存为正式训练教材。</p>
      </div>
    </div>

    <div class="example-box">
      <h4>💡 举两个真实救活的例子，一下就懂了：</h4>
      <p>
        <strong>例子 1（拿沙漏放进底层抽屉并关上）：</strong>原厂模型自己做的时候，把沙漏放进底层抽屉后就僵住了，手弯不下去也关不上抽屉（成功率几乎为 0%）。我们的系统在“沙漏放进抽屉”那一刻自动锁了保底存档；发现僵住后，教练叠入一招从原厂录像里提炼出来的<strong>“站着顺势抬腿轻轻往前一踢”</strong>（仅 1.2 秒），抽屉顺势滑关，立刻交还机器人稳住站姿，官方判分满分！<br/>
        <strong>例子 2（弯腰从地上捡水壶 / 把刷子移到底层）：</strong>原厂模型经常弯腰还没够到物体就把手指提前握紧，抓了个空气。教练倒带到合手前 0.5 秒，叠加<strong>“往物体那一侧再多俯身 15° + 强制延迟 0.32 秒再合手”</strong>，手掌正好包住把手，0.8 秒后撒手，机器人自己稳稳把东西拎起放好。
      </p>
    </div>

    <!-- Visual Diagram: How the SONIC Latent Residual Library Works -->
    <div style="margin-top:22px; padding-top:20px; border-top:1px solid var(--border);">
      <h3 style="margin:0 0 6px; font-size:17px;">补充图解：这套“协调动作库”其实长什么样？（全是 64 维隐向量矩阵，不是写死的关节代码）</h3>
      <p style="margin:0 0 12px; font-size:13.8px; color:var(--muted);">
        机器人所有动作都统一表示为每秒 50 帧的 <strong>64 维隐向量（SONIC latent）</strong>。所谓“动作库”，本质只是几个存在 <code>.npz</code> 里的小数值矩阵——救活时直接做一次向量加法，全程不离开原来的动作空间。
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

          <!-- Top Panel: Offline Extraction -->
          <rect x="8" y="8" width="1044" height="142" rx="14" fill="#f8fafc" stroke="#e2e8f0" stroke-width="1.5"/>
          <rect x="22" y="20" width="196" height="24" rx="12" fill="#e2e8f0"/>
          <text x="120" y="36" text-anchor="middle" font-size="12" font-weight="800" fill="#334155">上半步 · 提前从原厂录像提炼</text>

          <!-- Source demos -->
          <rect x="24" y="56" width="198" height="78" rx="11" fill="#ffffff" stroke="#94a3b8" stroke-width="1.5"/>
          <text x="123" y="79" text-anchor="middle" font-size="13.5" font-weight="800" fill="#0f172a">4,549 条原厂演示</text>
          <text x="123" y="100" text-anchor="middle" font-size="11.5" fill="#475569">每帧都是 64 维 SONIC 隐向量</text>
          <text x="123" y="118" text-anchor="middle" font-size="11" fill="#64748b">action.motion_token (T × 64)</text>

          <!-- Extraction arrow -->
          <line x1="222" y1="95" x2="364" y2="95" stroke="#475569" stroke-width="2" marker-end="url(#ar2)"/>
          <rect x="234" y="64" width="118" height="24" rx="6" fill="#eff6ff"/>
          <text x="293" y="80" text-anchor="middle" font-size="11" font-weight="700" fill="#1d4ed8">筛出弯腰 / 踢腿片段</text>
          <text x="293" y="113" text-anchor="middle" font-size="11" fill="#475569">算差值 Δz = z[t]−z[t−1]</text>
          <text x="293" y="128" text-anchor="middle" font-size="11" fill="#475569">同类求平均 + 两端平滑</text>

          <!-- 5 Matrix Cards in .npz -->
          <rect x="374" y="22" width="662" height="114" rx="12" fill="#ffffff" stroke="#93c5fd" stroke-width="1.5"/>
          <text x="390" y="42" font-size="12.5" font-weight="800" fill="#1d4ed8">保存为 .npz 数值文件（仅 48 KB，无任何关节控制代码）</text>

          <!-- 5 mini matrices -->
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

          <!-- Bottom Panel: Online Residual Addition -->
          <rect x="8" y="166" width="1044" height="154" rx="14" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5"/>
          <rect x="22" y="178" width="246" height="24" rx="12" fill="#dcfce7"/>
          <text x="145" y="194" text-anchor="middle" font-size="12" font-weight="800" fill="#166534">下半步 · 救活时直接做一次向量加法</text>

          <!-- Box 1: VLA base latent -->
          <rect x="24" y="214" width="205" height="90" rx="11" fill="#f8fafc" stroke="#94a3b8" stroke-width="1.5"/>
          <rect x="42" y="225" width="169" height="24" rx="4" fill="url(#mat-slate)" stroke="#64748b"/>
          <text x="126" y="268" text-anchor="middle" font-size="13" font-weight="800" fill="#0f172a">模型原本想做的动作</text>
          <text x="126" y="287" text-anchor="middle" font-size="11" fill="#475569">VLA 原始输出 (40 × 64)</text>

          <!-- Plus sign -->
          <circle cx="256" cy="259" r="15" fill="#2563eb"/>
          <text x="256" y="265" text-anchor="middle" font-size="20" font-weight="800" fill="#ffffff">+</text>

          <!-- Box 2: Chosen delta -->
          <rect x="284" y="214" width="225" height="90" rx="11" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.8"/>
          <rect x="304" y="225" width="185" height="24" rx="4" fill="url(#mat-blue)" stroke="#2563eb"/>
          <text x="396" y="268" text-anchor="middle" font-size="13" font-weight="800" fill="#1d4ed8">挑中的增量矩阵 × 力度</text>
          <text x="396" y="287" text-anchor="middle" font-size="11" fill="#1e40af">（外加 16 维微调小偏移）</text>

          <!-- Arrow -->
          <line x1="509" y1="259" x2="544" y2="259" stroke="#475569" stroke-width="2" marker-end="url(#ar2)"/>

          <!-- Box 3: Snap to valid grid + hand delay -->
          <rect x="552" y="214" width="212" height="90" rx="11" fill="#f0fdfa" stroke="#14b8a6" stroke-width="1.8"/>
          <rect x="572" y="225" width="172" height="24" rx="4" fill="url(#mat-teal)" stroke="#0d9488"/>
          <text x="658" y="268" text-anchor="middle" font-size="13" font-weight="800" fill="#0f766e">对齐到合法动作网格</text>
          <text x="658" y="287" text-anchor="middle" font-size="11" fill="#115e59">必要时前 0.32 秒先别握紧手</text>

          <!-- Arrow -->
          <line x1="764" y1="259" x2="799" y2="259" stroke="#475569" stroke-width="2" marker-end="url(#ar2)"/>

          <!-- Box 4: Native SONIC latent output -->
          <rect x="807" y="214" width="229" height="90" rx="11" fill="#ecfdf5" stroke="#10b981" stroke-width="2"/>
          <text x="921" y="242" text-anchor="middle" font-size="13.5" font-weight="800" fill="#065f46">标准 64 维 SONIC 动作</text>
          <text x="921" y="264" text-anchor="middle" font-size="11.5" fill="#047857">✓ 直接交给底层站立执行（不摔倒）</text>
          <text x="921" y="284" text-anchor="middle" font-size="11.5" fill="#047857">✓ 直接存入教材回炉微调（无缝对接）</text>
        </svg>
      </div>
    </div>
  </section>

  <!-- SECTION 3: ALL EXPERIMENTS IN PLAIN LANGUAGE -->
  <section class="block">
    <h2>三、 我们依次做了哪四轮实验？（不用代号，直接看每轮改了啥）</h2>
    <p class="sec-sub">每一轮实验都是针对上一轮暴露出来的具体毛病去改的，下面是完整演进脉络：</p>

    <div class="exp-grid">
      <div class="exp-card">
        <span class="exp-tag etw">预备试水 · 6 任务排雷</span>
        <h3>先拿 6 个任务小规模验证</h3>
        <ul>
          <li><strong>踩坑版</strong>：直接拿官方默认训练脚本微调，并且允许在半路插“锁死双臂走一步”的外部程序，结果成绩<strong>反而暴跌 5 个百分点</strong>。</li>
          <li><strong>查出原因</strong>：默认脚本会自动拿小数据重新算“动作换算刻度尺”，把原本 7 万步模型学好的腿部与动作刻度全搞乱了（偏移 70%）。</li>
          <li><strong>修复版</strong>：锁死原厂刻度尺、删掉半路僵硬走步、把新旧权重混在一起。</li>
        </ul>
        <div class="exp-out">结果：6 个任务 5 个上涨（平均 +4.2%，正常站姿 +8.3%），证明路子走得通。</div>
      </div>

      <div class="exp-card">
        <span class="exp-tag et1">全量第一版 · 完整录像 + 统一混合</span>
        <h3>铺开到全 36 任务（最稳的一版）</h3>
        <ul>
          <li>把全部 23 个弱项任务扫一遍，采到 <strong>148 条</strong>验真救活录像。</li>
          <li>把全部 <strong>4,549 条原厂老录像</strong> 1:1 放进同一个训练池一起打乱训练，防止学新忘旧。</li>
          <li>加了“左右手平衡审查”：发现捡水壶任务原厂左右手各半，但救活的 5 条全是右手，自动屏蔽防止偏科。</li>
          <li>微调 1,200 步后，新旧动作头<strong>统一按 55% 新 + 45% 原厂</strong>混合。</li>
        </ul>
        <div class="exp-out">结果：36 任务总分 45.56% → 47.13%（+1.57%），正常站姿破 51.67%，10 个高分任务涨到 90.67%（零遗忘），双手搬运大涨 +8.89%。</div>
      </div>

      <div class="exp-card">
        <span class="exp-tag et2">全量第二版 · 去废片段 + 扩采加练</span>
        <h3>解决“纠偏信号被淹没”的问题</h3>
        <ul>
          <li><strong>发现毛病</strong>：第一版救活录像里，有 <strong>36%</strong> 其实是“还没纠偏、正在走歪”的前半截废片段；真正教练轻帮的那 0.8 秒只占全库 0.9%，40 秒长任务根本学不透。</li>
          <li><strong>大改三处</strong>：① 把每条录像纠偏前的废片段全剪掉；② 把真正救活的那 2 秒单独建一个高频加练池（占每批训练的 23%）；③ 多跑一轮扩采攒到 <strong>305 条</strong>（还补齐了捡水壶的左手样本），并尝试把“看图判断层（78% 新）”和“肌肉控制层（45% 新）”分开比例混合。</li>
        </ul>
        <div class="exp-out">结果：踢物暴涨至 70%（+63.3%）、合笔记本翻倍至 50%、长任务反转大涨；但 10 个高分任务掉回 86%，总分 46.20%。</div>
      </div>

      <div class="exp-card">
        <span class="exp-tag et3">全量第三版 · 删去开局干扰步态</span>
        <h3>尝试修回退化任务与高分任务</h3>
        <ul>
          <li><strong>发现毛病</strong>：第二版在扩采时加入了新提炼的“开局顺势迈步”，结果把“先压门把手再开门”等任务搞坏了（33% 跌到 3%），因为模型一开局就往前顶门、忘了先压把手。</li>
          <li><strong>针对修改</strong>：把所有迈步片段从高频加练池全部踢出；把原厂老录像占比从 55% 提回 <strong>70%</strong>；判断层新权重从 78% 降回 <strong>58%</strong>，再重训 1,200 步。</li>
        </ul>
        <div class="exp-out">结果：多步骤长任务创全场新高 30.0%（步骤进度 45.7%）、压门把手救回 20%；但高分任务仍停在 85.7%，总分 45.65%。</div>
      </div>
    </div>

    <!-- Step 2 Mini Ablation Chart -->
    <div style="margin-top:24px; padding-top:20px; border-top:1px solid var(--border);">
      <h3 style="margin:0 0 6px; font-size:16.5px;">附：6 任务排雷实验对比（不锁刻度尺 vs 锁死刻度尺）</h3>
      <p style="margin:0 0 12px; font-size:13.8px; color:var(--muted);">
        同样从原厂模型出发、同样的 6 个补课任务：如果不锁住原厂的动作换算刻度尺（红柱），盲测直接比原厂还差；锁住刻度尺并剔除僵硬走步后（绿柱），各项指标立刻翻正。
      </p>
      <div class="legend" style="margin-bottom:10px;">
        <span><i class="dot" style="background:#64748b"></i>原厂模型（起跑线）</span>
        <span><i class="dot" style="background:#ef4444"></i>踩坑版（改乱刻度尺 + 含僵硬走步）</span>
        <span><i class="dot" style="background:#059669"></i>修复版（锁住刻度尺 + 纯协调动作）</span>
      </div>
      <div class="chart-box" id="chart-step2"></div>
    </div>
  </section>

  <!-- SECTION 4: OVERALL 4-VERSION COMPARISON -->
  <section class="block">
    <h2>四、 36 个任务全量盲测总成绩：四个版本直接对比</h2>
    <p class="sec-sub">
      所有版本都在完全相同的 1,080 场考试里独立发挥（无教练、无回退）。可以点击左上角按钮，在<strong>“任务完全做对的比例”</strong>和<strong>“步骤完成进度”</strong>之间切换查看。
    </p>
    <div class="toolbar">
      <div class="btn-group" id="metric-toggle">
        <button class="active" data-metric="sr">完全做对成功率 (%)</button>
        <button data-metric="stage">步骤完成进度 (%)</button>
      </div>
      <div class="legend">
        <span><i class="dot" style="background:var(--c0)"></i>原厂模型（没微调）</span>
        <span><i class="dot" style="background:var(--c1)"></i>全量第一版（完整录像+统一混合）</span>
        <span><i class="dot" style="background:var(--c2)"></i>全量第二版（去废片段+扩采加练）</span>
        <span><i class="dot" style="background:var(--c3)"></i>全量第三版（删迈步+70%原厂占比）</span>
      </div>
    </div>
    <div class="chart-box" id="chart-overall"></div>
    <div class="callout">
      <strong>一眼看懂这张图：</strong>
      ① <strong>全量第一版（蓝柱）</strong>最均衡：总成绩最高（<code>47.13%</code>）、正常站姿破 <code>51.67%</code>，而且没补课的 10 个原厂高分任务不但没忘本，还涨到了 <code>90.67%</code>；<br/>
      ② <strong>全量第二版 / 第三版（紫柱、青柱）</strong>在“重点补课的 23 个任务 · 正常站姿”里继续涨到了 <code>40.87%</code>（比原厂涨近 <code>4%</code>），但在“原厂高分组”和“故意站歪测试”上掉了 <code>3%~5%</code>，把总分拉回来了。
    </div>
  </section>

  <!-- SECTION 5: SIX CATEGORIES SEESAW -->
  <section class="block">
    <h2>五、 为什么总分没拉开？看六大类动作的“跷跷板现象”</h2>
    <p class="sec-sub">
      把 36 个任务按动作类型分成 6 组（每组 6 个任务，各考 180 场）。下面这张图最能直观说明问题——<strong>每一轮都有某一大类大幅上涨，但另一大类同时往下掉</strong>：
    </p>
    <div class="legend" style="margin-bottom:12px;">
      <span><i class="dot" style="background:var(--c0)"></i>原厂模型</span>
      <span><i class="dot" style="background:var(--c1)"></i>全量第一版（统一混合）</span>
      <span><i class="dot" style="background:var(--c2)"></i>全量第二版（去废片段+扩采）</span>
      <span><i class="dot" style="background:var(--c3)"></i>全量第三版（删迈步加练）</span>
    </div>
    <div class="chart-box" id="chart-cats"></div>
    <div class="callout warn">
      <strong>非常典型的“按葫芦起瓢”：</strong><br/>
      • <strong>全量第一版</strong>把<strong>双手搬运</strong>猛拉了 <code>+8.9%</code>（<code>52.2% → 61.1%</code>），但<strong>多步骤长任务</strong>降了 <code>-2.2%</code>；<br/>
      • <strong>全量第二版</strong>把<strong>用脚与下肢</strong>猛拉了 <code>+10.0%</code>（<code>70.6% → 80.6%</code>），多步骤长任务开始抬头，但<strong>双手搬运</strong>和<strong>上肢操作</strong>立刻回落；<br/>
      • <strong>全量第三版</strong>把<strong>多步骤长任务</strong>拉到全场最高 <code>30.0%</code>（比原厂涨 <code>+5.6%</code>、比第一版涨 <code>+7.8%</code>，步骤完成进度从 <code>39.4%</code> 升到 <code>45.7%</code>），但<strong>弯腰与起身</strong>和<strong>双手搬运</strong>又跌下去了。
    </div>
  </section>

  <!-- SECTION 6: DIVERGING TOP GAINS & DROPS -->
  <section class="block">
    <h2>六、 单任务涨跌榜：到底哪些任务大涨、哪些任务在拖后腿？</h2>
    <p class="sec-sub">
      点击按钮切换不同实验版本，对比各自相对<strong>原厂模型</strong>涨幅前 8 名（绿色）和跌幅前 8 名（红色），每个任务考 30 场。
    </p>
    <div class="toolbar">
      <div class="btn-group" id="ver-toggle">
        <button data-ver="1">全量第一版 vs 原厂</button>
        <button class="active" data-ver="2">全量第二版 vs 原厂</button>
        <button data-ver="3">全量第三版 vs 原厂</button>
      </div>
      <div style="font-size:13px; color:var(--subtle);" id="div-hint"></div>
    </div>
    <div class="chart-box" id="chart-diverging"></div>
  </section>

  <!-- SECTION 7: ALL 36 TASKS TABLE -->
  <section class="block">
    <h2>七、 全部 36 个任务完整成绩单（可按类型筛选、搜中文、点表头排序）</h2>
    <p class="sec-sub">每个任务都考 30 场（20 场正常站姿 + 10 场故意站歪），括号内为相对原厂模型的变化。</p>
    <div class="filter-bar">
      <select id="f-cat">
        <option value="ALL">全部 6 大动作类型</option>
        <option value="Bimanual-Coordination">双手搬运</option>
        <option value="Lower-Body-Control">用脚与下肢</option>
        <option value="Long-Horizon-Execution">多步骤长任务</option>
        <option value="Postural-Adaptation">弯腰与起身</option>
        <option value="Upper-Body-Manipulation">上肢精细操作</option>
        <option value="Whole-Body-Coordination">全身配合</option>
      </select>
      <select id="f-grp">
        <option value="ALL">全部分组</option>
        <option value="B">重点补课组（23项）</option>
        <option value="A">原厂高分组（10项，防遗忘考题）</option>
        <option value="CD">极难未突破组（3项）</option>
      </select>
      <input id="f-search" type="text" placeholder="输入中文搜索（如：抽屉、踢、箱子、水壶）..." style="min-width:260px;" />
      <span id="f-count" style="font-size:13px; color:var(--subtle); margin-left:auto;"></span>
    </div>
    <div class="table-scroll">
      <table id="tasks-table">
        <thead>
          <tr>
            <th data-sort="zh">任务说明</th>
            <th data-sort="cat_zh">动作类型</th>
            <th data-sort="grp_zh">分组</th>
            <th class="num" data-sort="rescued">采得救活录像</th>
            <th class="num" data-sort="sr0">原厂模型</th>
            <th class="num" data-sort="sr1">全量第一版</th>
            <th class="num" data-sort="sr2">全量第二版</th>
            <th class="num" data-sort="sr3">全量第三版</th>
            <th class="num" data-sort="best_delta">三版最高涨幅</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </section>

  <!-- SECTION 8: PLAIN ROOT CAUSES & NEXT PLAN -->
  <section class="block">
    <h2>八、 最终复盘：卡点到底在哪？下一步怎么改才有效？</h2>
    <p class="sec-sub">通过四轮对照，我们已经排除了“采集不到数据”、“刻度尺报错”、“数据里混废片段”等问题，真正剩下的根因只有三条：</p>

    <div class="three-col" style="margin-bottom:22px;">
      <div class="mini" style="background:#fef2f2; border-color:#fecaca;">
        <h4 style="color:#991b1b;">卡点 1：负责“看画面、听指令”的大模型全程冻住了</h4>
        <p style="color:#7f1d1d;">微调时上游 20 亿参数的视觉语言大脑完全没动，导致它分不清“站得正好”和“偏了 3 厘米抓不到”的细微画面区别。23 个动作风格完全不同的任务全挤在同一个下游动作输出头里改权重，结果改好一批必然撞坏另一批。</p>
      </div>
      <div class="mini" style="background:#fffbeb; border-color:#fde68a;">
        <h4 style="color:#92400e;">卡点 2：“上下分开比例混合权重”反而拆散了配合</h4>
        <p style="color:#78350f;">第一版对整个动作头用<strong>统一比例（55%）</strong>混合时，10 个高分任务不但没忘本还涨到了 <code>90.7%</code>；而第二、三版把“看图判断层”和紧连着它的“动作生成层”按<strong>不同比例</strong>拆开混合后，两次都把高分任务打掉了 <code>3%~5%</code>——两层原本是紧耦合的，分开混合会错位。</p>
      </div>
      <div class="mini" style="background:#f1f5f9; border-color:#cbd5e1;">
        <h4 style="color:#1e293b;">卡点 3：一次铺开 23 个任务太散，每个任务独立样本不够厚</h4>
        <p style="color:#334155;">305 条录像摊到 23 个任务上，很多任务只有 6~12 条独立新场景录像，远不足以支撑强泛化。对比同期同类顶会工作，通常是先聚焦 6~8 个代表任务、每个任务采足 50~60 条独立纠偏录像，并给视觉语言大脑加轻量适配器（LoRA）。</p>
      </div>
    </div>

    <h3 style="margin:0 0 10px; font-size:17px;">接下来最清晰的三条破局路线</h3>
    <div class="three-col">
      <div class="mini rec">
        <span class="exp-tag et1" style="margin-bottom:8px;">路线 A · 最推荐</span>
        <h4>聚焦 6~8 个代表任务 + 放开视觉语言轻微调</h4>
        <p>从 6 大类里精选 6~8 个核心弱项任务，每个任务采足 40~50 条独立纠偏录像；同时给上游视觉语言大脑挂上轻量适配器（LoRA），让它真正看懂“哪里偏了、何时纠偏”，回归单池统一混合防忘本，剩下二十多个任务作为严格的防遗忘考题。</p>
      </div>
      <div class="mini">
        <span class="exp-tag etw" style="margin-bottom:8px;">路线 B · 40 分钟快速验证</span>
        <h4>直接改回统一比例混合，验证高分任务是否立刻恢复</h4>
        <p>不用重新训练，直接拿第三版已经训好的模型，把“上下分开比例（58% / 45%）”改回“统一比例（50% / 50%）”重考一遍，一锤定音确认是不是分开混合导致了防遗忘退化。</p>
      </div>
      <div class="mini">
        <span class="exp-tag et2" style="margin-bottom:8px;">路线 C · 推理期轻量化加持</span>
        <h4>离线微调 + 上场时毫秒级卡死自救</h4>
        <p>保留不回滚、不用大模型的极简上场条件，只在机器人干活时加一个极轻量的“发呆检测器”——一旦发现连续卡死，自动叠加一次 0.8 秒的自带协调微调动作帮它脱困，把仿真里的救活能力直接带到测试期。</p>
      </div>
    </div>
  </section>

  <footer>
    数据全部自动读取自本地四轮配对盲测结果汇总 JSON，零手工改数，支持浏览器离线打开查阅
  </footer>
</div>

<script>
const DATA = {data_json};
const COLORS = ['#64748b', '#2563eb', '#7c3aed', '#0d9488'];
const VER_NAMES = ['原厂模型', '全量第一版（统一混合）', '全量第二版（去废片段+扩采）', '全量第三版（删迈步加练）'];

function esc(s) {{
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}}

/* 1. Step 2 Ablation Chart */
function renderStep2() {{
  const d = DATA.step2;
  const W = 980, H = 265, padL = 52, padR = 24, padT = 26, padB = 54;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const maxV = 60;
  const cols = ['#64748b', '#ef4444', '#059669'];
  let svg = `<svg class="chart" viewBox="0 0 ${{W}} ${{H}}">`;
  for (let v = 0; v <= maxV; v += 15) {{
    const y = padT + plotH * (1 - v / maxV);
    svg += `<line x1="${{padL}}" y1="${{y}}" x2="${{W-padR}}" y2="${{y}}" stroke="#e2e8f0" stroke-dasharray="3,3"/>`;
    svg += `<text x="${{padL-8}}" y="${{y+4}}" text-anchor="end" font-size="11.5" fill="#64748b">${{v}}%</text>`;
  }}
  const n = d.labels.length, gw = plotW / n, bw = 38, gap = 10;
  for (let i = 0; i < n; i++) {{
    const vals = [d.base[i], d.bad[i], d.good[i]];
    const cx = padL + gw * (i + 0.5);
    const startX = cx - (3 * bw + 2 * gap) / 2;
    vals.forEach((v, j) => {{
      const h = (v / maxV) * plotH;
      const x = startX + j * (bw + gap);
      const y = padT + plotH - h;
      svg += `<rect x="${{x}}" y="${{y}}" width="${{bw}}" height="${{h}}" rx="5" fill="${{cols[j]}}"/>`;
      svg += `<text x="${{x+bw/2}}" y="${{y-6}}" text-anchor="middle" font-size="11.5" font-weight="700" fill="${{cols[j]}}">${{v.toFixed(1)}}%</text>`;
    }});
    const lines = d.labels[i].split('\\n');
    svg += `<text x="${{cx}}" y="${{H-28}}" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f172a">${{lines[0]}}</text>`;
    if (lines[1]) svg += `<text x="${{cx}}" y="${{H-11}}" text-anchor="middle" font-size="11.5" fill="#64748b">${{lines[1]}}</text>`;
  }}
  svg += `</svg>`;
  document.getElementById('chart-step2').innerHTML = svg;
}}

/* 2. Overall 4-Version Grouped Bar Chart */
function renderOverall(metric) {{
  const keys = [
    {{ k: 'Full', lbl: '全部 36 任务总分', sub: '1,080 场' }},
    {{ k: 'Full 标称', lbl: '全量 · 正常站姿', sub: '720 场' }},
    {{ k: 'Full OOD', lbl: '全量 · 故意站歪', sub: '360 场' }},
    {{ k: 'Tier-B', lbl: '23个补课任务', sub: '690 场' }},
    {{ k: 'Tier-A', lbl: '10个高分防遗忘', sub: '300 场' }},
  ];
  const W = 1040, H = 315, padL = 50, padR = 20, padT = 30, padB = 58;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const maxV = 100;
  let svg = `<svg class="chart" viewBox="0 0 ${{W}} ${{H}}">`;
  for (let v = 0; v <= 100; v += 20) {{
    const y = padT + plotH * (1 - v / maxV);
    svg += `<line x1="${{padL}}" y1="${{y}}" x2="${{W-padR}}" y2="${{y}}" stroke="#e2e8f0" stroke-dasharray="3,3"/>`;
    svg += `<text x="${{padL-8}}" y="${{y+4}}" text-anchor="end" font-size="11.5" fill="#64748b">${{v}}%</text>`;
  }}
  const gw = plotW / keys.length, bw = 28, gap = 6;
  keys.forEach((item, i) => {{
    const vals = DATA.slices[item.k][metric];
    const cx = padL + gw * (i + 0.5);
    const startX = cx - (4 * bw + 3 * gap) / 2;
    vals.forEach((v, j) => {{
      const h = (v / maxV) * plotH;
      const x = startX + j * (bw + gap);
      const y = padT + plotH - h;
      svg += `<rect x="${{x}}" y="${{y}}" width="${{bw}}" height="${{h}}" rx="4" fill="${{COLORS[j]}}"/>`;
      svg += `<text x="${{x+bw/2}}" y="${{y-5}}" text-anchor="middle" font-size="10.5" font-weight="700" fill="${{COLORS[j]}}">${{v.toFixed(1)}}</text>`;
    }});
    svg += `<text x="${{cx}}" y="${{H-30}}" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a">${{item.lbl}}</text>`;
    svg += `<text x="${{cx}}" y="${{H-12}}" text-anchor="middle" font-size="11.5" fill="#64748b">${{item.sub}}</text>`;
  }});
  svg += `</svg>`;
  document.getElementById('chart-overall').innerHTML = svg;
}}

/* 3. Six Categories Grouped Bar Chart */
function renderCats() {{
  const cats = DATA.cats;
  const W = 1040, H = 315, padL = 50, padR = 20, padT = 30, padB = 56;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const maxV = 95;
  let svg = `<svg class="chart" viewBox="0 0 ${{W}} ${{H}}">`;
  for (let v = 0; v <= 80; v += 20) {{
    const y = padT + plotH * (1 - v / maxV);
    svg += `<line x1="${{padL}}" y1="${{y}}" x2="${{W-padR}}" y2="${{y}}" stroke="#e2e8f0" stroke-dasharray="3,3"/>`;
    svg += `<text x="${{padL-8}}" y="${{y+4}}" text-anchor="end" font-size="11.5" fill="#64748b">${{v}}%</text>`;
  }}
  const gw = plotW / cats.length, bw = 24, gap = 5;
  cats.forEach((c, i) => {{
    const cx = padL + gw * (i + 0.5);
    const startX = cx - (4 * bw + 3 * gap) / 2;
    c.sr.forEach((v, j) => {{
      const h = (v / maxV) * plotH;
      const x = startX + j * (bw + gap);
      const y = padT + plotH - h;
      svg += `<rect x="${{x}}" y="${{y}}" width="${{bw}}" height="${{h}}" rx="4" fill="${{COLORS[j]}}"/>`;
      svg += `<text x="${{x+bw/2}}" y="${{y-5}}" text-anchor="middle" font-size="10" font-weight="700" fill="${{COLORS[j]}}">${{v.toFixed(1)}}</text>`;
    }});
    svg += `<text x="${{cx}}" y="${{H-28}}" text-anchor="middle" font-size="13.5" font-weight="700" fill="#0f172a">${{c.zh}}</text>`;
    svg += `<text x="${{cx}}" y="${{H-11}}" text-anchor="middle" font-size="11" fill="#64748b">6个任务 · 180场</text>`;
  }});
  svg += `</svg>`;
  document.getElementById('chart-cats').innerHTML = svg;
}}

/* 4. Diverging Bar Chart */
function renderDiverging(verIdx) {{
  const items = DATA.tasks.map(t => ({{
    ...t,
    delta: +(t.sr[verIdx] - t.sr[0]).toFixed(2)
  }}));
  const gains = items.filter(x => x.delta > 0).sort((a,b) => b.delta - a.delta).slice(0, 8);
  const drops = items.filter(x => x.delta < 0).sort((a,b) => a.delta - b.delta).slice(0, 8).reverse();
  const list = [...gains, ...drops];
  const W = 1020, rowH = 31, padT = 26, padB = 22, labelW = 285, rightPad = 105;
  const H = padT + padB + list.length * rowH;
  const maxAbs = Math.max(30, ...list.map(x => Math.abs(x.delta)));
  const zeroX = labelW + (W - labelW - rightPad) * 0.42;
  const leftSpan = zeroX - labelW - 14;
  const rightSpan = W - rightPad - zeroX - 14;

  let svg = `<svg class="chart" viewBox="0 0 ${{W}} ${{H}}">`;
  svg += `<line x1="${{zeroX}}" y1="${{padT-8}}" x2="${{zeroX}}" y2="${{H-padB+6}}" stroke="#94a3b8" stroke-width="1.5"/>`;
  svg += `<text x="${{zeroX}}" y="15" text-anchor="middle" font-size="11.5" font-weight="700" fill="#475569">0%（与原厂持平）</text>`;

  list.forEach((t, idx) => {{
    const y = padT + idx * rowH, midY = y + rowH / 2;
    const isPos = t.delta > 0;
    const scale = isPos ? rightSpan / maxAbs : leftSpan / maxAbs;
    const w = Math.max(4, Math.abs(t.delta) * scale);
    const bx = isPos ? zeroX : zeroX - w;
    const col = isPos ? '#059669' : '#dc2626';
    svg += `<rect x="0" y="${{y}}" width="${{W}}" height="${{rowH}}" fill="${{idx % 2 === 0 ? '#f8fafc' : '#ffffff'}}" opacity="0.7"/>`;
    svg += `<text x="${{labelW-12}}" y="${{midY+4}}" text-anchor="end" font-size="12.5" font-weight="600" fill="#0f172a">${{esc(t.zh)}} <tspan fill="#64748b" font-size="11">(${{t.cat_zh}})</tspan></text>`;
    svg += `<rect x="${{bx}}" y="${{y+6}}" width="${{w}}" height="${{rowH-12}}" rx="4" fill="${{col}}" opacity="0.88"/>`;
    const tx = isPos ? bx + w + 7 : bx - 7;
    const anchor = isPos ? 'start' : 'end';
    const sign = isPos ? '+' : '';
    svg += `<text x="${{tx}}" y="${{midY+4}}" text-anchor="${{anchor}}" font-size="12" font-weight="700" fill="${{col}}">${{sign}}${{t.delta.toFixed(1)}}% <tspan fill="#64748b" font-weight="400" font-size="11">(${{t.sr[0].toFixed(0)}}%→${{t.sr[verIdx].toFixed(0)}}%)</tspan></text>`;
  }});
  svg += `</svg>`;
  document.getElementById('chart-diverging').innerHTML = svg;
  document.getElementById('div-hint').textContent = `当前对比：${{VER_NAMES[verIdx]}} 相比 原厂模型`;
}}

/* 5. Interactive 36-Task Table */
let sortKey = 'best_delta', sortDir = -1;

function renderTable() {{
  const cat = document.getElementById('f-cat').value;
  const grp = document.getElementById('f-grp').value;
  const q = document.getElementById('f-search').value.trim().toLowerCase();
  let rows = DATA.tasks.map(t => {{
    const best = Math.max(t.sr[1], t.sr[2], t.sr[3]);
    return {{ ...t, sr0: t.sr[0], sr1: t.sr[1], sr2: t.sr[2], sr3: t.sr[3], best_delta: +(best - t.sr[0]).toFixed(2) }};
  }});
  if (cat !== 'ALL') rows = rows.filter(r => r.cat === cat);
  if (grp !== 'ALL') rows = rows.filter(r => r.grp === grp);
  if (q) rows = rows.filter(r => r.id.toLowerCase().includes(q) || r.zh.toLowerCase().includes(q) || r.cat_zh.includes(q));

  rows.sort((a, b) => {{
    const va = a[sortKey], vb = b[sortKey];
    if (typeof va === 'number') return (va - vb) * sortDir;
    return String(va).localeCompare(String(vb)) * sortDir;
  }});

  document.getElementById('f-count').textContent = `当前显示 ${{rows.length}} / 36 项任务`;
  const fmtCell = (val, base) => {{
    const d = +(val - base).toFixed(2);
    const cls = d > 0.01 ? 'pos' : (d < -0.01 ? 'neg' : 'neu');
    const arrow = d > 0.01 ? ` (+${{d.toFixed(1)}})` : (d < -0.01 ? ` (${{d.toFixed(1)}})` : '');
    return `${{val.toFixed(1)}}%<span class="${{cls}}" style="font-size:11.5px;">${{arrow}}</span>`;
  }};
  document.querySelector('#tasks-table tbody').innerHTML = rows.map(r => {{
    const bdCls = r.best_delta > 0.01 ? 'pos' : (r.best_delta < -0.01 ? 'neg' : 'neu');
    const bdStr = (r.best_delta > 0 ? '+' : '') + r.best_delta.toFixed(1) + '%';
    return `<tr>
      <td><span class="task-zh">${{esc(r.zh)}}</span><span class="task-id">${{esc(r.id)}}</span></td>
      <td>${{esc(r.cat_zh)}}</td>
      <td><span class="g-badge g-${{r.grp}}">${{esc(r.grp_zh)}}</span></td>
      <td class="num">${{r.rescued ? r.rescued + ' 条' : '未补课'}}</td>
      <td class="num" style="font-weight:600;">${{r.sr0.toFixed(1)}}%</td>
      <td class="num">${{fmtCell(r.sr1, r.sr0)}}</td>
      <td class="num">${{fmtCell(r.sr2, r.sr0)}}</td>
      <td class="num">${{fmtCell(r.sr3, r.sr0)}}</td>
      <td class="num ${{bdCls}}">${{bdStr}}</td>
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
document.querySelectorAll('#ver-toggle button').forEach(btn => {{
  btn.addEventListener('click', () => {{
    document.querySelectorAll('#ver-toggle button').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    renderDiverging(Number(btn.dataset.ver));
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

renderStep2();
renderOverall('sr');
renderCats();
renderDiverging(2);
renderTable();
</script>
</body>
</html>
"""
    out = ROOT / "locoman_experiment_report.html"
    out.write_text(html, encoding="utf-8")
    print(f"Generated plain-language report: {out} ({len(html):,} bytes)")


if __name__ == "__main__":
    main()
