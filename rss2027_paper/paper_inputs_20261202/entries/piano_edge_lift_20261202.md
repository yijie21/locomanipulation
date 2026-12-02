# piano_edge_lift_20261202：只把第一下命令的高度改 1.2 cm，看钢琴上"指尖被琴键前沿挡住"是不是由这个高度决定

> 预注册（2026-12-02 写，正式运行之前）。

- 日期：2026-12-02
- 机器 / GPU：vastgpu，GPU 1；同时 2 个仿真进程（本机还有 SONIC 备份采集的 12 个进程，合计 14 个）
- 代码版本：分支 selfwm 工作树（未提交）。
  - 新开关：`simple_bench.py` 的 `TG_PRE_CMD_DZ`（米，默认 0 = 关）：第一下伸手（pregrasp）的命令在修正之后沿世界 z 平移这么多，别的都不变。md5 cd92189b。
  - `tg_one.sh` 可选第 13 个参数（只接受 `TG_名字=值`），md5 426031e5。
  - 新脚本：`scripts/experiments/piano_edge_lift_20261202/pel_run.sh`（md5 2be66f4e）、`pel_eval.py`（md5 96fa3384）。
  - 正式运行从冻结副本 `outputs/piano_edge_lift_20261202/asrun` 跑。
- 模型：D2x（`selfmodel_dex1data_20261201/train/models_D2x_s0/E3_ensemble_f1`）和 D2，修指尖（规则 R，`--correct-point tip`）。
- 设置：PianoPress，ScaleBFM，原地选站位（站位 0.36 / −0.11，起点抖动 0.06 m / 8°），测试集 60 局（0–29 是 1.5 倍琴键，30–59 是 2 倍琴键）。
- 关联：
  - `selfmodel_dex1data_20261201` 的"后续只读诊断"一节和判断 B76：D2x 下钢琴第一下伸手有 16 / 30 局（2 倍琴键）指尖顶在邻键前沿停住；独立复核认可碰撞，不认可"命令低 1.2 cm 是原因"，因为没有干预。
  - 复核提的推翻实验 E1（D2x 命令抬高 1.2 cm）和 E2（D2 命令压低 1.2 cm）。
  - 用户 12-02："先做 1，再做 2"（1 = 这个实验，2 = 改第一下伸手的路线后重测钢琴）。

## 假设

D2x 在 2 倍琴键上比 D2 多撞琴键前沿，是因为它第一下的命令比 D2 低约 1.2 cm（同一局里 D2x − D2 的命令 z 是 −0.85 到 −1.42 cm）。D2 的手实际落点比目标高 1.0–1.6 cm，这点多出来的高度让指尖擦过了前沿。

为什么认为它成立：
- 原地选站位 2 倍琴键，D2 第一下碰到琴键但走过去了的 14 局，D2x 全部停住（14 / 14）；D2 没碰到的 15 局里 D2x 只停住 1 局。
- 同一局里两个模型的手在停住之前走同一条路；命令的姿态相同，位置差主要在 z。
- 原地对齐设置里 D2x 第一下仍偏高 1.4 cm，停住的只有 5 局。

为什么可能不成立：命令在 x、y 上也差 0.3–0.7 cm；1.2 cm 是所有局都有的偏移，被挡住和没被挡住的局差不多。

## 预测（启动前写，首次启动后锁定）

四组，都在同一份冻结代码上跑：
- **x0**：D2x 原样（60 局）。
- **xu**：D2x，第一下命令抬高 1.2 cm（60 局）。
- **td**：D2，第一下命令压低 1.2 cm（60 局）。
- **xh**：D2x，第一下命令抬高 0.6 cm（只跑 2 倍琴键 30 局）。

"停在前端面"的判法和只读诊断里一样：第一下结束时指尖离琴键前端不到 1.5 cm 且高出键面不到 1 cm。

- **P1（复现）**：x0 和 `selfmodel_dex1data_20261201/tg/stance` 里 D2x 的 60 行一致：成功数差 0 局，"停在前端面"差 0 局。理由：仿真是确定的，D2 的六组重跑都逐局复现过；开关默认关时不走新代码。
- **P2（主指标）**：xu 在 2 倍琴键上停在前端面 0–3 局（x0 是 16）；成功 ≥ 26 / 30（x0 是 15）。1.5 倍琴键：成功 ≥ 28 / 30（x0 是 30），停在前端面 0 局。理由：D2 的命令平均就高这么多，D2 只停住 1 局；没被挡住的局 D2x 14 / 14 成功。
- **P3**：td 在 2 倍琴键上停在前端面 ≥ 10 局（D2 原样是 1）；成功 ≤ 12 / 30（D2 原样是 19）。理由：压低后 D2 的命令高度和 D2x 差不多。
- **P4**：xh 在 2 倍琴键上停在前端面 4–12 局。理由：剂量减半，应落在 16 和 0–3 之间。

## 判据（什么结果会让我放弃或修改假设）

- **P1 不成立**（x0 没复现）：先停下查原因（冻结代码、开关、机器负载），其余三组不读。
- **证实**：xu 停在前端面 ≤ 3 且 td ≥ 10。结论写成"第一下命令的高度决定了会不会被前沿挡住"。实验 2 的路线改法按"让指尖在前沿处多出至少这么多高度"来设计。
- **否定**：xu 停在前端面 ≥ 10。假设放弃，原因在别处（x、y 的差别或别的）；实验 2 仍然做，但开发局上要多试几种改法，不能只靠抬高。
- **只成立一半**：xu ≤ 3 但 td < 5。抬高能解开 D2x，但压低挡不住 D2，说明 D2 的 x、y 命令也有份；照实写。
- 其余情况：照实写成"部分成立"，给出数字，不下因果结论。
- xu 的成功数不进任何报告表格：这是在已经看过的测试局上做的诊断，命令被人为平移过。

## 预测修订

## 结果（贴原始输出，不转述）

启动（02:31 UTC，条目 md5 0b0afed2，冻结副本 1745 个文件、md5 fb415e1f）：

```bash
# notebook: piano_edge_lift_20261202
setsid nohup bash /workspace/code/locomanipulation-selfwm/scripts/experiments/piano_edge_lift_20261202/pel_run.sh > .../logs/driver.out 2>&1 < /dev/null &
```

`outputs/piano_edge_lift_20261202/logs/run.log`：

```
2026-12-02T02:31:07Z start; entry md5 0b0afed2
2026-12-02T02:31:08Z frozen copy: 1745 files, md5 fb415e1f
2026-12-02T02:37:37Z x0 RDTX [] exit 0 rows 60
2026-12-02T02:37:44Z xu RDTX [TG_PRE_CMD_DZ=0.012] exit 0 rows 60
2026-12-02T02:41:01Z xh RDTX [TG_PRE_CMD_DZ=0.006] exit 0 rows 30
2026-12-02T02:43:51Z td RDT [TG_PRE_CMD_DZ=-0.012] exit 0 rows 60
2026-12-02T02:43:52Z DONE
```

`python3 scripts/experiments/piano_edge_lift_20261202/pel_eval.py outputs/piano_edge_lift_20261202` 的输出（`eval.txt`，全文）：

```
(0) the switch as recorded in the rows (stages[0].pre_cmd_dz, m)
  x0: expected 0.0, rows {0.0: 60} -> ok
  xh: expected 0.006, rows {0.006: 30} -> ok
  xu: expected 0.012, rows {0.012: 60} -> ok
  td: expected -0.012, rows {-0.012: 60} -> ok

(1) x0 against the earlier D2x rows (the same code path with the switch off)
  common 60, success differs 0, at-the-face differs 0, stage count differs 0, largest tip_miss difference 0.00 cm

(2) per arm: first reach at the keys' front face / successes
  D2x, earlier run   | 2x keys: at the face 16/30, success 15/30, wrong key 15, tip z - aim (not at the face) median -0.06 cm | 1.5x keys: at the face  0/30, success 30/30, wrong key  0, tip z - aim (not at the face) median -0.27 cm
  D2x as it is       | 2x keys: at the face 16/30, success 15/30, wrong key 15, tip z - aim (not at the face) median -0.06 cm | 1.5x keys: at the face  0/30, success 30/30, wrong key  0, tip z - aim (not at the face) median -0.27 cm
  D2x +0.6 cm        | 2x keys: at the face  8/30, success 22/30, wrong key  8, tip z - aim (not at the face) median +0.52 cm | 1.5x keys: not run
  D2x +1.2 cm        | 2x keys: at the face  0/30, success 30/30, wrong key  0, tip z - aim (not at the face) median +1.05 cm | 1.5x keys: at the face  0/30, success 30/30, wrong key  0, tip z - aim (not at the face) median +0.99 cm
  D2, earlier run    | 2x keys: at the face  1/30, success 19/30, wrong key  1, tip z - aim (not at the face) median +1.05 cm | 1.5x keys: at the face  0/30, success 12/30, wrong key  0, tip z - aim (not at the face) median +0.98 cm
  D2 -1.2 cm         | 2x keys: at the face 16/30, success  5/30, wrong key 16, tip z - aim (not at the face) median -0.13 cm | 1.5x keys: at the face  0/30, success 14/30, wrong key  0, tip z - aim (not at the face) median -0.28 cm

(3) 2x keys, the same episodes: at the face before -> after (pairs), and successes gained : lost
  D2x as it is -> D2x +0.6 cm: face->face 8, face->free 8, free->face 0, free->free 14; successes gained 7 : lost 0
  D2x as it is -> D2x +1.2 cm: face->face 0, face->free 16, free->face 0, free->free 14; successes gained 15 : lost 0
  D2, earlier run -> D2 -1.2 cm: face->face 1, face->free 0, free->face 15, free->free 14; successes gained 0 : lost 14

(4) 2x keys per episode: at the face (F) or not (-), outcome in brackets
    idx key | D2x before  x0        +0.6      +1.2      | D2 before  D2 -1.2
      0   0 | F [wrong]   F [wrong] F [wrong] - [ok   ] | - [ok   ]  F [wrong]
      1   5 | F [wrong]   F [wrong] - [ok   ] - [ok   ] | - [ok   ]  F [wrong]
      2   0 | F [wrong]   F [wrong] - [ok   ] - [ok   ] | - [ok   ]  F [wrong]
      3   5 | F [wrong]   F [wrong] F [wrong] - [ok   ] | - [ok   ]  F [wrong]
      4   8 | F [wrong]   F [wrong] F [wrong] - [ok   ] | - [ok   ]  F [wrong]
      5   9 | F [wrong]   F [wrong] F [wrong] - [ok   ] | - [ok   ]  F [wrong]
      6   8 | F [wrong]   F [wrong] - [ok   ] - [ok   ] | - [ok   ]  F [wrong]
      7   3 | - [ok   ]   - [ok   ] - [ok   ] - [ok   ] | - [fail ]  - [fail ]
      8   1 | F [wrong]   F [wrong] - [ok   ] - [ok   ] | - [ok   ]  F [wrong]
      9   5 | F [wrong]   F [wrong] F [wrong] - [ok   ] | - [ok   ]  F [wrong]
     10   3 | F [wrong]   F [wrong] F [wrong] - [ok   ] | F [wrong]  F [wrong]
     11   0 | F [wrong]   F [wrong] - [ok   ] - [ok   ] | - [fail ]  F [wrong]
     12  10 | F [wrong]   F [wrong] - [ok   ] - [ok   ] | - [ok   ]  F [wrong]
     13   2 | - [ok   ]   - [ok   ] - [ok   ] - [ok   ] | - [fail ]  - [fail ]
     14   6 | - [ok   ]   - [ok   ] - [ok   ] - [ok   ] | - [fail ]  - [fail ]
     15   7 | F [wrong]   F [wrong] - [ok   ] - [ok   ] | - [ok   ]  F [wrong]
     16   4 | F [wrong]   F [wrong] F [wrong] - [ok   ] | - [ok   ]  F [wrong]
     17   4 | - [ok   ]   - [ok   ] - [ok   ] - [ok   ] | - [fail ]  - [fail ]
     18   8 | - [ok   ]   - [ok   ] - [ok   ] - [ok   ] | - [ok   ]  - [ok   ]
     19   1 | F [ok   ]   F [ok   ] - [ok   ] - [ok   ] | - [ok   ]  F [wrong]
     20  12 | - [ok   ]   - [ok   ] - [ok   ] - [ok   ] | - [fail ]  - [fail ]
     21   1 | F [wrong]   F [wrong] F [wrong] - [ok   ] | - [ok   ]  F [wrong]
     22   0 | - [ok   ]   - [ok   ] - [ok   ] - [ok   ] | - [fail ]  - [fail ]
     23  13 | - [ok   ]   - [ok   ] - [ok   ] - [ok   ] | - [ok   ]  - [ok   ]
     24  13 | - [ok   ]   - [ok   ] - [ok   ] - [ok   ] | - [ok   ]  - [ok   ]
     25  13 | - [ok   ]   - [ok   ] - [ok   ] - [ok   ] | - [ok   ]  - [ok   ]
     26  13 | - [ok   ]   - [ok   ] - [ok   ] - [ok   ] | - [ok   ]  - [ok   ]
     27   2 | - [ok   ]   - [ok   ] - [ok   ] - [ok   ] | - [fail ]  - [fail ]
     28   5 | - [ok   ]   - [ok   ] - [ok   ] - [ok   ] | - [fail ]  - [fail ]
     29   8 | - [ok   ]   - [ok   ] - [ok   ] - [ok   ] | - [fail ]  - [fail ]

(5) the registered predictions
  P1 x0 reproduces (success differs 0, at-the-face differs 0): in
  P2 +1.2 cm, 2x keys: at the face 0 (predicted 0-3): in; success 30/30 (predicted >= 26): in; 1.5x keys success 30/30 (predicted >= 28): in, at the face 0 (predicted 0): in
  P3 D2 -1.2 cm, 2x keys: at the face 16 (predicted >= 10; D2 before 1): in; success 5/30 (predicted <= 12; D2 before 19): in
  P4 +0.6 cm, 2x keys: at the face 8 (predicted 4-12): in
  criterion (+1.2 cm at the face <= 3 and D2 -1.2 cm at the face >= 10): confirmed: the height of the first command decides it
```

路径：行 `outputs/piano_edge_lift_20261202/{x0,xu,xh}/PianoPress_RDTX.jsonl`、`td/PianoPress_RDT.jsonl`；仿真日志在各自的 `logs/`；修正记录在各自的 `corr_PianoPress_*`。

## 意外

四个预测全部落在区间内（P1、P2 的四项、P3 的两项、P4），没有对不上的。没想到的有四点：

1. **压低 D2 后被挡住的 16 局，和 D2x 被挡住的 16 局是同一批**（2 倍琴键的第 0–6、8–12、15、16、19、21 局）。我只预测了"≥ 10 局"，没想到逐局重合。
2. **剂量关系很整齐**：抬高 0、0.6、1.2 cm，被挡住 16、8、0 局；抬高 0.6 cm 时解开的 8 局全在原来的 16 局里，没有新增。
3. **D2x 抬高 1.2 cm 后原地选站位钢琴 60 / 60**（2 倍琴键 30 / 30，1.5 倍 30 / 30）。预测是 2 倍琴键 ≥ 26。这个数是诊断，不进报告表格。
4. D2 压低 1.2 cm 后在 1.5 倍琴键上是 14 / 30，原样是 12 / 30：压低没有让 1.5 倍琴键变差。

## 结论与下一步

**结果落在判据的"证实"一侧**（xu 停在前端面 0 ≤ 3，td 16 ≥ 10；`eval.txt` 第 5 段末行）。

- **结论**：原地选站位、2 倍琴键上，第一下命令的高度决定指尖会不会被琴键前沿挡住。D2x 比 D2 多撞，是因为它第一下的命令低约 1.2 cm。
  - D2x 抬高 1.2 cm：被挡住 16 → 0（16 局全部解开，没有新增）；成功 15 → 30（第 2、3 段）。
  - D2 压低 1.2 cm：被挡住 1 → 16（新增 15 局）；成功 19 → 5（第 2、3 段）。
  - 抬高 0.6 cm：被挡住 8（第 2 段）。
  - 开关只动了第一下命令的 z：x0 和之前的 D2x 行逐局相同（第 1 段：成功、停住、阶段数都差 0，tip_miss 最大差 0.00 cm）。
- **这说明什么**：D2x 的钢琴失败不是它把手送偏了，而是测试里第一下伸手的路线在 2 倍琴键上净空不够；D2 靠自己偏高 1 cm 多的误差擦了过去。D2x 的命令没有错（没被挡住的局第一下指尖 z 偏差中位数 −0.06 cm）。
- **证据强度**：一个设置（原地选站位），2 倍琴键 30 局、1.5 倍 30 局，四组各跑一次，仿真是确定的（x0 逐局复现）；D2x 只有一个训练种子；这 60 局是已经看过的测试局。
- **其他可能的解释**：
  - "抬高之后成功变多是因为第二下的起点变了"——不影响主结论：主指标是第一下结束时是否停在前端面，和第二下无关。
  - 走过去和原地对齐两种设置没有做干预。只读诊断里原地对齐的局面不一样（D2 擦到琴键很多但 D2x 也过去了），所以"高度决定"这句话只对原地选站位成立，走过去是外推。
  - 没有单独动 x、y。抬高 z 就全部解开、压低 z 就复现同一批局，说明 z 足够解释；x、y 有没有额外的小作用没有测。
- **四类陷阱**：
  - benchmark 选择：用的是登记过的整套 60 局，没有挑局；2 倍琴键是预先写明的主指标人群。
  - 数据泄漏：不涉及训练。
  - 指标误用："停在前端面"的定义是上一轮只读诊断里定的，这次原样使用，在看这次结果之前就写进了条目和 `pel_eval.py`。
  - 事后挑选：四组全部报告，没有重跑。测试局是看过的，所以 xu 的 60 / 60 不能当成 D2x 的成绩。
- **下一步**：实验 2（`piano_route_20261202`）——改第一下伸手的路线让它越过琴键前沿，在开发局上按事先写好的规则选，直接发命令和自身模型用同一个改法，再重测钢琴。按这次的结果，路线要让指尖过前沿时至少多出 1.2 cm 的高度。

## 独立复核

2026-12-02，独立 agent（只读，自己写代码从原始行重算）。完整报告：`outputs/piano_edge_lift_20261202/review.md`。它交回的摘要（原样）：

> Verdict: 支持, for the claim as scoped. On the 2x keys, with D2x and D2 on these 30 episodes, the height of the first reach's command decides whether the tip is stopped at the keys' front face. Two sentences go beyond the evidence (below).
>
> Recomputation from raw rows (no simulator):
> - Every number in eval.txt reproduces, including the pair tables and the success and wrong-key counts. On 2x keys, at the face: x0 16, xh 8, xu 0, D2 earlier 1, td 16.
> - P1 holds: x0 vs the earlier D2x rows is bit-identical (tip_miss diff 0). The frozen-copy md5 check passes.
> - The switch did only what it says. goal_w, cmd_w, p_cmd, pred_htip and u are identical between arms (max diff 0.0). u is recorded before the shift, so u z cannot show +1.2 in the rows. The shift shows in pre_cmd_dz and in the landing: free-to-free episodes moved +1.26 / +0.63 / -1.25 cm in z, with x/y changes of at most 0.3 cm.
> - The 16 faced episodes under td are exactly x0's 16, and xh's 8 are a subset of them. The dose response is 16 / 8 / 0.
> - The face metric is insensitive: counts are unchanged for thresholds y 1.5 or 3 cm and z 0.5, 1 or 2 cm.
>
> Pitfalls:
> - Benchmark choice: no selection; all 60 episodes were run in every arm (xh 2x only, as announced). Nothing shows on 1.5x keys: face is 0 in every arm.
> - Leakage: none found. These are test episodes already seen, so this is a mechanism test, not generalisation. The prereg already says to keep xu successes out of tables.
> - Metric: the face definition is unchanged from the earlier analysis. I cannot verify that the prereg was written before the run. The notebook entry was edited after the run (md5 0b0afed2 at start, 648c6f20 now), it is not in git, and the prereg.md I was given is an extract written at 02:45.
> - Post-hoc selection: all four arms were reported, including td success of 5/30.
>
> Beyond the evidence:
> 1. "Because its command is 1.2 cm lower" as a full account. td keeps about 0.5 cm of x/y difference from D2x, and no x/y control was run.
> 2. Any extension to 1.5x keys or other tasks.
>
> Experiments that could still overturn it:
> - The deciding variable may be path clearance, not command z. In x0, command z barely separates faced from free episodes (0.8211 vs 0.8182 m, faced even higher). Test it with per-episode fixed tip height or a changed path or start posture.
> - D2x with only the x/y shifted to D2's.
> - Lower the key height by 1.2 cm and keep the original command.
> - Fresh unseen 2x episodes.
> - Intermediate doses of 0.3 and 0.9 cm.

### 复核后的修正（2026-12-02 02:50 UTC）

1. **结论的范围写窄**：成立的是"原地选站位、2 倍琴键、这 30 局上，同一局里把第一下命令抬高或压低 1.2 cm，就决定指尖会不会被琴键前沿挡住"。不同局之间谁被挡，取决于那一局伸手路线在前沿处的净空（出手位置、抬得陡不陡），不是命令 z 的绝对值——复核指出 x0 里被挡和没被挡的局命令 z 几乎一样（0.8211 对 0.8182 m）。命令 z 是我们改变净空的手段。
2. **"D2x 比 D2 多撞是因为命令低约 1.2 cm"不能当成完整解释**：D2 压低后和 D2x 之间还有约 0.5 cm 的 x、y 差，没有做 x、y 的对照。能说的是：只动 z 就足以把 D2x 全部解开，也足以让 D2 在同一批局被挡住。
3. **不外推**到 1.5 倍琴键、走过去和原地对齐设置、别的任务。
4. **预注册的时间证据**：这台机器上笔记本的钩子没有记这次启动（`launches.jsonl` 最后一条是 11-27，`.locks/` 里没有这个 id），条目也没有进 git。能核对的证据是：启动前拷的副本 `outputs/piano_edge_lift_20261202/prereg/entry_at_launch.md`（修改时间 02:30:58 UTC，md5 0b0afed2）和驱动脚本启动时写进 `run.log` 的条目 md5（02:31:07 UTC，0b0afed2）一致。"假设 / 预测 / 判据"三节在启动后没有改过。
5. 复核提的推翻实验里，"换一条路线"就是实验 2 要做的；其余（只动 x、y，把琴键降低 1.2 cm，没见过的新局，0.3 / 0.9 cm 剂量）没有做，记在这里。
