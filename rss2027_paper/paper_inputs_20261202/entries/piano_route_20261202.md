# piano_route_20261202：改钢琴第一下伸手的路线让指尖越过琴键前沿，开发局上选，再重测钢琴

> 预注册（2026-12-02 写，正式运行之前）。

- 日期：2026-12-02
- 机器 / GPU：vastgpu，GPU 1；同时 3 个仿真进程（本机还有 SONIC 备份采集的 12 个进程，合计 15 个）
- 代码版本：分支 selfwm 工作树（未提交）。
  - 新开关，都默认关：`simple_bench.py` 的 `TG_PRESS_FRONT`（按压任务也先走"前方路点"，沿用 `SB_FRONT_OUT` / `SB_FRONT_UP`）和上一个实验的 `TG_PRE_CMD_DZ`，md5 254b1529；`tg_scene.py` 的 `TG_KEY_PRE`（按之前指尖在键面上方的高度，默认 0.05 m），md5 7c80a8bf；`tg_one.sh` 第 13 个参数接受 `TG_` 和 `SB_FRONT_` 开头的开关，md5 77e92a19。
  - 新脚本 `scripts/experiments/piano_route_20261202/`：`pr_run.sh`（9d1a0d7c）、`pr_one.sh`（c617f3e4）、`pr_select.py`（f37f32e9）、`pr_eval.py`（81b5c02b）。
  - 正式运行从冻结副本 `outputs/piano_route_20261202/asrun` 跑。
  - 冒烟（不算结果）：开发局 2 倍琴键第 0 局，F05 + D2x 和 H(8 cm) + 直接发命令各跑 1 局，两个开关都按设计生效。
- 模型：D2x、D2，修指尖（规则 R，`--correct-point tip`）；直接发命令不用模型。
- 设置：PianoPress，ScaleBFM，走过去（站位 0.25 / −0.05）和原地选站位（0.36 / −0.11，起点抖动）两种；开发集 30 局（0–14 是 1.5 倍琴键，15–29 是 2 倍），测试集 60 局。
- 关联：`piano_edge_lift_20261202`（B77：同一局里第一下命令高 1.2 cm 就不被琴键前沿挡住）；`selfmodel_dex1data_20261201` 的只读诊断（B76）；用户 12-02："先做 1，再做 2"。

## 假设

钢琴测试里第一下伸手是从垂着的手斜着抬到键面上方 5 cm，在 2 倍琴键上过前沿时净空不够。换一条过前沿时更高的路线（把悬停点抬高，或者先到琴前上方再平着伸进去），被挡住的局就没有了；D2x 在钢琴上的成功数会升到接近它没被挡住时的水平（原地选站位 2 倍琴键没被挡住的局 14 / 14，1.5 倍 30 / 30）。

为什么认为成立：上一个实验里只把第一下命令抬高 1.2 cm，原地选站位 2 倍琴键被挡住的局就从 16 降到 0，成功 15 → 30。

为什么可能不成立：
- 新路线会改变第二下（往下按）的长度或起点，自身模型在这种伸手上的精度可能变差；
- 走过去的设置没有做过干预，那里 1.5 倍琴键还有 5 个不是被挡住的失败；
- "前方路点"那一下是不修正直接发的，手可能离身体太近、到位差。

## 路线候选和选择规则（看开发局之前写死）

候选（两组方法用同一条路线）：
- **B0**：原来的路线（参照，不参选）。
- **H7 / H9**：悬停点从键面上方 5 cm 抬到 7 / 9 cm（第二下相应变长）。
- **F02 / F05 / F10**：先伸到一个"前方路点"——手在悬停位置往身体这边退 7 / 10 / 15 cm（让手在琴键前沿外 2 / 5 / 10 cm）、高 2 cm，这一下两组都不修正；再伸到原来的悬停点。F10 是书架任务一直在用的设置。

开发局的筛选只跑 2 倍琴键的 15 局（被挡住几乎只发生在 2 倍琴键上）：6 条路线 × 2 组（直接发命令、D2x）× 2 种设置。

"被挡住"的判法和前两轮一样：第一下到悬停点的那次伸手结束时，指尖离琴键前端不到 1.5 cm 且高出键面不到 1 cm。

规则：
1. 每条候选路线数被挡住的局数（2 组 × 2 种设置 × 15 局 = 60 局次）。被挡住 > 2，或"丢失"（没有悬停读数或摔倒）> 1 的路线淘汰。
2. 剩下的按"被挡住的局数少的在前，相同时按 H7、H9、F02、F05、F10 的顺序（改动小的在前）"排队。
3. 按顺序过关卡：在 1.5 倍琴键的 15 个开发局上，每组、每种设置的成功数不能比 B0 少 2 局以上；该路线全部 120 个开发局次里丢失 ≤ 1。第一条过关的就是选中的路线。
4. 没有路线过关：停下报告，不跑测试。

选择不看 D2x 相对直接发命令的优势，也不看 D2x 的成功数（关卡 3 只防止把原来没问题的 1.5 倍琴键弄坏）。

## 预测（启动前写，首次启动后锁定）

开发局（2 倍琴键 15 局）：
- **PD1**：B0 下 D2x 被挡住：原地选站位 5–11 局，走过去 3–9 局（测试集上是 16 / 30 和 12 / 30）。
- **PD2**：至少有一条候选路线被挡住 ≤ 2（60 局次里）。F05、F10 各 0–1；H9 0–2；H7 0–6；F02 0–3。
- **PD3**：选中的路线最可能是 H9（我估 45%），其次 F02（25%）、H7（20%）。

测试集（选中的路线，60 局）：
- **PT1**：原地选站位 D2x：2 倍琴键被挡住 ≤ 2（原路线 16）；成功 ≥ 54 / 60（原路线 45）。
- **PT2**：走过去 D2x：2 倍琴键被挡住 ≤ 3（原路线 12）；成功 ≥ 50 / 60（原路线 44）。
- **PT3**：直接发命令：原地选站位 0–6（原路线 5，那 5 局全是手停在琴键前端后碰巧按对的）；走过去 0–4（原路线 0）。
- **PT4**：D2：原地选站位 25–40（原路线 31）；走过去 36–50（原路线 42）。
- **PT5**：D2x 对直接发命令逐局比较，两种设置 p 都 < 0.001；D2x − D2：原地选站位 ≥ +12，走过去 ≥ +2。
- 理由：没被挡住时 D2x 在原地选站位几乎全成；走过去还有别的失败（原路线 1.5 倍琴键 27 局里失败 5 局）。D2 的失败主要是按得不够深，路线改了也还在。

## 判据（什么结果会让我放弃或修改假设）

- **路线修好了**：D2x 在两种设置下 2 倍琴键被挡住都 ≤ 3，且成功都 ≥ 50。下一步：把结果报给用户，由用户决定报告里钢琴一行是否改用新路线的数（直接发命令和自身模型都用新路线的；SONIC 一列仍是原路线，要写明）。
- **还有被挡住的**（某个设置 > 3）：路线没修好。只读查剩下的局卡在哪，报告，不改报告。
- **不挡了但成功 < 50**：碰撞不是唯一的限制。逐局列出失败类型，报告。
- **直接发命令比原路线多 5 局以上**：路线对直接发命令也有帮助，照实报告；比较仍是同路线下的逐局配对。
- 开发局阶段没有路线过关：假设"换路线能解决"不成立，停下报告。
- 测试只跑一次，三组（直接发命令、D2x、D2）两种设置全部报告。测试集是已经看过的那 60 局，这一点写进任何用到这些数的地方。

## 预测修订

- 2026-12-02 03:12 UTC（开发局阶段结束之后、测试启动之前）：选中的路线是 H7（悬停点抬到键面上方 7 cm）。测试集的预测 PT1–PT5 不改。开发局上 H7 的 D2x：原地选站位 30 / 30，走过去 27 / 30，和登记的预测（≥ 54 / 60、≥ 50 / 60）不矛盾。

## 结果（贴原始输出，不转述）

### 开发局阶段（02:50–03:11 UTC）

启动：`setsid nohup bash scripts/experiments/piano_route_20261202/pr_run.sh dev ...`（第一行 `# notebook: piano_route_20261202`）。启动前的条目副本 `outputs/piano_route_20261202/prereg/entry_at_launch.md`（md5 f58f9281），和 `run.log` 第一行一致。

`logs/run.log`（开头和选择的几行；24 + 8 组运行全部 exit 0）：

```
2026-12-02T02:49:59Z start dev; entry md5 f58f9281
2026-12-02T02:50:00Z frozen copy: 1749 files, md5 b4147f95
...
2026-12-02T03:05:37Z ranked: H7 H9 F02 F05 F10 
2026-12-02T03:11:03Z guard H7: pass -> chosen
2026-12-02T03:11:03Z dev DONE
```

`select_rank.txt`（2 倍琴键 15 个开发局；A = 直接发命令，RDTX = D2x）：

```
dev episodes with the 2x keys (15), per route: arms A (direct) and RDTX (D2x), settings stance and walk
  B0  stops 14/60, lost 0 | stance A   : stops  4, success  0, lost 0, touched a key  9, tip miss median 4.88 cm | stance RDTX: stops  4, success 11, lost 0, touched a key 11, tip miss median 0.65 cm | walk A   : stops  1, success  0, lost 0, touched a key  1, tip miss median 5.98 cm | walk RDTX: stops  5, success 11, lost 0, touched a key  7, tip miss median 1.97 cm
  H7  stops  0/60, lost 0 | stance A   : stops  0, success  0, lost 0, touched a key  8, tip miss median 5.07 cm | stance RDTX: stops  0, success 15, lost 0, touched a key  8, tip miss median 0.55 cm | walk A   : stops  0, success  0, lost 0, touched a key  1, tip miss median 6.32 cm | walk RDTX: stops  0, success 15, lost 0, touched a key  3, tip miss median 1.53 cm
  H9  stops  0/60, lost 0 | stance A   : stops  0, success  0, lost 0, touched a key  8, tip miss median 5.50 cm | stance RDTX: stops  0, success 15, lost 0, touched a key  7, tip miss median 0.90 cm | walk A   : stops  0, success  0, lost 0, touched a key  0, tip miss median 6.43 cm | walk RDTX: stops  0, success 14, lost 0, touched a key  2, tip miss median 1.62 cm
  F02 stops  0/60, lost 0 | stance A   : stops  0, success  0, lost 0, touched a key  0, tip miss median 4.63 cm | stance RDTX: stops  0, success 15, lost 0, touched a key  0, tip miss median 1.00 cm | walk A   : stops  0, success  3, lost 0, touched a key  0, tip miss median 5.32 cm | walk RDTX: stops  0, success 15, lost 0, touched a key  0, tip miss median 1.68 cm
  F05 stops  0/60, lost 0 | stance A   : stops  0, success  0, lost 0, touched a key  0, tip miss median 4.80 cm | stance RDTX: stops  0, success 15, lost 0, touched a key  0, tip miss median 1.22 cm | walk A   : stops  0, success  2, lost 0, touched a key  0, tip miss median 5.95 cm | walk RDTX: stops  0, success 15, lost 0, touched a key  0, tip miss median 2.12 cm
  F10 stops  0/60, lost 0 | stance A   : stops  0, success  0, lost 0, touched a key  0, tip miss median 4.73 cm | stance RDTX: stops  0, success 15, lost 0, touched a key  0, tip miss median 1.36 cm | walk A   : stops  0, success  2, lost 0, touched a key  1, tip miss median 6.08 cm | walk RDTX: stops  0, success 14, lost 0, touched a key  1, tip miss median 2.17 cm
ranked (stops <= 2, lost <= 1; by stops, then H7 H9 F02 F05 F10): H7 H9 F02 F05 F10
```

`select_guard_H7.txt`（1.5 倍琴键 15 个开发局）：

```
guard of H7: dev episodes with the 1.5x keys (15)
  B0  stops  1/60, lost 0 | stance A   : stops  0, success  0, lost 0, touched a key  7, tip miss median 4.88 cm | stance RDTX: stops  0, success 15, lost 0, touched a key  9, tip miss median 0.66 cm | walk A   : stops  0, success  0, lost 0, touched a key  1, tip miss median 5.75 cm | walk RDTX: stops  1, success 12, lost 0, touched a key  2, tip miss median 1.32 cm
  H7  stops  0/60, lost 0 | stance A   : stops  0, success  0, lost 0, touched a key  4, tip miss median 5.30 cm | stance RDTX: stops  0, success 15, lost 0, touched a key  4, tip miss median 0.75 cm | walk A   : stops  0, success  0, lost 0, touched a key  0, tip miss median 5.99 cm | walk RDTX: stops  0, success 12, lost 0, touched a key  0, tip miss median 1.35 cm
  stance A: successes B0 0, H7 0 -> ok
  stance RDTX: successes B0 15, H7 15 -> ok
  walk A: successes B0 0, H7 0 -> ok
  walk RDTX: successes B0 12, H7 12 -> ok
  lost over the route's 120 dev runs: 0 -> ok
guard: pass
```

对照开发局的预测：
- PD1：B0 下 D2x 被挡住，原地选站位 4（预测 5–11，**出**，少 1 局）；走过去 5（预测 3–9，中）。
- PD2：五条候选路线被挡住都是 0（预测都中）。
- PD3：选中的是 H7（我估 20%；最看好的 H9 排第二）。五条并列 0 局，按登记的顺序取了改动最小的。

### 测试阶段

启动（03:11:34 UTC，条目 md5 1dc3b617，启动前副本 `prereg/entry_before_test.md`）：`setsid nohup bash scripts/experiments/piano_route_20261202/pr_run.sh test ...`（第一行 `# notebook: piano_route_20261202`）。只跑了这一次。

`logs/run.log`（测试阶段）：

```
2026-12-02T03:11:34Z start test; entry md5 1dc3b617
2026-12-02T03:16:08Z test H7 stance A [TG_KEY_PRE=0.07] exit 0 rows 60
2026-12-02T03:18:38Z test H7 stance RDTX [TG_KEY_PRE=0.07] exit 0 rows 60
2026-12-02T03:18:51Z test H7 stance RDT [TG_KEY_PRE=0.07] exit 0 rows 60
2026-12-02T03:21:41Z test H7 walk A [TG_KEY_PRE=0.07] exit 0 rows 60
2026-12-02T03:26:41Z test H7 walk RDTX [TG_KEY_PRE=0.07] exit 0 rows 60
2026-12-02T03:27:10Z test H7 walk RDT [TG_KEY_PRE=0.07] exit 0 rows 60
2026-12-02T03:27:10Z test DONE
```

`python3 scripts/experiments/piano_route_20261202/pr_eval.py outputs/piano_route_20261202` 的输出（`eval.txt` 全文；direct = 直接发命令，old = 原路线的行，new = H7）：

```
chosen route: H7

== stance: PianoPress, 60 test episodes; old route -> new route
  direct | old: success  5/60 (2x keys  5/30, 1.5x  0/30), stops 2x 10 1.5x 0, wrong key  5, fell 0, pregrasp tip z - aim median +2.19 cm | new: success  0/60 (2x keys  0/30, 1.5x  0/30), stops 2x  0 1.5x 0, wrong key  0, fell 0, pregrasp tip z - aim median +2.17 cm
  D2x    | old: success 45/60 (2x keys 15/30, 1.5x 30/30), stops 2x 16 1.5x 0, wrong key 15, fell 0, pregrasp tip z - aim median -0.20 cm | new: success 60/60 (2x keys 30/30, 1.5x 30/30), stops 2x  0 1.5x 0, wrong key  0, fell 0, pregrasp tip z - aim median -0.20 cm
  D2     | old: success 31/60 (2x keys 19/30, 1.5x 12/30), stops 2x  1 1.5x 0, wrong key  1, fell 0, pregrasp tip z - aim median +1.01 cm | new: success 32/60 (2x keys 18/30, 1.5x 14/30), stops 2x  0 1.5x 0, wrong key  0, fell 0, pregrasp tip z - aim median +1.08 cm
  D2x new vs direct new: first only : second only = 60:0 (diff +60, p 1.735e-18, n 60)
  D2x new vs D2 new: first only : second only = 28:0 (diff +28, p 7.451e-09, n 60)
  D2x new vs D2x old: first only : second only = 15:0 (diff +15, p 6.104e-05, n 60)
  direct new vs direct old: first only : second only = 0:5 (diff -5, p 0.0625, n 60)
  D2 new vs D2 old: first only : second only = 2:1 (diff +1, p 1, n 60)

== walk: PianoPress, 60 test episodes; old route -> new route
  direct | old: success  0/60 (2x keys  0/30, 1.5x  0/30), stops 2x  1 1.5x 0, wrong key  8, fell 0, pregrasp tip z - aim median +2.30 cm | new: success  0/60 (2x keys  0/30, 1.5x  0/30), stops 2x  0 1.5x 0, wrong key  7, fell 0, pregrasp tip z - aim median +2.34 cm
  D2x    | old: success 44/60 (2x keys 21/30, 1.5x 23/30), stops 2x 12 1.5x 3, wrong key 15, fell 0, pregrasp tip z - aim median +0.26 cm | new: success 56/60 (2x keys 30/30, 1.5x 26/30), stops 2x  0 1.5x 0, wrong key  3, fell 0, pregrasp tip z - aim median +0.17 cm
  D2     | old: success 42/60 (2x keys 22/30, 1.5x 20/30), stops 2x  5 1.5x 0, wrong key  2, fell 0, pregrasp tip z - aim median +1.57 cm | new: success 46/60 (2x keys 26/30, 1.5x 20/30), stops 2x  0 1.5x 0, wrong key  0, fell 0, pregrasp tip z - aim median +1.57 cm
  D2x new vs direct new: first only : second only = 56:0 (diff +56, p 2.776e-17, n 60)
  D2x new vs D2 new: first only : second only = 13:3 (diff +10, p 0.02127, n 60)
  D2x new vs D2x old: first only : second only = 12:0 (diff +12, p 0.0004883, n 60)
  direct new vs direct old: first only : second only = 0:0 (diff +0, p 1, n 60)
  D2 new vs D2 old: first only : second only = 4:0 (diff +4, p 0.125, n 60)

== the registered predictions
  PT1 stance D2x: stops (2x keys) 0 (predicted <= 2): in; success 60/60 (predicted >= 54): in
  PT2 walk D2x: stops (2x keys) 0 (predicted <= 3): in; success 56/60 (predicted >= 50): in
  PT3 direct: stance 0/60 (predicted 0-6): in; walk 0/60 (predicted 0-4): in
  PT4 D2: stance 32/60 (predicted 25-40): in; walk 46/60 (predicted 36-50): in
  PT5 D2x vs direct p: stance 1.73e-18, walk 2.78e-17 (predicted both < 0.001): in; D2x - D2: stance +28 (predicted >= +12): in, walk +10 (predicted >= +2): in
  criterion (D2x: stops <= 3 and success >= 50 in both settings): met
```

新路线下 D2x 剩下的失败（从 `test/H7_walk_RDTX/PianoPress_RDTX.jsonl` 读出；原地选站位没有失败）：

```
== walk D2x failures on the new route:
  level 0 index 4 target 10 pressed [] wrong None target frac 0.00 | pregrasp tip miss [-1.67, -0.25, 1.32] | entry tip miss [-1.88, -1.54, 2.68] lat 2.43 depth -2.68 | D2 same ep ok: False
  level 0 index 5 target 2 pressed [1, 2] wrong 1 target frac 1.03 | pregrasp tip miss [2.81, 2.39, 0.02] | entry tip miss [2.38, 0.49, 1.22] lat 2.43 depth -1.22 | D2 same ep ok: True
  level 0 index 6 target 13 pressed [12, 13] wrong 12 target frac 1.02 | pregrasp tip miss [2.93, 2.55, -0.09] | entry tip miss [2.44, 0.64, 1.2] lat 2.53 depth -1.2 | D2 same ep ok: True
  level 0 index 10 target 6 pressed [6, 7] wrong 7 target frac 1.09 | pregrasp tip miss [-1.22, 0.28, -0.37] | entry tip miss [-0.98, 0.53, 1.1] lat 1.11 depth -1.1 | D2 same ep ok: True
  D2 failures by kind (new route): {'shallow': 13, 'none': 1}
  D2x entry: tip sideways miss median 0.94 cm, p90 1.84; depth median -1.39
== stance D2x failures on the new route:
  D2 failures by kind (new route): {'shallow': 28}
  D2x entry: tip sideways miss median 0.67 cm, p90 1.21; depth median -1.51
```

路径：行 `outputs/piano_route_20261202/test/H7_<设置>_<组>/PianoPress_<组>.jsonl`，仿真日志和修正记录在各自目录里；开发局的行在 `dev2x/`、`dev15/`。

## 意外

测试集的五条预测（11 个数）全部落在区间内；开发局的 PD1 有一项出了区间（B0 下 D2x 原地选站位被挡住 4 局，预测 5–11），PD3 选中的路线不是我最看好的那条。没想到的：

1. **原地选站位 D2x 60 / 60**。预测是 ≥ 54。上一个实验里抬高 1.2 cm 也是 60 / 60，两种改法结果一样。
2. **五条候选路线在开发局上全部是 0 局被挡住**，连只抬高 2 cm 的 H7 也是。我以为 H7 会剩几局（预测 0–6）。
3. **直接发命令在原地选站位从 5 降到 0**。预测里写了可能（那 5 局是手停在琴键前端后碰巧按对的），但全部消失还是比我想的干净：新路线下直接发命令没有一局被挡住，也没有一局按对。
4. **D2 基本没变**（31 → 32，42 → 46）：它的失败是按得不够深（新路线下原地 28 局、走过去 13 局"浅"），和路线无关。
5. **走过去 D2x 剩下的 4 个失败全在 1.5 倍琴键**：3 局把目标键和旁边的键一起按下去了（指尖横向偏 1.1–2.5 cm，1.5 倍琴键的键距是 3.5 cm），1 局没按到。这是普通的精度失败，不是碰撞。

## 结论与下一步

**结果落在判据的"路线修好了"一侧**（D2x 两种设置下 2 倍琴键被挡住都是 0，成功 60 和 56，都 ≥ 50；`eval.txt` 末行）。

- **新路线下被琴键前沿挡住的局没有了**：三组、两种设置、1.5 倍和 2 倍琴键，全部是 0（`eval.txt` 各行的 stops）。原路线下是：原地选站位 直接发命令 10、D2x 16、D2 1；走过去 1、15、5。
- **新路线下的钢琴成功数**（60 局）：原地选站位 直接发命令 0、D2x 60、D2 32；走过去 0、56、46。D2x 对直接发命令 60 : 0 和 56 : 0；D2x 对 D2 28 : 0（p 7.5e-09）和 13 : 3（p 0.021）。
- **之前 D2x 钢琴的 45 和 44 是被路线上的碰撞压低的**：同一批局换路线后 +15（15 : 0）和 +12（12 : 0），而 D2 只变了 +1 和 +4。
- **路线是怎么选的**：开发局上五条候选都是 0 局被挡住，按事先写好的顺序取了改动最小的 H7（悬停点 5 → 7 cm），没有看 D2x 的成功数。测试只跑了一次，三组都报告。
- **证据强度**：每格 60 局，各跑一次，仿真确定；D2x 一个训练种子；这 60 个测试局之前已经在原路线下看过三次（D2、D2x、上一个干预实验），路线又是因为看到这些局上的失败才改的——所以新路线下的数不是"没见过的测试"，这一点要和数字一起写。
- **其他可能的解释**：
  - "新路线让任务对自身模型更容易"：按键的起点高了 2 cm，成功规则没变。直接发命令并没有因此变好（0 和 0），D2 也基本没变，所以不是任务整体变容易了；但 D2x 的 +15 / +12 里有没有一部分来自"第二下更长"而不是"不撞了"，分不开——上一个实验里不改路线、只抬第一下命令也得到 60 / 60，说明至少原地选站位的提升可以完全由"不撞"解释。
  - 走过去设置没有做过单变量干预，那里的 +12 归因于"不撞"是按被挡住的局数（15 → 0）推的。
- **四类陷阱**：
  - benchmark 选择：没有换局，60 局全跑；但测试流程（路线）是看过这些局之后改的，见上。
  - 数据泄漏：路线在开发局上选；模型没有重训。
  - 指标误用：成功规则（`success_45`）和"被挡住"的定义都没有改。
  - 事后挑选：规则先写、路线按规则选、测试一次、三组全报；被淘汰的候选路线没有上测试集。
- **下一步（都等用户定）**：
  1. 报告里 ScaleBFM 的钢琴两格是否改用新路线的数（直接发命令 / 自身模型：走过去 0 / 56，原地选站位 0 / 60），并写明路线改过、测试局是看过的；SONIC 一列仍是原路线。
  2. SONIC 的钢琴要不要也在新路线下重测（保持两列同一流程）。
  3. 按钮和书架没有这个问题的证据，没有动。

## 独立复核

2026-12-02，独立 agent（只读，自己写代码从原始行重算）。完整报告：`outputs/piano_route_20261202/review.md`。它交回的摘要（原样）：

> Verdicts first.
>
> - C-a: 支持. This holds for the 60 test episodes, and "gone" means the registered stop. Stops are 0 in every arm, both settings and both key sizes. The tip ends the first reach at least 5.7 cm over the key top; the old route reached -1.6 cm. Hand-key contact in the first reach still occurs: 10 to 23 of 60 D2x rows, 5 to 17 for the other arms.
> - C-b: 支持 for the numbers. Every number in eval.txt, the sign tests and PT1 to PT5 reproduce exactly.
>   - "D2x is better than D2" is solid for stance (28:0).
>   - For walk it is weaker (13:3, p 0.021, uncorrected for the many tests).
>   - Direct 0/60 is a floor. It presses no key at all in 60/60 stance rows and 53/60 walk rows, so it carries no information.
> - C-c: 支持 for stance, 部分支持 for walk.
>   - Stance: all 15 failures were stops.
>   - Walk: 12 of the 16 failures were stops. The 4 left are lateral self-model errors of 2.4 to 2.9 cm (3 wrong key, 1 no press), so "not the self model's accuracy" is too strong there.
>
> Checks:
> - **Dev rule:** applied as registered. Five routes tie at 0 stops, and H7 wins only because it is first in the tie-break order, so the dev stage did not discriminate. The guard passes. The registered guess H9 was wrong.
> - **Pre-registration:** entry md5s match run.log, the edits between the two entries only add the dev result, PT1 to PT5 are untouched, and the frozen copy and script md5s check out.
> - **Route switch:** only the first command's z differs, by exactly +2.00 cm, on all 240 corrected rows. pre_dir goes 7.3/8.0 to 9.3/10.0. The same 60 (level, index) keys are in every arm, and the start state (stand, side_off, belief pose, S0) is identical. D2x outcomes in episodes that were not stops before stayed the same in 44/44 stance and 44/45 walk. No B0 re-run exists on the test episodes, so there is no direct drift control.
>
> Pitfalls:
> - **Leakage:** the 60 test episodes found the problem. The earlier +1.2 cm lift experiment already gave D2x 30/30 on 2x keys and 30/30 on 1.5x keys on these stance episodes, so the new stance 60/60 replicates a known result. Only walk is new. These numbers are a mechanism check, not generalisation.
> - **Metric:** unchanged since the pre-registration.
> - **Selection:** no test data was used, and all arms are reported. Dev ran only the direct and D2x arms, and the candidates were built to fix D2x's stops.
> - **Route favours D2x:** it removes a handicap D2x had. D2x gains 15 and 12 presses, D2 gains 1 and 4. D2 never got a route of its own.
> - **Benchmark:** one task, one controller, 60 episodes.
>
> Experiments that could overturn the conclusions:
> - **E1:** 60 fresh episodes with B0 and H7 run together.
> - **E2:** tune a route for D2 on dev.
> - **E3:** an oracle-landing or lifted-old-route control for the walk failures.
> - **E4:** run H9 and F05 on the test rows to see whether the choice of H7 matters.

### 复核后的修正（2026-12-02 03:40 UTC）

1. **"被碰撞压低"这句对走过去写窄**：原地选站位的 15 个失败全是被挡住的局，这句成立。走过去的 16 个失败里 12 个是被挡住的；新路线下还剩 4 个，是自身模型的横向误差（复核量的是 2.4–2.9 cm；3 局连邻键一起按下，1 局没按到）。所以走过去应写成"主要被碰撞压低，另有 4 局是精度问题"。
2. **原地选站位的 60 / 60 不是新信息**：上一个实验（只抬第一下命令）已经在同一批局上得到 60 / 60。这次新的只有走过去的 56 / 60。
3. **这些数是"机制对上了"，不是"没见过的局上的成绩"**：问题就是在这 60 局上发现的，路线也是为它改的。任何用到这些数的地方都要带这句话。没有在测试局上同时重跑原路线，所以没有直接的漂移对照（复核查了：原来没被挡住的局，D2x 的结果 44 / 44 和 44 / 45 没变）。
4. **开发局没有起到区分作用**：五条候选并列 0 局，H7 是靠预先写的顺序选中的。换成 H9 或 F05 结果会不会不同，没有测。
5. **路线对 D2x 有利的地方要说清**：它去掉的是 D2x 独有的障碍（D2x +15 / +12，D2 +1 / +4）；开发局只跑了直接发命令和 D2x 两组，没有给 D2 单独调路线。
6. **直接发命令的 0 / 60 是地板**：原地 60 局、走过去 53 局它一个键都没按到，这一格不带信息量；D2x 对直接发命令的 p 值因此没有多少意义，有意义的比较是 D2x 对 D2。走过去的 13 : 3（p 0.021）没有做多重校正。
7. **"被挡住"为 0 不等于不碰琴键**：新路线下第一下伸手仍有 10–23 / 60 局手指擦到琴键，只是没有停住。
8. 复核提的推翻实验（新采 60 局同时跑两条路线；给 D2 单独调路线；走过去失败局的对照；H9、F05 上测试集）没有做，等用户决定。
