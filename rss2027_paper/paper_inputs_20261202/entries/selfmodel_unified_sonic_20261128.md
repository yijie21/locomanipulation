# selfmodel_unified_sonic_20261128：统一方案的 SONIC 版——自身模型 D_S 加按点云判断的绕行，加按数据停稳标准提速——对直接发命令

> 预注册（2026-11-28 写，开发局任何一组跑之前提交）。预测和判据写在开发局之前；开发局只用来跑通流程和做下面写明的核对，冻结时补"冻结"一节，测试局运行之前再单独提交一次。

- 用户 11-28："按推荐来，在这台机器上从 0 开始做，不要从另一台 mac 上拷贝了"——用和 ScaleBFM 相同的方法做 SONIC 版本。
- 机器 / GPU：vastgpu，只用 1 号卡；整机进程 ≤ 15（D_S 采集期间本条最多 3 个仿真进程）。
- 模型 D_S：`selfmodel_simplesonicdata_vastgpu_20261128`（这台机器从头采、从头训；那一条有自己的判据，SIMPLE val ≤ 4.5 cm 才进本条）。
- 关联：ScaleBFM 版 `selfmodel_unified_20261127`（第一轮）和 `selfmodel_unified_f1_20261128`（第二轮，F1 提速：官方时限 UF1 90 对 AF1 73，p 0.016；45 s 120 对 83）；SONIC 在 SIMPLE 上的自身模型 `selfmodel_simplesonicdata_20261126`（H20b：45 s A 30 → R_D 36 / 120，p 0.71；官方 24 → 20）。

## 假设

ScaleBFM 版那条事先定好、四个任务通用的规则，换成 SONIC 和它自己的原地模型 D_S，仍比直接发命令抓起更多：每下命令经 D_S 反解（R_D）；预抓取前用开局一眼的点云检查直线参考会不会撞，会撞且 cuRobo 规划得出路线就绕行（J_D），否则直线 R_D；伸手后按 D_S 数据的停稳规则等（F1）。

可能不成立的地方：
- SONIC 在 SIMPLE 上的失败多半在走路和转身（11-26：XMovePick 7 / 30、XMoveBendPick 4 / 30），伸手纠正管不到；
- SONIC 手臂约 160 ms 的延迟，跟着关节路线走（`--joint`）可能走不准；
- D_S 只采原地，任务局先走后伸；"走过路"这一项输入按 11-26 修订 2 的做法置 0（`REACHWM_WALKED0=1`，只在推理时，事先定好），其余由走路带来的状态差别没有处理。

## 做法

- 和 ScaleBFM 版逐项相同，只换：`--bench-set controller=sonic`，三个网络在 CPU（`REACH_SONIC_NETS=allcpu`，一个线程）；模型换 D_S，"走过路"输入置 0；规划器准备 MAIN 用 SONIC 重跑（`bench_via.sh <out> sonic none A`、`plan`）；提速只有 F1。
- 脚本：`scripts/experiments/selfmodel_unified_sonic_20261128/uns_run.sh`（由 `uni_run.sh` 改出，差别只有上面几项；`uni_block.py`、`uni_settle.py`、`scmp_route.py`、`plan2.py` 原样用）。代码改动：`reachwm_20261030/data.py` 加 `REACHWM_WALKED0` 开关（默认关，ScaleBFM 不受影响）；`scmp_correct.py` 的 MODEL_FDVEL 表加 D_S 的目录。
- 写这一版时的文件（未提交的工作区，md5 前 8 位）：data.py 1e94b431，scmp_correct.py d394dce1；uns_run.sh 5eed7a7c 随本次提交。冻结时全部进 CODE_MD5。
- F1（SONIC）：`--settle-v 0.05`——D_S 数据的停稳速度（5 cm/s，用户 11-26 批准的 SONIC 规则），连续 0.5 s，最多 3 s（uni_settle 的上限，比数据的 6 s 短，只会少等）；去掉固定的 1.0 s。
- 测试局：SIMPLE 四个抓取任务 levels 0–2 的 0–29 号（和 ScaleBFM 版同一批），sensor=rgbd，成功口径同 ScaleBFM 版。

| 组 | 预抓取 | 进入段 | 时序 |
|---|---|---|---|
| A | 直线，目标 | 目标 | 现在的 |
| AL | A，D_S 的反解照算只记录（dryR） | 同左 | 现在的 |
| RD | R_D（`--record-ref`） | R_D | 现在的 |
| U | 统一规则 | R_D | 现在的 |
| AF1 | 同 A | 同 A | F1 |
| UF1 | 统一规则 | R_D | F1 |

- 一致性：A 和 MAIN 的 A 逐局相同；AL 和 A 逐局相同；U 在直线走的局上和 RD 逐局相同。

## 开发局（D_S 训完以前和以后，测试局一局不跑）

- 局：TabletopGrasp 开发局 30–49（`simple_dev_vastgpu_20261127`），BendPick 30–49、XMovePick 30–39（`simple_dev2_vastgpu_20261128`），看过的外观、目标点云、抓取都是 ScaleBFM 版开发局建的（和控制器无关）。
- D_S 训完以前：SONIC 的规划器准备（A、plan，进 `<开发树>/bench/sonic`）；J（MAIN 的路线，关节参考，不用模型）在有路线的局上——看 SONIC 能不能跟着路线走，只描述。
- D_S 训完以后：`DEV=1 uns_run.sh all`。
- 核对（写在前面，照 ScaleBFM 版）：
  1. 一致性各项都过；不过就修代码。
  2. 没有障碍的任务上误判挡：XMovePick ≤ 2 / 10，BendPick ≤ 4 / 20。超过 → 测试前改挡路规则，作为修订单独登记、提交，再冻结；不超过 → 规则不改。
  3. TabletopGrasp 上判挡的局应当包含 A 失败的局 ≥ 80 %：只核对，不改阈值。
- 开发局上允许改的只有接口和 bug（像 ScaleBFM 版的 MODEL_FDVEL 和 LML_G1_BACKEND），阈值、档位、判据都不改；改了什么写进本条。

## 预测（开发局之前写，之后锁定）

SONIC，每格 45 s / 官方时限，一个任务 30 局。参考 11-26（H20b）：A 7 / 4 / 6 / 13（30），官方 7 / 4 / 0 / 13（24）；R_D 7 / 5 / 16 / 8（36），官方 20。

| 组 | XMovePick | XMoveBendPick | BendPick | TabletopGrasp | 合计 |
|---|---|---|---|---|---|
| A | 4–11 / 同 | 2–8 / 同 | 3–10 / 0 | 9–17 / 同 | 22–40 / 16–34 |
| RD | 4–11 / 同 | 2–9 / 同 | 10–22 / 0 | 5–15 / 同 | 26–50 / 14–32 |
| U | 4–11 / 同 | 2–9 / 同 | 10–22 / 0 | 12–26 / 6–20 | 32–62 / 14–40 |
| AF1 | 同 A ± 2 | 同 A ± 2 | 同 A ± 2 / 0–4 | 同 A ± 2 | A ± 4 |
| UF1 | 同 U ± 2 | 同 U ± 2 | 同 U ± 2 / 0–6 | 同 U ± 2 / 8–24 | U ± 4 / 16–44 |

- 几何检查：TabletopGrasp 判挡 20–30 局；其余三个任务 0–6 局。有路线的局里 J_D 规划成 ≥ 70 %。
- 主比较 UF1 − AF1（45 s）：+4 到 +24。成立的把握约 50 %：差别主要来自 BendPick（R_D）和 TabletopGrasp（路线），XMove 两个任务的失败多在走路，预计不变。

## 判据

1. 主判据（45 s，四个任务合计，按局配对）：UF1 − AF1 ≥ +8，并且精确 McNemar p < 0.05 → "SONIC 上统一方案胜过直接发命令"。+1 到 +7，或 p ≥ 0.05 → 没证明；≤ 0 → 有害，先查。
   - 为什么主判据用 45 s（ScaleBFM 第二轮用官方时限）：SONIC 在 BendPick 的官方 8 s 上两组都是 0（11-26），官方时限只剩三个任务能分出差别；在任何 SONIC 数据之前定下。
2. 官方时限：UF1 − AF1 同样的检验，只作第二个结论，不和主判据合并。
3. 描述：U − A、RD − A（45 s），每个任务的差；TabletopGrasp 判挡和路线；F1 的成功时刻中位数（AF1 对 A）。
4. 提速本身：AF1 的 45 s 成功比 A 少 2 局以上 → 提速判失败，主表改报 U 对 A（同样的检验），写明。
5. 一致性检查任何一项不过 → 先修代码，这次运行不报。
6. 闸门：`scmp_range.py` 每个任务在范围内的比例照报；某任务快时序下比现在时序低 10 个百分点以上，那个任务上的提高不记到 D_S 名下。

## 运行计划

1. （进行中）D_S 采集、训练（`selfmodel_simplesonicdata_vastgpu_20261128`）。
2. 开发局：SONIC 规划器准备和 J（不需要 D_S，采集期间 ≤ 3 个进程）。
3. D_S 过它自己的判据后：开发局 `DEV=1 uns_run.sh all`，做上面的核对。
4. 冻结代码到 `outputs/selfmodel_unified_sonic_20261128/asrun/repo`，补"冻结"一节，单独提交。
5. 测试局：从冻结副本跑 `bench_via.sh <bench_unified_sonic_20261128/sonic> sonic none A`、`plan`（MAIN），然后 `uns_run.sh all`；`scmp_range.py`；`uni_eval.py`；独立复核。

## 开发局

### 开发局：D_S 训完以前（2026-11-28 15:56–16:47 UTC，`uns_devprep.sh`，工作区代码，只描述）

- SONIC 的规划器准备进 `<开发树>/bench/sonic`（A、plan、J；J = MAIN 的路线、关节参考、不用模型）。
- 45 s / 官方：TabletopGrasp A 3 / 3（20 局），有路线 11 局（同 ScaleBFM 开发局的 11 局数）；这 11 局上 A 3 → J 6。BendPick A 3 / 0（ScaleBFM 开发局 11 / 0），没有路线。XMovePick A 1 / 1（ScaleBFM 10 / 10），有路线 1 局。
- 走到站位的误差大：TabletopGrasp 10–37 cm，XMovePick 约 (+15, −11) cm，BendPick 2–19 cm。XMovePick 预抓取误差 3–9 cm，进入段手掌 5–9 cm——失败在进入段的位置，属于 R_D 能纠正的那一类；TabletopGrasp 直线预抓取 10–41 cm 是被桌沿挡住，路线能管的那一类。
- 结论（只描述）：SONIC 能跟着关节路线走（11 局里 J 比 A 多成 3 局），"160 ms 延迟走不准路线"这条风险没有出现。


### 开发局：D_S 训完以后（2026-11-30 02:21–02:44 UTC，`uns_devcheck.sh` = `DEV=1 uns_run.sh all`，两棵开发树，输出 `<树>/uns_check/`）

- D_S：`selfmodel_simplesonicdata_vastgpu_20261128/train/models_D_s0/E3_ensemble_f1`（model.pt md5 ebbb4680…），SIMPLE val 3.487 cm，过了它自己的判据。FAST1 = `--settle-v 0.05`（登记的）。
- 45 s / 官方（开发局，只描述）：

| 任务 | A | AL | RD | U | AF1 | UF1 |
|---|---|---|---|---|---|---|
| TabletopGrasp（20） | 3 / 3 | 3 / 3 | 1 / 1 | 7 / 3 | 3 / 3 | 10 / 10 |
| BendPick（20） | 3 / 0 | 3 / 0 | 6 / 0 | 6 / 0 | 3 / 0 | 5 / 0 |
| XMovePick（10） | 1 / 1 | 1 / 1 | 3 / 3 | 3 / 3 | 2 / 2 | 2 / 2 |

- 核对 1（一致性）：三个任务都过——A 和 MAIN 的 A 逐局相同，AL 和 A 逐局相同，U 在直线走的局上和 RD 逐局相同（20 / 20、9 / 9、9 / 9）。
- 核对 2（没有障碍的任务上误判挡）：**没过**。按登记的规则（穿透 < 0）BendPick 判挡 14 / 20（上限 4），XMovePick 7 / 10（上限 2）；ScaleBFM 在同样的局上是 0 / 20、0 / 10。穿透只有 0.1–2.3 cm，部位是手掌、手指、腕（参考路线中段）：SONIC 站位偏 10–37 cm，直线参考从桌沿上方擦过。这些局里只有 1 局（XMovePick）走了路线，其余规划不出、退回直线 R_D，所以 U 在这两个任务上和 RD 相同。
- 核对 3（TabletopGrasp 判挡覆盖 A 的失败）：20 / 20 判挡，A 失败的 17 局全在里面。
- 开发局上 RD 在 TabletopGrasp 比 A 少（1 对 3），同 11-26（13 → 8）；U、UF1 的提高来自路线。

## 修订 1（2026-11-30，测试局之前写、单独提交；用户 11-30 同意："SONIC 按 2.5 cm 修订后上测试局"）

- 起因：开发局核对 2 没过（见上）。按登记："超过 → 测试前改挡路规则，作为修订单独登记、提交，再冻结"。
- 改动：判挡改成"任何一个球穿进体素超过 2.5 cm"（`uni_block.py --margin -0.025`，写在 `uns_run.sh` 的 block 一步里）。**这个数是看了开发局的穿透深度才定的**：没有障碍的两个任务上最深 2.3 cm。
- 开发局上按新规则重算（只用已有的 block 输出，没有重跑）：BendPick 2 / 20、XMovePick 0 / 10（都在上限内）；TabletopGrasp 16 / 20，A 失败 17 局里覆盖 15 局。
- ScaleBFM 版（`selfmodel_unified_20261127`、`_f1_`）的规则和结果不变，仍是"穿透 < 0"。两个控制器用了不同的阈值，报告时写明。
- 预测、判据不改。

## 冻结

- 2026-11-30，测试局（含 MAIN 的 A）一局都还没跑。
- 代码：`outputs/selfmodel_unified_sonic_20261128/asrun/repo`（scripts/、src/ 副本，其余为链接），CODE_MD5 md5 c3d06e981cdf0304b32ea9d5d76ea66f；含修订 1 的 `uns_run.sh`（--margin -0.025）、`data.py` 的 REACHWM_WALKED0 开关、`scmp_correct.py` 的 D_S 目录。和开发局检查跑的工作区代码相同（检查之后没有改过代码）。
- D_S model.pt md5 ebbb468048f0df6cc214c74e6dc0a55a；FAST1 `--settle-v 0.05`。
- 命令：`uns_test.sh`（md5 a55c6684）：MAIN（`bench_via.sh … sonic none A`、`plan`，四个任务 0–29）→ `uns_run.sh all`（10 路）→ `scmp_range.py`（RD、U、UF1）→ `uni_eval.py --fast 1`；然后独立复核。

## 结果（贴原始输出，不转述）

### 测试局（2026-11-30 03:04–04:12 UTC，`uns_test.sh`，冻结副本）

```
[2026-11-30T03:04:26Z] start
[2026-11-30T03:12:57Z] MAIN A exit 0
[2026-11-30T03:30:02Z] MAIN plan exit 0
[2026-11-30T04:11:13Z] uns_run exit 0
[2026-11-30T04:11:45Z] range exit 0
[2026-11-30T04:11:47Z] eval exit 0
[2026-11-30T04:11:47Z] done
```

`run/eval.txt`（`uni_eval.py --fast 1`，原文）：

```
(round 2: AF and UF below are the rows AF1 and UF1)
== 1. consistency
  A = prep A: 120 / 120 episodes the same
  AL = A: 120 / 120 episodes the same
  U = RD where U went straight: 101 / 101
  AF S0 = A S0: 120 / 120
  UF S0 = U S0: 120 / 120
== 2. the switch (uni_block.py)
  XMovePick     : blocked 0 []; U routed 0 []
  XMoveBendPick : blocked 0 []; U routed 0 []
  BendPick      : blocked 1 [29]; U routed 0 []
  TabletopGrasp : blocked 19 [3, 4, 5, 6, 7, 8, 13, 14, 15, 16, 17, 18, 20, 21, 22, 24, 25, 27, 28]; U routed 19 [3, 4, 5, 6, 7, 8, 13, 14, 15, 16, 17, 18, 20, 21, 22, 24, 25, 27, 28]
  TabletopGrasp: A fails (45 s) 18; blocked 19; both 12; A fails not blocked [0, 1, 10, 11, 12, 29]; blocked A succeeds [3, 5, 6, 7, 8, 13, 25]
  TabletopGrasp straight reference clearance to the voxels (cm): median -3.28, min -4.32, max -2.13
== 3. success per task (of 30)
  -- 45 s
  XMovePick     : A 7, AL 7, RD 4, U 4, AF 8, UF 2
  XMoveBendPick : A 4, AL 4, RD 5, U 5, AF 3, UF 6
  BendPick      : A 10, AL 10, RD 17, U 17, AF 9, UF 17
  TabletopGrasp : A 12, AL 12, RD 5, U 16, AF 10, UF 16
  all four      : A 33/120, AL 33/120, RD 31/120, U 42/120, AF 30/120, UF 41/120
  -- official
  XMovePick     : A 7, AL 7, RD 4, U 4, AF 8, UF 2
  XMoveBendPick : A 4, AL 4, RD 5, U 5, AF 3, UF 6
  BendPick      : A 0, AL 0, RD 0, U 0, AF 0, UF 0
  TabletopGrasp : A 12, AL 12, RD 5, U 8, AF 10, UF 11
  all four      : A 23/120, AL 23/120, RD 14/120, U 17/120, AF 21/120, UF 19/120
== 4. paired comparisons
  MAIN UF vs AF        45 s     all four: 41 / 120 vs 30 / 120 (+9.2 pp [-4.2, +21.7] by layout); layouts + 16 / - 10 of 40, sign test p 0.3269; episodes + 26 / - 15, McNemar p 0.1173
  MAIN UF vs AF        45 s     TabletopGrasp: 16 / 30 vs 10 / 30 (+20.0 pp [-10.0, +46.7] by layout); layouts + 5 / - 2 of 10, sign test p 0.4531; episodes + 10 / - 4, McNemar p 0.1796
  U vs A               45 s     all four: 42 / 120 vs 33 / 120 (+7.5 pp [-3.4, +18.3] by layout); layouts + 16 / - 9 of 40, sign test p 0.2295; episodes + 23 / - 14, McNemar p 0.1877
  U vs A               45 s     TabletopGrasp: 16 / 30 vs 12 / 30 (+13.3 pp [-13.3, +40.0] by layout); layouts + 4 / - 2 of 10, sign test p 0.6875; episodes + 9 / - 5, McNemar p 0.424
  AF vs A              45 s     all four: 30 / 120 vs 33 / 120 (-2.5 pp [-7.5, +1.7] by layout); layouts + 2 / - 4 of 40, sign test p 0.6875; episodes + 2 / - 5, McNemar p 0.4531
  AF vs A              45 s     TabletopGrasp: 10 / 30 vs 12 / 30 (-6.7 pp [-20.0, +0.0] by layout); layouts + 0 / - 1 of 10, sign test p 1; episodes + 0 / - 2, McNemar p 0.5
  RD vs A              45 s     all four: 31 / 120 vs 33 / 120 (-1.7 pp [-12.5, +8.3] by layout); layouts + 12 / - 12 of 40, sign test p 1; episodes + 16 / - 18, McNemar p 0.8642
  RD vs A              45 s     TabletopGrasp: 5 / 30 vs 12 / 30 (-23.3 pp [-40.0, -10.0] by layout); layouts + 0 / - 5 of 10, sign test p 0.0625; episodes + 2 / - 9, McNemar p 0.06543
  UF vs A (described)  45 s     all four: 41 / 120 vs 33 / 120 (+6.7 pp [-5.8, +19.2] by layout); layouts + 15 / - 10 of 40, sign test p 0.4244; episodes + 24 / - 16, McNemar p 0.2682
  UF vs A (described)  45 s     TabletopGrasp: 16 / 30 vs 12 / 30 (+13.3 pp [-13.3, +40.0] by layout); layouts + 4 / - 2 of 10, sign test p 0.6875; episodes + 9 / - 5, McNemar p 0.424
  MAIN UF vs AF        official all four: 19 / 120 vs 21 / 120 (-1.7 pp [-11.7, +8.3] by layout); layouts + 9 / - 10 of 40, sign test p 1; episodes + 13 / - 15, McNemar p 0.8506
  MAIN UF vs AF        official TabletopGrasp: 11 / 30 vs 10 / 30 (+3.3 pp [-20.0, +26.7] by layout); layouts + 4 / - 3 of 10, sign test p 1; episodes + 6 / - 5, McNemar p 1
  U vs A               official all four: 17 / 120 vs 23 / 120 (-5.0 pp [-15.0, +4.2] by layout); layouts + 9 / - 12 of 40, sign test p 0.6636; episodes + 11 / - 17, McNemar p 0.3449
  U vs A               official TabletopGrasp: 8 / 30 vs 12 / 30 (-13.3 pp [-36.7, +10.0] by layout); layouts + 2 / - 5 of 10, sign test p 0.4531; episodes + 4 / - 8, McNemar p 0.3877
  AF vs A              official all four: 21 / 120 vs 23 / 120 (-1.7 pp [-5.8, +1.7] by layout); layouts + 1 / - 2 of 40, sign test p 1; episodes + 1 / - 3, McNemar p 0.625
  AF vs A              official TabletopGrasp: 10 / 30 vs 12 / 30 (-6.7 pp [-20.0, +0.0] by layout); layouts + 0 / - 1 of 10, sign test p 1; episodes + 0 / - 2, McNemar p 0.5
  RD vs A              official all four: 14 / 120 vs 23 / 120 (-7.5 pp [-16.7, +0.8] by layout); layouts + 7 / - 12 of 40, sign test p 0.3593; episodes + 9 / - 18, McNemar p 0.1221
  RD vs A              official TabletopGrasp: 5 / 30 vs 12 / 30 (-23.3 pp [-40.0, -6.7] by layout); layouts + 0 / - 5 of 10, sign test p 0.0625; episodes + 2 / - 9, McNemar p 0.06543
  UF vs A (described)  official all four: 19 / 120 vs 23 / 120 (-3.3 pp [-14.2, +6.7] by layout); layouts + 10 / - 11 of 40, sign test p 1; episodes + 13 / - 17, McNemar p 0.5847
  UF vs A (described)  official TabletopGrasp: 11 / 30 vs 12 / 30 (-3.3 pp [-30.0, +23.3] by layout); layouts + 4 / - 4 of 10, sign test p 1; episodes + 6 / - 7, McNemar p 1
== 5. timing (s, successful episodes, 45 s)
  A   success time median: XMovePick 12.10 (n 7); XMoveBendPick 13.30 (n 4); BendPick 12.52 (n 10); TabletopGrasp 12.38 (n 12)
  AL  success time median: XMovePick 12.10 (n 7); XMoveBendPick 13.30 (n 4); BendPick 12.52 (n 10); TabletopGrasp 12.38 (n 12)
  RD  success time median: XMovePick 13.28 (n 4); XMoveBendPick 13.24 (n 5); BendPick 13.06 (n 17); TabletopGrasp 12.54 (n 5)
  U   success time median: XMovePick 13.28 (n 4); XMoveBendPick 13.24 (n 5); BendPick 13.06 (n 17); TabletopGrasp 16.12 (n 16)
  AF  success time median: XMovePick 11.61 (n 8); XMoveBendPick 13.22 (n 3); BendPick 12.88 (n 9); TabletopGrasp 11.92 (n 10)
  UF  success time median: XMovePick 13.13 (n 2); XMoveBendPick 14.18 (n 6); BendPick 14.00 (n 17); TabletopGrasp 14.51 (n 16)
  AF pregrasp settle wait median 3.00 s, settled 56 / 120
  AF entry settle wait median 2.28 s, settled 85 / 120
  UF pregrasp settle wait median 3.00 s, settled 58 / 120
  UF entry settle wait median 2.27 s, settled 80 / 120
== 6. the gate (scmp_range.py)
  RD  XMovePick     : in range 40.0 % of 60 reaches; D error at the label median 3.397 cm
  RD  XMoveBendPick : in range 33.3 % of 60 reaches; D error at the label median 4.463 cm
  RD  BendPick      : in range 38.3 % of 60 reaches; D error at the label median 3.479 cm
  RD  TabletopGrasp : in range 30.0 % of 60 reaches; D error at the label median 12.695 cm
  U   XMovePick     : in range 40.0 % of 60 reaches; D error at the label median 3.397 cm
  U   XMoveBendPick : in range 33.3 % of 60 reaches; D error at the label median 4.463 cm
  U   BendPick      : in range 38.3 % of 60 reaches; D error at the label median 3.479 cm
  U   TabletopGrasp : in range 35.0 % of 60 reaches; D error at the label median 5.620 cm
  UF1 XMovePick     : in range 41.7 % of 60 reaches; D error at the label median 3.330 cm
  UF1 XMoveBendPick : in range 31.7 % of 60 reaches; D error at the label median 5.173 cm
  UF1 BendPick      : in range 38.3 % of 60 reaches; D error at the label median 3.159 cm
  UF1 TabletopGrasp : in range 35.0 % of 60 reaches; D error at the label median 6.376 cm
```

`run/range.log` 末三行：

```
RD: 240 reaches, in range 35.4 % (kept 240), D median 4.443 cm
U: 240 reaches, in range 36.7 % (kept 240), D median 4.149 cm
UF1: 240 reaches, in range 36.7 % (kept 240), D median 4.342 cm
```

## 意外

- D_S 在任务局上的"在范围内"比例只有 35–37 %（RD、U、UF1 都是），ScaleBFM 的 D 在同样的检查里是 95.8 %。D_S 只采原地，任务局是走到站位以后伸手；"走过路"那一列置 0 只修了一个输入，站位后的身体姿态（腰、腿、骨盆高度）大多不在原地数据里。标签误差中位数：三个没有障碍的任务 3.4–4.5 cm，TabletopGrasp 的 RD 12.7 cm。
- 提速（F1，5 cm/s）在 SONIC 上没有省时间：AF1 的成功时刻中位数和 A 差不多（11.6–13.2 对 12.1–13.3 s），预抓取后的等待中位数 3.00 s（上限），只有 56 / 120 下停稳——SONIC 的手在 5 cm/s 以下停不稳 0.5 s，等满上限。成功数还少了 3 局。
- RD 在 TabletopGrasp 上比 A 少 7 局（5 对 12，多 2、少 9，p 0.065），和 11-26（13 → 8）、开发局（3 → 1）同方向；在 BendPick 上多 7 局（17 对 10），同 11-26（6 → 16）。

## 结论与下一步

- **判据 1（主判据，45 s UF1 − AF1）不成立**：41 对 30，+11 局（≥ +8），但逐局多 26、少 15，精确 McNemar p 0.117 ≥ 0.05 → 没证明。按布局：+16 / −10，符号检验 p 0.33。
- 判据 2（官方时限 UF1 − AF1）：19 对 21，−2，没证明。
- 判据 4（提速本身）：AF1 30 对 A 33，少 3 局（> 2）→ **提速判失败**，主表改报 U 对 A：45 s 42 对 33，+9，多 23、少 14，McNemar p 0.188 → 也没证明。
- 判据 5（一致性）：全部通过（A = MAIN 的 A 120 / 120，AL = A 120 / 120，U 在直线走的 101 局上 = RD，S0 相同）。
- 判据 6（闸门）：快时序和现在时序的在范围比例相同（36.7 % 对 36.7 %），不触发；但在范围比例本身很低（见"意外"）。
- 判挡（修订 1 的 2.5 cm）：没有障碍的三个任务 0 / 0 / 1 局判挡、0 局走路线；TabletopGrasp 19 局判挡、19 局走路线（A 失败的 18 局里覆盖 12 局）。
- 预测：A 33（22–40）、RD 31（26–50）、U 42（32–62）、UF1 − AF1 +11（+4 到 +24）都在区间内；"成立的把握约 50 %"——没成立。
- 一句话：SONIC 上统一方案比直接发命令多抓起 9–11 局（120 局里），但统计上没证明；路线在 TabletopGrasp 上起作用（U 16 对 A 12，RD 只有 5），自身模型单独在 BendPick 上起作用（17 对 10），在 TabletopGrasp、XMovePick 上反而变差。主要原因看起来是 D_S 只学过原地伸手，任务局里约 2 / 3 的伸手在它的数据范围外。

## 独立复核

- 2026-11-30 独立复核（子代理，只读，`outputs/selfmodel_unified_sonic_20261128/run/review.md`）：结论复现，没有使运行作废的问题。预测、判据在 a2111727、be72d1ae 和现在的条目里相同；be72d1ae（03:04:19）早于测试开跑（03:04:26），MAIN 的输出都晚于它；冻结副本和 CODE_MD5 一致，含 --margin -0.025 和 REACHWM_WALKED0。自己重数 24 个行文件（每个 30 局，无缺无重），和 eval.txt 相同：判据 1 没证明（+11，多 26、少 15，p 0.117）；官方 −2（p 0.85）；判据 4 提速失败（AF1 比 A 少 3；成功时刻合并中位数 12.39 对 12.42 s，没有省时间），主表 U − A +9（23 / 14，p 0.188）没证明；一致性全过；闸门不触发。
- 复核指出两处条目写错，照实更正（原文不改）：（1）修订 1 说"没有障碍的两个任务上最深 2.3 cm"——错，BendPick 最深 4.03 cm（按 2.5 cm 阈值仍判挡的那 2 局）；我当时只看了前 8 局的深度。（2）"冻结"说"检查之后没有改过代码"——不准确，uns_run.sh 在 03:02:56 改过，改的就是修订 1 本身。
- 复核对"意外"里的解释只部分同意：第一下伸手只有 16–17 % 在范围内，原因是最近邻距离太大（中位数 28.7，阈值 23.5）——支持"只采原地"的解释；但第二下伸手过了最近邻检查，只有 60 % 过关节范围检查，更像 SONIC 手臂跟踪的问题；D_S 在范围内也不准（标签误差 3.3–3.6 cm，ScaleBFM 的 D 是 0.5–1.1 cm）；SONIC 的失败多半在走路。"在范围内"的定义是为 ScaleBFM 定的，35 % 对 96 % 不是同口径的比较。预测格都在区间内，几格在边上；TabletopGrasp 判挡 19（预测 20–30）只因为修订 1 改了规则；判挡覆盖 A 失败 12 / 18 = 67 %（核对线 ≥ 80 %）。

## 追加：2026-11-30 覆盖诊断（只读，用户要求）

- 问题：SONIC 在 SIMPLE 上只有 30–42 % 的伸手起点落在 D_S 的数据覆盖内（ScaleBFM 88–100 %），D 在标签处的误差 3.2–6.4 cm（ScaleBFM 0.5–1.5 cm）。
- 脚本：`scripts/experiments/selfmodel_unified_sonic_20261128/uns_cov_diag.py`（39 个量逐项对训练集 0.5 / 99.5 %；在 scmp_range.py 的标准化 x0 空间里找最近训练段，按列组算距离占比）、`uns_vel_diag.py`（命令时刻腿 / 腰 / 臂的关节速度）。对象：run/corr_RD 的 240 次伸手。
- 原始输出（`outputs/selfmodel_unified_sonic_20261128/diag_cov.log`、`diag_vel.log`）：

```
training 1095222 segments, x0 278 columns (273 kept), nn p99 from range.json 23.48
first all            n 120 nn median  28.67 | prev2 joint velocities 28%, prev1 joint velocities 20%, now joint velocities 18%, prev2 joint angles 4%, plan joints (ref_q) 3%, prev1 joint angles 3%
first XMovePick      n  30 nn median  26.63 | prev2 joint velocities 23%, now joint velocities 20%, prev1 joint velocities 19%, prev2 joint angles 5%, prev1 joint angles 4%, plan - start joints 4%
first XMoveBendPick  n  30 nn median  33.10 | prev2 joint velocities 33%, prev1 joint velocities 20%, now joint velocities 16%, plan joints (ref_q) 3%, prev1 joint angles 3%, prev2 joint angles 3%
first BendPick       n  30 nn median  25.08 | prev1 joint velocities 25%, prev2 joint velocities 22%, now joint velocities 19%, plan joints (ref_q) 4%, plan - start joints 3%, prev2 joint angles 3%
first TabletopGrasp  n  30 nn median  32.78 | prev2 joint velocities 28%, now joint velocities 18%, prev1 joint velocities 18%, prev2 joint angles 4%, prev1 joint angles 4%, now joint angles 4%
entry all            n 120 nn median   9.31 | plan joints (ref_q) 17%, plan - start joints 16%, now joint angles 11%, prev2 joint angles 11%, prev1 joint angles 11%, plan pelvis / heading 6%
entry XMovePick      n  30 nn median   9.19 | plan joints (ref_q) 16%, prev2 joint angles 16%, prev1 joint angles 16%, now joint angles 16%, plan - start joints 15%, plan pelvis / heading 6%
entry XMoveBendPick  n  30 nn median   8.90 | plan joints (ref_q) 25%, plan - start joints 20%, prev1 joint angles 10%, prev2 joint angles 10%, now joint angles 10%, plan pelvis / heading 4%
entry BendPick       n  30 nn median   8.15 | plan joints (ref_q) 16%, plan - start joints 13%, now joint angles 10%, prev2 joint angles 10%, prev1 joint angles 10%, plan pelvis / heading 6%
entry TabletopGrasp  n  30 nn median  12.37 | plan - start joints 15%, plan joints (ref_q) 15%, plan pelvis / heading 13%, prev2 joint angles 9%, now joint angles 9%, prev1 joint angles 9%
training (other reset) n 2000 nn median   7.96 | prev2 joint velocities 12%, now joint velocities 11%, prev1 joint velocities 11%, plan - start joints 10%, plan joints (ref_q) 10%, prev2 joint angles 7%
-- first reach (pregrasp): 120 reaches
  right hand fwd               out  35 (below 35, above 0); task median +0.011, training 0.5-99.5 % [-0.044, +0.673], training median +0.245
  left hand fwd                out  25 (below 25, above 0); task median +0.114, training 0.5-99.5 % [+0.003, +0.659], training median +0.252
  left_ankle_pitch             out  13 (below 0, above 13); task median -0.236, training 0.5-99.5 % [-0.617, -0.025], training median -0.216
  left_shoulder_pitch          out  12 (below 0, above 12); task median +0.355, training 0.5-99.5 % [-2.694, +0.759], training median -0.382
  right_ankle_roll             out   8 (below 3, above 5); task median +0.023, training 0.5-99.5 % [-0.169, +0.106], training median -0.005
  right_ankle_pitch            out   8 (below 0, above 8); task median -0.285, training 0.5-99.5 % [-0.665, -0.046], training median -0.244
  right_hip_roll               out   6 (below 0, above 6); task median -0.131, training 0.5-99.5 % [-0.353, +0.129], training median -0.076
  left_hip_roll                out   4 (below 0, above 4); task median +0.044, training 0.5-99.5 % [-0.192, +0.330], training median +0.002
  left_ankle_roll              out   3 (below 0, above 3); task median +0.016, training 0.5-99.5 % [-0.163, +0.113], training median -0.015
  gravity y                    out   3 (below 0, above 3); task median +0.030, training 0.5-99.5 % [-0.142, +0.183], training median -0.001
  right_shoulder_pitch         out   1 (below 0, above 1); task median +0.172, training 0.5-99.5 % [-2.625, +0.751], training median -0.352
  pelvis height                out   1 (below 0, above 1); task median +0.774, training 0.5-99.5 % [+0.570, +0.791], training median +0.764
  left_knee                    out   1 (below 1, above 0); task median +0.380, training 0.5-99.5 % [+0.149, +1.618], training median +0.556
  left_hip_yaw                 out   1 (below 0, above 1); task median +0.154, training 0.5-99.5 % [-0.298, +0.387], training median -0.031
-- entry: 120 reaches
  right hand fwd               out  13 (below 13, above 0); task median +0.091, training 0.5-99.5 % [-0.044, +0.673], training median +0.245
  left_ankle_pitch             out  10 (below 1, above 9); task median -0.198, training 0.5-99.5 % [-0.617, -0.025], training median -0.216
  waist_pitch                  out   9 (below 6, above 3); task median +0.458, training 0.5-99.5 % [-0.477, +0.523], training median +0.314
  left hand fwd                out   8 (below 0, above 8); task median +0.455, training 0.5-99.5 % [+0.003, +0.659], training median +0.252
  right_wrist_pitch            out   7 (below 7, above 0); task median -0.800, training 0.5-99.5 % [-1.559, +1.568], training median +0.143
  right_ankle_pitch            out   6 (below 6, above 0); task median -0.248, training 0.5-99.5 % [-0.665, -0.046], training median -0.244
  right_wrist_roll             out   4 (below 4, above 0); task median -0.082, training 0.5-99.5 % [-1.581, +1.676], training median -0.068
  left_ankle_roll              out   4 (below 4, above 0); task median -0.056, training 0.5-99.5 % [-0.163, +0.113], training median -0.015
  right_hip_yaw                out   2 (below 1, above 1); task median -0.267, training 0.5-99.5 % [-0.658, +0.044], training median -0.197
  right_hip_roll               out   2 (below 0, above 2); task median -0.138, training 0.5-99.5 % [-0.353, +0.129], training median -0.076
  left_hip_pitch               out   2 (below 0, above 2); task median -0.396, training 0.5-99.5 % [-1.459, +0.098], training median -0.357
  waist_yaw                    out   1 (below 0, above 1); task median +0.210, training 0.5-99.5 % [-0.780, +0.724], training median +0.013
  waist_roll                   out   1 (below 0, above 1); task median +0.132, training 0.5-99.5 % [-0.522, +0.523], training median +0.009
  right_wrist_yaw              out   1 (below 0, above 1); task median -0.245, training 0.5-99.5 % [-1.605, +1.605], training median -0.170
joint speed at the command, rad/s, median over reaches of the group's RMS
  first legs : training median 0.080 p99 0.716 | task median 0.530, above training p99 26 / 120 | per task XMovePick 0.472, XMoveBendPick 0.617, BendPick 0.479, TabletopGrasp 0.568
  first waist: training median 0.084 p99 0.697 | task median 0.495, above training p99 31 / 120 | per task XMovePick 0.546, XMoveBendPick 0.459, BendPick 0.452, TabletopGrasp 0.406
  first arms : training median 0.227 p99 1.143 | task median 0.600, above training p99 9 / 120 | per task XMovePick 0.661, XMoveBendPick 0.628, BendPick 0.524, TabletopGrasp 0.551
  entry legs : training median 0.088 p99 0.753 | task median 0.038, above training p99 1 / 120
  entry waist: training median 0.079 p99 0.731 | task median 0.023, above training p99 0 / 120
  entry arms : training median 0.199 p99 1.312 | task median 0.070, above training p99 0 / 120
training first reaches: 488250 entries: 419347
```

- 读法：问题集中在第一次伸手（抓取前那一段）。最近训练段距离中位数 28.7（训练集自身 7.96，阈值 23.5），其中约三分之二来自三行历史里的关节速度；命令发出时腿、腰、手臂的关节速度（RMS 中位数）0.53 / 0.50 / 0.60 rad/s，训练数据里同类起点是 0.08 / 0.08 / 0.23——机器人走到站位以后身体还在动，SONIC 的数据只有停稳以后才发命令的起点。第二个缺口是姿态：第一次伸手时右手在骨盆前 1 cm（训练中位数 25 cm），120 次里 35 次低于训练的 0.5 % 线，手臂垂在身侧的起点数据里很少。伸进抓取位那一段身体已经静下来（0.04 / 0.02 / 0.07 rad/s），最近距离 9.3，基本在覆盖内。
- 但即使在覆盖内，SONIC 的 D 误差中位数也有 3.6 cm（ScaleBFM 0.77 cm），D_S 在自己的验证集上是 3.49 cm：补上覆盖大概能把 SIMPLE 上的误差压到 3.5 cm 左右，到不了 ScaleBFM 的 1 cm。
