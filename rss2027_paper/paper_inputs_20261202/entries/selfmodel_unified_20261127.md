# selfmodel_unified_20261127：一个统一方案——自身模型 D 加按点云判断的绕行，加按数据停稳标准提速——对直接发命令

> 预注册（2026-11-27 写，2026-11-28 冻结并提交，测试局运行之前）。预测和判据自 2026-11-27 起未改；冻结信息见"冻结"一节。
> 写这一版时：这台机器上为规划器准备的 A 刚跑完 XMovePick 一个任务（还没看它的结果），模型 D 还在采数据（`selfmodel_simpledata_vastgpu_20261127`），开发局正在建。

- 日期：2026-11-27
- 机器 / GPU：vastgpu，只用 1 号卡；整机进程 ≤ 15（采集结束后本条最多 10 个仿真进程、2 个规划器）
- 代码：selfwm `502d9a3a` 起的工作区改动，正式运行前冻结到 `outputs/selfmodel_unified_20261127/asrun/repo`（`asrun/CODE_MD5`）：
  - `simple_eval_20261112/simple_bench.py`：三个默认关闭的开关 `--record-ref`、`--settle-v`、`--close-s / --close-hold-s / --lift-speed`（默认值下行为不变）；
  - 新目录 `scripts/experiments/selfmodel_unified_20261127/`：`uni_settle.py`（停稳规则）、`uni_block.py`（几何检查）、`uni_run.sh`（正式运行）、`uni_dev.sh`（开发局选提速档位）、`uni_eval.py`（登记的评估）。
- 配置：ScaleBFM，SIMPLE 四个抓取任务，感知栏 sensor=rgbd（复刻场景的头部相机，目标点云 `cloud_blind`，整帧点云 `look_dump_blind`，11-27 在这台机器上补的），BFM_ROOT=odo，手点 Dex3 手掌（REACH_HAND_OFF=0.0415,0,0），REACHWM_GOAL_REF / APPROACH / QFIX / FDVEL = 1；测试局 levels 0–2 的 0–29 号；开发局是 TabletopGrasp 没用过的 hard-old、hard 两档 20 局（`outputs/simple_dev_vastgpu_20261127`，位置 30–49）。
- 模型 D：`outputs/selfmodel_simpledata_vastgpu_20261127/train/models_D_s0/E3_ensemble_f1`（这台机器照 4090 配方重采重训）。
- 关联：selfmodel_simplecmp_20261126（R_D、J_D / J_DR 的做法和 4090 上的数）；selfmodel_simplecmp2_20261126（V1：路线组官方时限下吃亏是时长）；selfmodel_simpledata_vastgpu_20261127（D）。用户 2026-11-27 的要求：对手只有直接发命令；把避障并进自身模型的做法，成为四个任务通用的方案；"1 用几何，2 用 D，3 提速一起做"；在 vastgpu 上从零做。

## 假设

一条事先定好、四个任务通用的规则，在两种时限下都比直接发命令抓起更多：

1. 每一下命令都经 D 反解（R_D）；
2. 发预抓取命令前，用开局那一眼的点云检查 R_D 要发的直线命令的参考手臂会不会撞上障碍；会撞、并且 cuRobo 规划得出路线，就绕行，路线终点按 D 平移（J_D），进入段仍走 R_D；否则直线 R_D；
3. 每一下伸手之后不再固定等待（电机的停稳最多 1.5 s，再固定 1.0 s），改用 D 的训练数据自己的停稳规则。

理由（4090 上的数）：R_D 在三个没有障碍的任务上已经比 A 多（45 s：30 / 30 / 30 对 28 / 27 / 10），TabletopGrasp 18 对 18；挡边的 12 局手越不过桌沿。路线加 R_D 在 TabletopGrasp 有路线的 28 局上 45 s 是 28 / 28，官方 16 / 28，吃亏在时长。11-23 的成功局里，两下伸手各有约 2.4–2.7 s 在等停稳。

## 做法

### 组（测试局，同一台机器，同一份冻结代码）

| 组 | 预抓取 | 进入段 | 时序 |
|---|---|---|---|
| A | 直线，目标 | 目标 | 现在的 |
| AL | A，D 的反解照算只记录（dryR） | 同左 | 现在的 |
| RD | R_D，另记直线预抓取的参考（`--record-ref`） | R_D | 现在的 |
| U | 统一规则 | R_D | 现在的 |
| AF | 同 A | 同 A | 快 |
| UF | 统一规则 | R_D | 快 |

- 主比较：UF 对 AF（同一时序，只差方法）。
- 次要：U 对 A；AF 对 A（提速本身对直接发命令的作用）；RD 对 A；UF 对 A（只描述，不作判据）。
- 一致性：A 和规划器准备时跑的 A 逐局相同；AL 和 A 逐局相同；U 在直线走的局上和 RD 逐局相同；AF 和 A、UF 和 U 的预抓取命令时刻状态 S0 相同。

### "会不会撞"（`uni_block.py`）

- 被检查的是 R_D 要发的直线预抓取命令，Motor.reach 自己规划出的参考（只规划不执行，`--record-ref` 记下每个参考姿态的 29 个关节）。
- 世界和 plan2.py 规划时的同一份：开局那一眼的障碍体素，按机器人相信的位置摆，去掉离起始姿态 1 cm 内的和离目标点云 2 cm 内的。
- 机器人：cuRobo 的 G1 + Dex3，右臂和右手的碰撞球；腰和右臂逐个参考姿态取参考的值，相邻两姿态之间插 3 步，右手手指取起始读数。
- 判"挡"：任何一步上任何一个球**穿进**体素（到最近体素的有符号距离 < 0），没有可调的参数。
  - 原草稿写的是 < 0.03 m（plan2.py 的碰撞激活距离）。开发局冒烟（2026-11-27，测试局没跑过任何新组）发现这个数不对：它是 cuRobo 碰撞代价开始起作用的距离，不是它的路线能留出的间隙。开发局 11 条 cuRobo 自己的路线离体素只有 1.04–1.34 cm，按 3 cm 全部判挡；关节空间直线插值是 −3.3 到 −4.6 cm。所以改成"穿进去才算撞"。
  - D 训完后，在开发局上用 RD 的真实直线参考（`--record-ref`）再核对一次：判挡的局应当大体就是 A 失败的局。这一步只核对，不改阈值。
- 判挡的局，用开局路线（MAIN 的 J 路线）跑一次 dryR，得到 D 对路线终点的预测，按 simplecmp 的 J_D 平移目标重规划（尺度 1、2/3、1/3 依次试，都不成就用原路线）。没有路线的局（规划器没规划出来）退回直线 R_D。
- 复刻场景的真桌子只记一个距离在旁边，不参与判断。

### 提速

- 每下伸手的动作走完以后（电机的停稳设成 0），按数据的停稳规则等：骨盆和两只手 13 cm 手点在 0.1 s 位移上的速度，连续 0.5 s 都 < 0.02 m/s，最多 3 s；去掉固定的 1.0 s。发命令前的 0.3 s 保留。
- 这几个点**只用关节读数**算：机器人自己模型的正运动学，以左脚为参考系（脚踩着不动时就是世界里的运动），不读仿真里骨盆和手的位置。
- 合手和抬起两档，在开发局上选一次：F1 只改停稳；F2 再加合手 0.5 → 0.3 s、合手后 0.5 → 0.2 s、抬起 0.1 → 0.2 m/s。规则：开发局上 AF2 的 45 s 成功不比 AF1 少 1 局以上就用 F2，否则 F1（`uni_dev.sh` 写进 `FAST`）。测试局只跑选中的一档。
- 时限口径不变：仿真时间，计算时仿真暂停。墙钟加上计算时间的数另报，不作判据。

### 闸门

- 每个任务报 D 在真实起点上的范围检查（`scmp_range.py`：在范围内的比例、D 在标签上的误差），RD、U、UF 各一份。快时序下某任务在范围内的比例比现在的时序低 10 个百分点以上，那个任务上的提高不记到 D 名下。

## 预测（首次正式运行前提交，之后锁定）

ScaleBFM，每格 45 s / 官方时限，一个任务 30 局。4090 上的数作参考：A 28 / 27 / 10 / 18（合计 83），官方 28 / 27 / 0 / 18（73）；R_D 30 / 30 / 30 / 18（108），官方 30 / 30 / 0 / 18（78）。这台机器和 D 都是新的，所以区间放宽。

| 组 | XMovePick | XMoveBendPick | BendPick | TabletopGrasp | 合计 |
|---|---|---|---|---|---|
| A | 26–30 / 26–30 | 24–30 / 24–30 | 6–14 / 0 | 15–20 / 15–20 | 75–90 / 65–80 |
| RD | 28–30 / 28–30 | 28–30 / 28–30 | 24–30 / 0 | 15–20 / 15–20 | 100–110 / 72–80 |
| U | 28–30 / 28–30 | 28–30 / 28–30 | 24–30 / 0 | 24–30 / 12–24 | 108–120 / 70–86 |
| AF | 同 A ± 2 | 同 A ± 2 | 同 A ± 2 / 0–12 | 同 A ± 2 | A ± 4 / 70–90 |
| UF | 28–30 / 28–30 | 28–30 / 28–30 | 24–30 / 0–30 | 24–30 / 22–30 | 108–120 / 80–120 |

- 几何检查：TabletopGrasp 判挡 10–28 局，其中包含 A 失败的局 ≥ 80 %；其余三个任务判挡 0–6 局。
- 理由：
  - U 在三个没有障碍的任务上就是 R_D：检查不该判挡；判了也多半规划不出路线（两个 Bend 任务锁腰），退回 R_D。
  - TabletopGrasp：挡边的局判挡走路线，45 s 几乎全成；现在的时序下官方时限只有一半左右（4090 是 16 / 28）。
  - 快时序预计每局省 3–4 s：路线组的成功时刻从 16 s 左右降到 12–13 s。
  - BendPick 现在 11.7–13.7 s 才成功，省 3–4 s 以后在 8 s 上下，官方这一格最不确定。
- 主比较 UF − AF：官方时限 +8 到 +40，45 s +20 到 +40。

## 判据

1. 主判据（官方时限，四个任务合计，按局配对）：UF − AF ≥ +8，并且布局符号检验 p < 0.05 → "统一方案在官方时限下胜过直接发命令"。+1 到 +7 → 官方时限下没证明；≤ 0 → 方案有害，先查是时长还是落点。
2. 45 s：UF − AF ≥ +20 → 成立。
3. TabletopGrasp 单看：UF 比 AF 多 ≥ 8 局（45 s）→ 避障这一半起作用；不到 8 局 → 查几何检查漏判了哪些 A 失败的局，不改阈值重跑测试局。
4. 提速本身：AF 的成功时刻中位数比 A 早 ≥ 2 s，并且 45 s 成功不比 A 少 2 局以上 → 提速保留；否则提速判失败，主表用 U 对 A。
5. 闸门：见上。
6. 一致性检查任何一项不过 → 先修代码，这次运行不报。
7. SONIC 这次不做（用户 11-27 同意），以后在远程机器上补。

## 运行计划

1. （做完）RGB-D 那一眼的整帧点云；（进行中）规划器准备：A、cuRobo 路线（`bench_unified_20261127/scalebfm`）；开发局。
2. D 采完、训完、过它自己条目的判据。
3. 开发局：`uni_dev.sh` 选提速档位（2026-11-27 已做：A、AF1、AF2 都是 45 s 4 / 20，成功时刻中位数 12.86 / 10.23 / 9.46 s，每局成败三组相同，预抓取命令时刻状态 20 局全同；按规则选 F2，`--settle-v 0.02 --close-s 0.3 --close-hold-s 0.2 --lift-speed 0.2`）；D 训完后，开发局上 RD 加 `--record-ref` 和几何检查的核对。
4. 冻结代码，补本条目的代码和输入 md5，单独提交本条目。
5. 测试局：`uni_run.sh` A → AL → RD → block → JL → route → U → AF → UF；`scmp_range.py`；`uni_eval.py`。
6. 结果贴进本条目，独立复核。

### 开发局检查（2026-11-27 16:29–16:40 UTC，`DEV=1 uni_run.sh all`，输出 `outputs/simple_dev_vastgpu_20261127/uni_check/`，测试局一局没跑）

- 新 D（vastgpu，val 1.85 cm）。为让开发局跑通改了两处，都不是阈值：`scmp_correct.py` 的 MODEL_FDVEL 表加上 vastgpu 的模型目录（FDVEL 1）；`uni_run.sh` 加 `DEV=1` 模式和 `LML_G1_BACKEND`（robot_fk.xml）。
- 45 s / 官方：A 4 / 4，AL 4 / 4（和 A 逐局同），RD 5 / 5，U 11 / 7，AF 4 / 4，UF 11 / 11（开发局 20 局）。
- 判挡：20 局全部判挡（穿透 −2.1 到 −4.3 cm，手掌、手指或腕部，参考路线的中段），其中 11 局有路线、JD 规划成 10 局。A 失败的 16 局全部判挡（覆盖 100 %），A 成功的 4 局也判挡；成功局和失败局的穿透深度没有差别。按登记只核对，不改阈值。
- 记录用的"真实桌面间隙"每局都是 −6.4 到 −6.5 cm，整齐得可疑，可能是这个量的坐标系有偏移；它只记录不作判断，原因未查。
- 风险：开发局只有 TabletopGrasp。其余三个任务预测判挡 0–6 局；如果它们的直线路线同样贴着桌沿走，检查会大面积判挡，U 就会在没有障碍的任务上改走路线。

### 开发局补充核对：没有障碍的任务上会不会误判挡（2026-11-28 写，跑之前）

- 用户 11-28 同意：冻结、跑测试局之前，先在另外两个任务没用过的局上核对判挡数。BendPickMP 的 hard-old、hard 两档（20 局），XMovePickTeleop 的 hard 一档（10 局）；XMoveBendPickTeleop 没有没用过的局。准备流程和 TabletopGrasp 开发局相同（blind.py look → grasps_graspgen.py → blind.py run → look_frame.py → bench_via.sh A、plan），然后 `DEV=1 uni_run.sh all`。
- 预测：照测试局"每个任务 30 局判挡 0–6"的比例，XMovePick ≤ 2 / 10，BendPick ≤ 4 / 20。
- 决定规则：任一个任务超过这个数，说明检查在没有障碍的任务上误判 → 测试前改挡路规则，作为预测修订单独登记、提交，再冻结；都不超过 → 照现在的规则冻结、跑测试局。U 对 RD 的成败只描述，不作判据。

### 开发局补充核对的结果（2026-11-28，`outputs/simple_dev2_vastgpu_20261128/uni_check/`）

- 第一次（`simple_dev_vastgpu_20261127/uni_check2`）作废：开发局目录没有物体外观（`visual/`），复刻场景里的物体是灰色碎块，SAM 3 认不出指令里的物体名，30 局都 "no target seen"、没有伸手。补上外观（链接测试局的 `visual/`，只读）后在新目录重做；TabletopGrasp 开发局按深度找目标，不受影响。
- 判挡（真算了间隙，30 局都有 min_vox_cm）：BendPickMP 0 / 20（最小间隙 0.0–32.1 cm），XMovePickTeleop 0 / 10（0.67–6.54 cm）。按写在前面的规则（≤ 2 / 10、≤ 4 / 20）通过：**挡路规则不改，冻结，跑测试局**。
- 顺带（只描述）：45 s / 官方——BendPick：A 11 / 0，AL 11 / 0，RD 18 / 0，U 18 / 0，AF 11 / 11；XMovePick 各组 10 / 10。

### 冻结（2026-11-28 04:05 UTC，测试局还一局没跑）

- 代码：`outputs/selfmodel_unified_20261127/asrun/repo`（scripts/、src/ 的副本，assets、configs、outputs、third_party 为链接），`asrun/CODE_MD5` 1627 个文件，md5 ba669bad6c1933cb0910549816b3f901；每一步运行前核对。底座 git c7474a6a 加未提交改动（scmp_correct.py 的 MODEL_FDVEL 加 vastgpu 模型目录；simple_bench.py 的 --record-ref、--settle-v、合手 / 抬起开关；新目录 selfmodel_unified_20261127、selfmodel_simpledata_vastgpu_20261127；perceive.py md5 ca5566da…、selfcal.py 属另一个会话，unified 不用）。
- 模型 D：`selfmodel_simpledata_vastgpu_20261127/train/models_D_s0/E3_ensemble_f1/model.pt` md5 f1971c8ad828b1e3ae9c6bc89d24c88d（train.json 2dd5e384…），模板 data3/data/all.npz 96fd12bf…；SIMPLE val 1.847 cm。
- 提速档位 `FAST`（F2）：`--settle-v 0.02 --close-s 0.3 --close-hold-s 0.2 --lift-speed 0.2`，md5 444b11f1…。
- 运行：`SLOTS="1 1 1 1 1 1 1 1" uni_run.sh all`（8 路仿真，GPU 1；机器总进程 ≤ 15），然后 `scmp_range.py`、`uni_eval.py`、独立复核。
- 预测、判据：上面原文，不改。

## 预测修订

## 结果（贴原始输出，不转述）

### 运行（2026-11-28 04:05–05:25 UTC，vastgpu，8 路仿真）

- A 04:05–04:07 跑完。AL 第一次卡住约 1 小时：进程几乎全在内核态（用户 443 / 内核 356 790 个时钟单位），是 numpy 大页内存的内核整理卡顿（记忆 numpy-hugepage-compaction-stall）。停掉后把 AL 的半截输出移到 `run/stalled_0507/`，从 AL 起带 `NUMPY_MADVISE_HUGEPAGE=0` 续跑（只改内存申请方式，不改计算；冻结的代码没动，变量从命令行传入）。A 没重跑。
```
[2026-11-28T04:07:42Z] A: 120 rows
[2026-11-28T05:08:04Z] resume from AL with NUMPY_MADVISE_HUGEPAGE=0 (the first AL try stalled in kernel hugepage compaction, its outputs in stalled_0507/)
[2026-11-28T05:10:52Z] AL: 120 rows
[2026-11-28T05:10:52Z] DONE AL
[2026-11-28T05:13:43Z] RD: 120 rows
[2026-11-28T05:13:43Z] DONE RD
[2026-11-28T05:13:59Z] block: 30 blocked, 30 of them routed
[2026-11-28T05:13:59Z] DONE block
[2026-11-28T05:14:56Z] JL: 30 rows
[2026-11-28T05:14:56Z] DONE JL
[2026-11-28T05:14:57Z] route: 30 episodes with D's shift
[2026-11-28T05:18:33Z] route: 30 JD planned of 30; U via files 30
[2026-11-28T05:18:33Z] DONE route
[2026-11-28T05:21:19Z] U: 120 rows
[2026-11-28T05:21:19Z] DONE U
[2026-11-28T05:22:55Z] AF: 120 rows
[2026-11-28T05:22:55Z] DONE AF
[2026-11-28T05:25:23Z] UF: 120 rows
[2026-11-28T05:25:23Z] DONE UF
```

### 范围检查（`scmp_range.py`，range.json）
```
training set 809776 segments; nearest-neighbour p99 21.972 (sd_range's eval4: 21.152)
RD: 240 reaches, in range 87.5 % (kept 240), D median 0.883 cm
U: 240 reaches, in range 95.8 % (kept 240), D median 0.881 cm
UF: 240 reaches, in range 95.8 % (kept 240), D median 0.874 cm
```

### 登记的评估（`uni_eval.py`，run/eval.txt，原文）
```
== 1. consistency
  A = prep A: 120 / 120 episodes the same
  AL = A: 120 / 120 episodes the same
  U = RD where U went straight: 90 / 90
  AF S0 = A S0: 120 / 120
  UF S0 = U S0: 120 / 120
== 2. the switch (uni_block.py)
  XMovePick     : blocked 0 []; U routed 0 []
  XMoveBendPick : blocked 0 []; U routed 0 []
  BendPick      : blocked 0 []; U routed 0 []
  TabletopGrasp : blocked 30 [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29]; U routed 30 [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29]
  TabletopGrasp: A fails (45 s) 12; blocked 30; both 12; A fails not blocked []; blocked A succeeds [3, 5, 6, 7, 8, 9, 13, 15, 16, 17, 18, 19, 23, 25, 26, 27, 28, 29]
  TabletopGrasp straight reference clearance to the voxels (cm): median -2.40, min -4.41, max -2.13
== 3. success per task (of 30)
  -- 45 s
  XMovePick     : A 28, AL 28, RD 30, U 30, AF 28, UF 30
  XMoveBendPick : A 27, AL 27, RD 30, U 30, AF 25, UF 30
  BendPick      : A 10, AL 10, RD 30, U 30, AF 10, UF 30
  TabletopGrasp : A 18, AL 18, RD 15, U 30, AF 18, UF 30
  all four      : A 83/120, AL 83/120, RD 105/120, U 120/120, AF 81/120, UF 120/120
  -- official
  XMovePick     : A 28, AL 28, RD 30, U 30, AF 28, UF 30
  XMoveBendPick : A 27, AL 27, RD 30, U 30, AF 25, UF 30
  BendPick      : A 0, AL 0, RD 0, U 0, AF 10, UF 9
  TabletopGrasp : A 18, AL 18, RD 15, U 16, AF 18, UF 30
  all four      : A 73/120, AL 73/120, RD 75/120, U 76/120, AF 81/120, UF 99/120
== 4. paired comparisons
  MAIN UF vs AF        45 s     all four: 120 / 120 vs 81 / 120 (+32.5 pp [+20.0, +45.8] by layout); layouts + 17 / - 0 of 40, sign test p 1.526e-05; episodes + 39 / - 0, McNemar p 3.638e-12
  MAIN UF vs AF        45 s     TabletopGrasp: 30 / 30 vs 18 / 30 (+40.0 pp [+10.0, +70.0] by layout); layouts + 4 / - 0 of 10, sign test p 0.125; episodes + 12 / - 0, McNemar p 0.0004883
  U vs A               45 s     all four: 120 / 120 vs 83 / 120 (+30.8 pp [+18.3, +44.2] by layout); layouts + 15 / - 0 of 40, sign test p 6.104e-05; episodes + 37 / - 0, McNemar p 1.455e-11
  U vs A               45 s     TabletopGrasp: 30 / 30 vs 18 / 30 (+40.0 pp [+10.0, +70.0] by layout); layouts + 4 / - 0 of 10, sign test p 0.125; episodes + 12 / - 0, McNemar p 0.0004883
  AF vs A              45 s     all four: 81 / 120 vs 83 / 120 (-1.7 pp [-4.2, +0.0] by layout); layouts + 0 / - 2 of 40, sign test p 0.5; episodes + 0 / - 2, McNemar p 0.5
  AF vs A              45 s     TabletopGrasp: 18 / 30 vs 18 / 30 (+0.0 pp [+0.0, +0.0] by layout); layouts + 0 / - 0 of 10, sign test p 1; episodes + 0 / - 0, McNemar p 1
  RD vs A              45 s     all four: 105 / 120 vs 83 / 120 (+18.3 pp [+5.8, +30.8] by layout); layouts + 11 / - 1 of 40, sign test p 0.006348; episodes + 25 / - 3, McNemar p 2.744e-05
  RD vs A              45 s     TabletopGrasp: 15 / 30 vs 18 / 30 (-10.0 pp [-30.0, +0.0] by layout); layouts + 0 / - 1 of 10, sign test p 1; episodes + 0 / - 3, McNemar p 0.25
  UF vs A (described)  45 s     all four: 120 / 120 vs 83 / 120 (+30.8 pp [+18.3, +44.2] by layout); layouts + 15 / - 0 of 40, sign test p 6.104e-05; episodes + 37 / - 0, McNemar p 1.455e-11
  UF vs A (described)  45 s     TabletopGrasp: 30 / 30 vs 18 / 30 (+40.0 pp [+10.0, +70.0] by layout); layouts + 4 / - 0 of 10, sign test p 0.125; episodes + 12 / - 0, McNemar p 0.0004883
  MAIN UF vs AF        official all four: 99 / 120 vs 81 / 120 (+15.0 pp [+4.2, +26.7] by layout); layouts + 10 / - 1 of 40, sign test p 0.01172; episodes + 20 / - 2, McNemar p 0.0001211
  MAIN UF vs AF        official TabletopGrasp: 30 / 30 vs 18 / 30 (+40.0 pp [+10.0, +70.0] by layout); layouts + 4 / - 0 of 10, sign test p 0.125; episodes + 12 / - 0, McNemar p 0.0004883
  U vs A               official all four: 76 / 120 vs 73 / 120 (+2.5 pp [-4.2, +9.2] by layout); layouts + 5 / - 2 of 40, sign test p 0.4531; episodes + 7 / - 4, McNemar p 0.5488
  U vs A               official TabletopGrasp: 16 / 30 vs 18 / 30 (-6.7 pp [-26.7, +13.3] by layout); layouts + 2 / - 2 of 10, sign test p 1; episodes + 2 / - 4, McNemar p 0.6875
  AF vs A              official all four: 81 / 120 vs 73 / 120 (+6.7 pp [-0.8, +15.0] by layout); layouts + 5 / - 2 of 40, sign test p 0.4531; episodes + 10 / - 2, McNemar p 0.03857
  AF vs A              official TabletopGrasp: 18 / 30 vs 18 / 30 (+0.0 pp [+0.0, +0.0] by layout); layouts + 0 / - 0 of 10, sign test p 1; episodes + 0 / - 0, McNemar p 1
  RD vs A              official all four: 75 / 120 vs 73 / 120 (+1.7 pp [-5.0, +8.3] by layout); layouts + 3 / - 1 of 40, sign test p 0.625; episodes + 5 / - 3, McNemar p 0.7266
  RD vs A              official TabletopGrasp: 15 / 30 vs 18 / 30 (-10.0 pp [-30.0, +0.0] by layout); layouts + 0 / - 1 of 10, sign test p 1; episodes + 0 / - 3, McNemar p 0.25
  UF vs A (described)  official all four: 99 / 120 vs 73 / 120 (+21.7 pp [+11.7, +33.3] by layout); layouts + 13 / - 0 of 40, sign test p 0.0002441; episodes + 26 / - 0, McNemar p 2.98e-08
  UF vs A (described)  official TabletopGrasp: 30 / 30 vs 18 / 30 (+40.0 pp [+10.0, +70.0] by layout); layouts + 4 / - 0 of 10, sign test p 0.125; episodes + 12 / - 0, McNemar p 0.0004883
== 5. timing (s, successful episodes, 45 s)
  A   success time median: XMovePick 12.10 (n 28); XMoveBendPick 12.82 (n 27); BendPick 12.09 (n 10); TabletopGrasp 12.86 (n 18)
  AL  success time median: XMovePick 12.10 (n 28); XMoveBendPick 12.82 (n 27); BendPick 12.09 (n 10); TabletopGrasp 12.86 (n 18)
  RD  success time median: XMovePick 12.34 (n 30); XMoveBendPick 13.11 (n 30); BendPick 13.14 (n 30); TabletopGrasp 12.90 (n 15)
  U   success time median: XMovePick 12.34 (n 30); XMoveBendPick 13.11 (n 30); BendPick 13.14 (n 30); TabletopGrasp 15.97 (n 30)
  AF  success time median: XMovePick 7.34 (n 28); XMoveBendPick 7.90 (n 25); BendPick 7.39 (n 10); TabletopGrasp 9.42 (n 18)
  UF  success time median: XMovePick 7.58 (n 30); XMoveBendPick 8.25 (n 30); BendPick 8.28 (n 30); TabletopGrasp 11.42 (n 30)
  AF pregrasp settle wait median 0.76 s, settled 115 / 120
  AF entry settle wait median 0.58 s, settled 118 / 120
  UF pregrasp settle wait median 0.72 s, settled 120 / 120
  UF entry settle wait median 0.58 s, settled 120 / 120
== 6. the gate (scmp_range.py)
  RD  XMovePick     : in range 100.0 % of 60 reaches; D error at the label median 0.514 cm
  RD  XMoveBendPick : in range 100.0 % of 60 reaches; D error at the label median 0.748 cm
  RD  BendPick      : in range 88.3 % of 60 reaches; D error at the label median 1.081 cm
  RD  TabletopGrasp : in range 61.7 % of 60 reaches; D error at the label median 14.813 cm
  U   XMovePick     : in range 100.0 % of 60 reaches; D error at the label median 0.514 cm
  U   XMoveBendPick : in range 100.0 % of 60 reaches; D error at the label median 0.748 cm
  U   BendPick      : in range 88.3 % of 60 reaches; D error at the label median 1.081 cm
  U   TabletopGrasp : in range 95.0 % of 60 reaches; D error at the label median 1.509 cm
  UF  XMovePick     : in range 100.0 % of 60 reaches; D error at the label median 0.548 cm
  UF  XMoveBendPick : in range 100.0 % of 60 reaches; D error at the label median 0.756 cm
  UF  BendPick      : in range 88.3 % of 60 reaches; D error at the label median 1.070 cm
  UF  TabletopGrasp : in range 95.0 % of 60 reaches; D error at the label median 1.463 cm
```

## 意外

- 判挡：TabletopGrasp 30 / 30 局判挡，预测 10–28，不符（偏多）。A 失败的 12 局都在里面（预测 ≥ 80 %，符合），另外三个任务 0 局（符合）。和开发局一样，直线参考在这个任务上全部擦进桌沿（间隙中位数 −2.40 cm）；30 局都有路线，所以判多了没有坏处。
- RD 在 TabletopGrasp 上比 A 少 3 局（15 对 18，45 s），D 在任务标签上的误差中位数 14.8 cm、在范围内只有 61.7 %：直线伸手撞到桌沿，结果和 D 的预测对不上。U 走路线后在范围内 95.0 %、误差 1.5 cm。
- U 在官方时限下的 TabletopGrasp 只有 16 / 30（路线慢，成功时刻中位数 15.97 s）；提速后 UF 30 / 30。
- BendPick 官方时限：UF 9 对 AF 10，少 1 局（UF 成功时刻中位数 8.28 s 对 AF 7.39 s，这个任务的官方时限最紧）。

## 结论与下一步

- 判据 1（主判据）成立：官方时限 UF 99 对 AF 81，+18；按局 +20 / −2；按布局 +10 / −1（40 个布局，布局 = 任务 × 序号、三档合并，定义来自 scmp_eval.py，登记里没写明），符号检验 p 0.0117。
- 判据 2 成立：45 s UF 120 对 AF 81，+39。判据 3 成立：TabletopGrasp 45 s +12。判据 5、6 通过。
- **判据 4（提速本身）按字面不成立**：成功时刻中位数提前 4.9 s（合并；分任务 3.4–4.9 s，两种算法都过），但 AF 的 45 s 成功 81 比 A 的 83 正好少 2 局。"不比 A 少 2 局以上"里的"以上"按通常用法包含 2，所以判提速失败；按"多于 2"读才算过。写判据时没想到压线，事后不挑对自己有利的读法：**按字面，主表用 U 对 A**——45 s 120 对 83（+37，布局 +15 / −0，p 6.1e-05）成立；官方时限 76 对 73（+3，p 0.45）没证明。UF 对 AF 的数照常报告，标明是描述。少的 2 局都在 XMoveBendPick：快合手时手指碰到桌面（复核）。
- 几何检查在 TabletopGrasp 上不区分成败（30 局全判挡，A 的 12 局失败和 18 局成功都在里面），实际上是"这个任务全部绕行、其他任务都不绕"；所以 UF 对 AF 的 +18 里有 12 局来自 TabletopGrasp 的整体绕行，而不是逐局的判挡。
- 下一步候选：提速里合手那一档（0.3 s）改成只动停稳、不加快合手（F1），在开发局上重新选一次；作为新的预注册重跑测试局。

## 独立复核

- 2026-11-28 独立复核（子代理，只读，报告 `outputs/selfmodel_unified_20261127/run/review.md`）：预测和判据两处原文和 42bb9e2f 逐字节相同；自己从 rows 重数，和 eval.txt 第 3 节完全一致，每个 rows 文件 30 局不缺不重；判据 1、2、3、5、6 成立，判据 4 压线（见结论）；预测表没有出界的格，几何检查的判挡数出界；AL 的卡住和续跑不影响结果（没有留下 rows，AL = A 120 / 120）；A 只跑了一次且和准备时的 A 逐局相同。提出的问题：TabletopGrasp 全部判挡、BendPick 官方时限 −1（UF 的成功落在 8.1–8.8 s，刚过时限）、新的 uni_* 脚本没提交（只有 asrun 冻结副本和 CODE_MD5 记录，rows 里没有版本字段）。
