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

## 意外

## 结论与下一步

## 独立复核
