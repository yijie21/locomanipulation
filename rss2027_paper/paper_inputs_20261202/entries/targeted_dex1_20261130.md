# targeted_dex1_20261130：Dex1 夹爪的三个针对性场景——按琴键、按按钮、三层书架抓取——ScaleBFM，自身模型 D2 修正"干活的那个点"对直接发命令

> 预注册（2026-11-30 写，测试局运行之前提交）。设计和开发过程：`design/targeted_scenes_20261130.md`、`outputs/targeted_20261130/REPORT_*.md`。Dex3 的按按钮测试（`targeted_button_20261130`，RD 33 对 A 7 / 60）保留，不被替换。

## 为什么

- 用户 11-30：按琴键、按按钮应该用 Dex1（合爪后指尖约 1.8 × 0.9 cm）；书架也换 Dex1、改成三层敞开、无隔板；"先做第 1 步"（修正点挪到指尖），"书架按 12 和 24 cm"；"yes"（照下面的方案上测试局）。
- 之前的 Dex1 按钮墙 / 弹《小星星》（`press_panel_20261117_a800`）里自身模型修正的是夹爪中心（离指尖 3.3 cm）；这次一开始修的是手掌，指尖在手掌前 14.3 cm，手腕角度的误差被放大成 3 cm 左右的横向偏差。

## 做法

- 机器人：G1 + Dex1（SONIC 的 `g1_29dof_with_dex1.xml`，`TG_HAND=dex1`），夹爪按压时合拢。控制器 ScaleBFM。目标位置用仿真给的准确值（完美的一眼）。
- 三组：
  - A：直接发命令（手掌命令 = 工具点 − R_cmd · 偏移）；
  - RD：D2 修正手掌点（之前所有实验的做法）；
  - **RDT**：D2 修正工具点——用 D2 预测的 13 cm 点和手腕姿态算出工具点（按压：合拢指尖，腕→工具 0.1433 m；抓取：夹爪中心，0.11 m），反解命令使预测的工具点落到目标上，命令的姿态和 A 相同（`--correct-point tip`）。
- D2：`selfmodel_simpledata2_vastgpu_20261128/train/models_D2_s0/E3_ensemble_f1`（Dex3 数据训的）；在 Dex1 开发局上的标签误差：手腕姿态 3.5–5.5°，位置 1.5–2.2 cm，数据范围内 100 %（书架 29 / 30）——不另采 Dex1 数据。
- 各任务的设置（和开发局完全相同，写死在 `scripts/experiments/targeted_20261130/tg_test_dex1.sh` 里，`env -i` 运行）：所有任务 `TG_HAND=dex1 TG_DEEP=1.5 TG_HOLD_S=1.0 REACH_HAND_OFF=0.0415,0,0`；钢琴 `TG_DEX1_DOWN=45`、`--stand 0.25 --side-off -0.05`；按钮手轴水平、默认站位；书架三层敞开（无隔板、无下垂）、解析侧抓（水平从正前方进，夹爪中心对物体中间高度）。
- 测试局（都没运行过）：
  - 钢琴 `episodes/test_PianoPress.jsonl`（md5 74e2a6125deb3206d1e5bc6e2da81cb1），60 局 = RoboPianist 1.5 倍、2 倍各 30；
  - 按钮 `episodes/test_ButtonPress_dex1.jsonl`（md5 edbe06fe36b7caaed8e5f553a06b1f3d，种子 20261206，新生成；Dex3 测试用过的那份不再用），60 局 = 直径 2 / 3 / 5 cm 各 20；
  - 书架 `episodes/test_ShelfDex1.jsonl`（md5 90a1b92566fba53e8144f6b83fa0b944，种子 20261205），60 局 = 3 层 × 物体上方净空 12 / 24 cm × 10。
- 成功：钢琴——指定白键按下 ≥ 行程 80 %，过程中别的键都没超过 80 %；按钮——指定按钮按下 ≥ 5 mm，别的按钮没有；书架——45 s 内比放稳的位置高 5 cm。都在 45 s 内。

## 要事先说明的四点

1. **RDT 是看了开发局结果才加的**：RD（修手掌）在 Dex1 的按压开发局上几乎全败，查出是指尖杠杆放大了姿态误差，才改成修工具点。
2. **两个按压任务上 A 在开发局都是 0 / 30**（设计里"≤ 10 % 要报给用户"：已报）。原因是指尖在手掌前 14 cm，横向偏 3–5 cm、深度差 2–6 cm。
3. **钢琴的闭环对照（真实手位置）只有 26 / 30（87 %）**，略低于定的 90 % 线（多次调姿态、站位都没更高）。
4. 钢琴的站位、手的姿态只按 A 和闭环来调；书架的尺寸由用户按闭环结果定；书架最下层（蹲）三组在开发局上都差（2–4 / 10）。

## 开发局（30 局一个任务，只描述）

| 任务 | A | RD | RDT |
|---|---|---|---|
| 钢琴（1.5 倍 / 2 倍各 15） | 0（0 / 0） | 2（0 / 2） | 24（11 / 13） |
| 按钮（2 / 3 / 5 cm 各 10） | 0（0 / 0 / 0） | 1（0 / 0 / 1） | 11（0 / 2 / 9） |
| 书架（下 / 中 / 上 各 10） | 10（2 / 5 / 3） | 18（3 / 8 / 7） | 18（4 / 9 / 5） |

- 指尖横向误差中位数：钢琴 A 3.0–5.1、RD 3.2–3.3、RDT 1.2–1.5 cm；按钮 A 3.1–4.5、RD 3.0–3.6、RDT 1.9–2.1 cm。

## 预测（60 局一个任务）

| 任务 | A | RD | RDT | RDT − A |
|---|---|---|---|---|
| 钢琴 | 0–5 | 0–10 | 38–54（1.5 倍 18–28，2 倍 20–29） | +34 到 +54 |
| 按钮 | 0–4 | 0–6 | 14–32（2 cm 0–4，3 cm 2–9，5 cm 12–20） | +12 到 +30 |
| 书架 | 12–28 | 26–44 | 26–44（下层 ≤ 9 / 20） | +6 到 +24 |

## 判据（三个任务各自是一个结论）

1. 主判据（每个任务 60 局，逐局配对）：RDT − A ≥ +10，并且精确 McNemar p < 0.05 → "这个任务上，自身模型修正工具点胜过直接发命令"。+1 到 +9 或 p ≥ 0.05 → 没证明；≤ 0 → 有害。
2. RD − A、RDT − RD 同样的检验，只描述（看"修哪个点"是否要紧）。分尺寸 / 分层、误差、按错只描述。
3. 有效性：每个任务三组各 60 行，局相同。

## 冻结

- 2026-11-30，三个测试局文件都没运行过。代码：`outputs/targeted_20261130/asrun_dex1/repo`，CODE_MD5 md5 50f583bffa18d883cc10d74e8e07adb4；运行脚本 `tg_test_dex1.sh`（md5 f7783976，随本次提交）。冻结副本核对：三个任务各两局开发局（钢琴 2、20；按钮 4、25；书架 7、22），A 和 RDT 从冻结副本重跑，成败、手掌误差、成功时刻和开发局逐位相同。
- 命令：`tg_test_dex1.sh <asrun_dex1/repo> test <任务> <A|RD|RDT> 0..59 <outputs/targeted_20261130/test_dex1/...>`，每个任务每组一个进程（书架两路），然后配对计数、精确 McNemar（scipy binomtest）。

## 结果（贴原始输出，不转述）

```
[2026-11-30T07:13:49Z] start (registered 2f190f5c)
[2026-11-30T07:23:01Z] done
== PianoPress: rows A 60, RD 60, RDT 60; same episodes True
   success: A 0/60, RD 5/60, RDT 42/60
   RDT vs A: RDT only 42, A only 0, diff +42, exact McNemar p 4.547e-13
   RD vs A: RD only 5, A only 0, diff +5, exact McNemar p 0.0625
   RDT vs RD: RDT only 38, RD only 1, diff +37, exact McNemar p 1.455e-10
   level 0 (n 30): A 0, RD 0, RDT 20 | palm median A 2.83, RD 1.35, RDT 3.36
   level 1 (n 30): A 0, RD 5, RDT 22 | palm median A 3.08, RD 1.79, RDT 3.18
   wrong presses: A 8, RD 16, RDT 2
   fell: A 0, RD 0, RDT 0
== ButtonPress: rows A 60, RD 60, RDT 60; same episodes True
   success: A 0/60, RD 3/60, RDT 27/60
   RDT vs A: RDT only 27, A only 0, diff +27, exact McNemar p 1.49e-08
   RD vs A: RD only 3, A only 0, diff +3, exact McNemar p 0.25
   RDT vs RD: RDT only 24, RD only 0, diff +24, exact McNemar p 1.192e-07
   level 0 (n 20): A 0, RD 0, RDT 5 | palm median A 4.15, RD 1.56, RDT 2.38
   level 1 (n 20): A 0, RD 0, RDT 6 | palm median A 4.86, RD 1.44, RDT 2.65
   level 2 (n 20): A 0, RD 3, RDT 16 | palm median A 3.50, RD 1.56, RDT 2.45
   wrong presses: A 1, RD 1, RDT 0
   fell: A 0, RD 0, RDT 0
== ShelfPick: rows A 60, RD 60, RDT 60; same episodes True
   success: A 21/60, RD 41/60, RDT 48/60
   RDT vs A: RDT only 29, A only 2, diff +27, exact McNemar p 4.629e-07
   RD vs A: RD only 23, A only 3, diff +20, exact McNemar p 8.798e-05
   RDT vs RD: RDT only 8, RD only 1, diff +7, exact McNemar p 0.03906
   level 0 (n 20): A 4, RD 12, RDT 11 | palm median A 8.38, RD 6.08, RDT 6.80
   level 1 (n 20): A 11, RD 18, RDT 20 | palm median A 4.82, RD 0.85, RDT 2.17
   level 2 (n 20): A 6, RD 11, RDT 17 | palm median A 8.18, RD 1.57, RDT 1.81
   fell: A 0, RD 0, RDT 0
== ShelfPick by clearance (extra_m)
   extra_m 0.12 (n 30): A 13, RD 18, RDT 21
   extra_m 0.24 (n 30): A 8, RD 23, RDT 27
```
- level：钢琴 0 / 1 = 1.5 / 2 倍；按钮 0 / 1 / 2 = 2 / 3 / 5 cm；书架 0 / 1 / 2 = 下 / 中 / 上层。日志里没有报错，三组都没有摔倒。

## 意外

- 书架的 RDT 48（预测 26–44）、RDT − A +27（预测 +6 到 +24）、下层 RD 12、RDT 11（预测 ≤ 9）都高于预测；A 21 在区间内。
- 按钮 2 cm 的 RDT 5 / 20（预测 0–4）略高。
- 书架上紧的一档（+12 cm）A 反而比松的一档多（13 对 8）；RDT 的提高在松的一档更大（+19 对 +8）——和"格子越紧优势越大"的设想相反。
- 钢琴上 RD（修手掌）按错键 16 局，比 A（8）多；RDT 2 局。

## 结论与下一步

- 三个任务的判据 1 都成立（RDT 对 A，60 局逐局配对）：
  - 钢琴：RDT 42 / 60 对 A 0 / 60，多 42、少 0，p 4.5e-13（1.5 倍 20 / 30，2 倍 22 / 30）。
  - 按钮（Dex1）：RDT 27 / 60 对 A 0 / 60，多 27、少 0，p 1.5e-8（2 / 3 / 5 cm：5 / 6 / 16）。
  - 书架（Dex1，三层敞开）：RDT 48 / 60 对 A 21 / 60，多 29、少 2，p 4.6e-7（下 / 中 / 上：11 / 20 / 17 对 4 / 11 / 6）。
- 修哪个点要紧（判据 2，只描述）：按压时修手掌（RD）几乎没用（钢琴 5、按钮 3），修指尖（RDT）才有用（RDT 对 RD p 1.5e-10、1.2e-7）；书架上修手掌也有用（RD 41，对 A p 8.8e-5），修夹爪中心再多 7 局（RDT 对 RD 多 8、少 1，p 0.039）。
- 要和结果一起说的：RDT 是看了开发局才加的（见"要事先说明的四点"）；两个按压任务上 A 是 0 / 60。

## 独立复核

- 2026-11-30 独立复核（子代理，只读，`outputs/targeted_20261130/test_dex1/review.md`）：三个任务的判据 1 都成立，没有使结果作废的问题。自己重算：钢琴 RDT 42 对 A 0（p 4.5e-13），按钮 27 对 0（1.5e-8），书架 48 对 21（4.6e-7）；书架按净空 12 cm：A / RD / RDT 13 / 18 / 21，24 cm：8 / 23 / 27；分层和条目一致。预测、判据自 2f190f5c 未改，提交早于开跑；三个测试文件的 md5 和登记的一致，之前的输出里没有用过它们的编号，Dex1 按钮文件是新生成的（种子 20261206），和 Dex3 那份不重叠；CODE_MD5 一致，运行用冻结副本、`env -i`、登记的开关；冻结副本核对的 12 局和开发局相同；九个行文件各 60 行，三组起点和目标逐局相同，没人摔倒。按压和书架的成功判据核对过代码，360 行按压记录都和它一致。**RDT 只用 D2 的预测加上固定的工具偏移来改命令，A 也用同一个偏移算手掌命令——RDT 没有用到 A、RD 没有的信息。**预测没猜中的都偏高（书架 RDT 48、差 +27、下层 11；按钮 2 cm 5）。事先说明的四点和 REPORT 文件、开发局记录对得上（用户选书架尺寸这一点无法从文件核实）。
- 复核指出两处遗漏，照实补上：（1）D2 的输入来自 Dex1 手上挂的 Dex3 替身连杆（无质量，名字、位姿、手指关节照 Dex3），物理上是 Dex1——REPORT_dex1 写了，条目没写；（2）开发局表里书架 RD 的 18 是"结束时"的成功数，45 s 的成功数是 19。
