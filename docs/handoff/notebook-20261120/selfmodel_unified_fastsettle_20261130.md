# selfmodel_unified_fastsettle_20261130：保留"等停稳"、加合手 / 抬起 / 前停（C+L+P），再试两档更快但仍跟着手走的停稳判断

> 预注册（2026-11-30 写，运行之前提交）。开发局，不碰测试局。上一步：selfmodel_unified_abl_20261130（逐项拆开）及其复核。

- 日期：2026-11-30
- 机器 / GPU：vastgpu，GPU 1，8 路
- 代码：locomanipulation-selfwm 5a84ec4b + 未提交改动；simple_bench.py md5 d9aa28db…（比逐项拆开那次多一个默认关闭的开关 `--settle-win-steps`）、uni_settle.py md5 93f09502…（`wait` 多一个默认等于原值的参数 `win_f`）；运行时 simple_bench.py 复制到 `outputs/selfmodel_unified_f3_20261130/fastsettle/logs/`
- 配置：`scripts/experiments/selfmodel_unified_f3_20261130/fs_dev.sh`（md5 3d8d943b…），评估 `fs_eval.py`（md5 2d11a033…）
- 关联：selfmodel_unified_abl_20261130、_f3s_test_20261130

## 为什么做

- 逐项拆开：只有"两段之间固定停 0.2 s"（H）伤到直接发命令一组（TabletopGrasp 上手还在 21–29 cm 外就被截断）；合手（C）、抬起（L）、前停（P）对两组都没有标记。保留停稳、只加 C+L+P，按局相减推算 BendPick 下蹲局约一半进 8 s（成功的 7 局里 4 局，最慢 8.24 s），没实跑过，余量很小（复核）。
- 停稳判断（uni_settle）要求身体和两只手的速度连续 0.5 s 都低于 2 cm/s；即使动作一结束就已经停住，也至少要等 0.6 s。BendPick 上实测停稳 0.74–1.06 s。缩短这个观察窗，停住以后能更早出发；但手还在走（速度高于阈值）时照样会等，所以对 TabletopGrasp 那种要走 1–3 s 的直伸仍然"跟着手走"。
- 用户 11-30："按推荐来，先试第 2 项"（在 C+L+P 上把等停稳的判断改快，但仍跟着手走）。

## 做法

- 开发局：BendPick 位置 30–49（下蹲 9 局）、TabletopGrasp 位置 30–49，树、组（A、U）和路线同逐项拆开那次。
- 节奏：
  - F1：`--settle-v 0.02`，现行主表（必须和逐项拆开那次的 F1 行逐局相同）。
  - CLP：F1 + `--close-s 0.3 --close-hold-s 0.2 --lift-speed 0.2 --pre-s 0`，停稳判断不变（观察窗 25 步 = 0.5 s）。这是第 1 项的实跑。
  - W12：CLP + `--settle-win-steps 12`（观察窗 0.24 s）。
  - W5：CLP + `--settle-win-steps 5`（观察窗 0.1 s）。
  - 观察窗对两次停稳（第一段后、合手前）都生效；速度阈值不变。
- 4 档 × 2 组 × 2 任务 × 20 局 = 320 局，同一次运行。
- 运行：`NUMPY_MADVISE_HUGEPAGE=0 SLOTS=8 fs_dev.sh`；评估：`python3 fs_eval.py outputs/selfmodel_unified_f3_20261130/fastsettle outputs/selfmodel_unified_f3_20261130/abl`。

## 假设

停稳判断里大部分时间花在固定的观察窗上，不是在等手走完。把观察窗缩短，BendPick 每次停稳能省 0.3–0.6 s，自身模型组的下蹲局能全部进 8 s；因为仍然按速度判断，TabletopGrasp 上直伸的手不会被截断，直接发命令不受伤；D 的伸进抓取位误差也不会明显变差（命令发出时手和身体都已低于 2 cm/s）。

## 预测（启动前写，首次启动后锁定）

- F1 和逐项拆开那次的 F1 逐局相同（4 个行文件，80 局）。
- 停稳时长中位数（BendPick，第一段后）：CLP 0.7–1.0 s，W12 0.4–0.7 s，W5 0.25–0.55 s。
- BendPick 自身模型组下蹲局里 45 s 抓起的（预计 7 局），8 s 内的：CLP 2–5，W12 5–7，W5 6–7。站着的局两组各档都全进 8 s。
- BendPick 下蹲局 D 伸进抓取位误差，和 F1 配对中位数：CLP −0.10 到 +0.15，W12 −0.05 到 +0.25，W5 0.00 到 +0.35 cm。
- TabletopGrasp 直接发命令 45 s：CLP 4，W12 3–4，W5 2–4；在 A_F1 抓起的 4 局上，命令发出时手离抓取前位置的中位数：CLP ≤ 5 cm，W12 3–8 cm，W5 3–15 cm。自身模型组 TabletopGrasp 各档 10–11。
- 各档 45 s 成功不比 F1 净少 2 局以上，除了 W5 在 TabletopGrasp 直接发命令上可能少 1–2。
- 按下面的规则，预计选中 W12。

## 判据（运行前写定；`fs_eval.py` 最后一节打印）

每个候选（CLP、W12、W5）四个条件：
- (i) 两组在两个任务上 45 s 成功都不比同组 F1 净少 2 局以上；
- (ii) BendPick 自身模型组下蹲局 D 伸进抓取位误差，和 F1 配对中位数 ≤ +0.2 cm；
- (iii) TabletopGrasp 直接发命令，在 A_F1 抓起的局上，命令发出时手离抓取前位置的中位数 ≤ 5 cm（没被截断）；
- (iv) BendPick 自身模型组下蹲局里 45 s 抓起的，全部在 8 s 内。

选择：四条都过的候选里，选观察窗最长的（CLP > W12 > W5，越保守越好）。

结果对应的下一步：
- 选中一档：向用户提议用它另立测试局登记（四个任务，AF1 / UF1 / A 新档 / U 新档同一次运行，判据沿用 F3S 测试局的 C1–C4），XMoveBendPick 的合手风险写进登记；问过用户再上。
- 没有一档全过：报告每条卡在哪，问用户。
- F1 和逐项拆开那次不同：先查清楚，这次的数都不报。

## 预测修订

## 结果（贴原始输出，不转述）

## 意外

## 结论与下一步

## 独立复核
