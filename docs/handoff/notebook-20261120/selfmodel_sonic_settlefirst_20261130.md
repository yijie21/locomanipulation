# selfmodel_sonic_settlefirst_20261130：SONIC 在第一次伸手前按数据的标准等停稳，看自身模型的覆盖和误差能不能好起来

> 预注册（2026-11-30 写，运行之前提交）。开发局，不碰测试局。上一步：selfmodel_unified_sonic_20261128 追加的覆盖诊断。

- 日期：2026-11-30
- 机器 / GPU：vastgpu，GPU 1，10 路
- 代码：locomanipulation-selfwm db9eb8f2 + 未提交改动；simple_bench.py md5 cba97c2d…（新加默认关闭的 `--settle-first`、`--settle-first-max-s`）、uni_settle.py md5 636777a4…（`wait` 多一个默认等于原值的参数 `max_f`）；运行时复制到 `outputs/selfmodel_sonic_settlefirst_20261130/dev/logs/`
- 配置：`scripts/experiments/selfmodel_sonic_settlefirst_20261130/sf_dev.sh`（md5 0f4b934d…），评估 `sf_eval.py`（md5 67d2bcc0…）
- 关联：selfmodel_unified_sonic_20261128（SONIC 在 SIMPLE 上的统一方案，45 s UF1 41 对 AF1 30，p 0.12，没证明）、selfmodel_simplesonicdata_vastgpu_20261128（D_S，只采原地，停稳 5 cm/s、最多 6 s）；记忆 sonic-first-reach-starts-moving

## 为什么做

- 诊断（只读，测试局记录）：SONIC 在 SIMPLE 上只有 30–42 % 的伸手起点在 D_S 的覆盖内（ScaleBFM 88–100 %），问题集中在第一次伸手：最近训练段距离中位数 28.7（训练集自身 7.96，阈值 23.5），约三分之二来自关节速度；命令发出时腿 / 腰 / 手臂关节速度 0.53 / 0.50 / 0.60 rad/s，D_S 数据里同类起点 0.08 / 0.08 / 0.23——走到站位后身体还在动，而 D_S 的数据都是停稳以后才发命令。第二个缺口是姿态：第一次伸手时右手在骨盆前约 1 cm（数据中位数 25 cm），120 次里 35 次低于数据的 0.5 % 线。
- 用户 11-30："按推荐来，先做第 1 步"：第一次伸手前按采数据的标准等 SONIC 停稳，在开发局上看覆盖比例、误差和成功数。

## 做法

- 开发局：TabletopGrasp 30–49（树 `simple_dev_vastgpu_20261127`，11 局走关节路线），BendPick 30–49、XMovePick 30–39（树 `simple_dev2_vastgpu_20261128`），共 50 局；SONIC、D_S、感知列，和 SONIC 开发核对（uns_check）同样的设置。
- 组（同一次运行、工作区代码）：
  - AF1、UF1：SONIC 现行节奏 `--settle-v 0.05`，必须和 11-30 的 uns_check 行逐局相同。
  - AF1S、UF1S：再加 `--settle-first 0.05 --settle-first-max-s 6`：整局第一次伸手的命令之前，等骨盆和两个手点（关节读数正运动学，左脚坐标系）的速度连续 0.5 s 都低于 5 cm/s，最多 6 s（D_S 采数据的规则）。之后照常有伸手前的 0.3 s。
  - U 组：R_D（D_S）、`--record-ref`、`--avoid` 用各树 uns_check 的路线、`--joint`。
- 覆盖和误差：U 两组的记录跑 `scmp_range.py`（和测试局同样的训练集、阈值），第一次伸手和伸进抓取位分开。
- 运行：`NUMPY_MADVISE_HUGEPAGE=0 SLOTS=10 sf_dev.sh`；评估：`python3 sf_eval.py outputs/selfmodel_sonic_settlefirst_20261130/dev`。

## 假设

SONIC 第一次伸手的起点不在 D_S 的数据里，主要是因为身体还在动；按数据的标准先等停稳，第一次伸手的起点就会回到覆盖内，D_S 对它的预测误差随之下降，而成功数不受损。

## 预测（启动前写，首次启动后锁定）

- AF1、UF1 和 uns_check 逐局相同（100 局）。
- 第一次伸手前的停稳：等待中位数 1.0–3.5 s；6 s 内停稳的局 ≥ 70 %。
- 第一次伸手（U 组，三任务合计）：在覆盖内的比例 UF1 15–35 %，UF1S 40–70 %；最近训练段距离中位数 UF1 25–30，UF1S 10–20；D 误差中位数 UF1S 比 UF1 低 0.5–1.5 cm。
- 伸进抓取位：覆盖比例和 D 误差两组相差不超过 10 个百分点、0.3 cm。
- 45 s 成功（50 局）：AF1 8、UF1 17（同 uns_check），AF1S 7–10，UF1S 16–21。
- 手臂垂在身侧的姿态缺口等停稳也补不上，所以第一次伸手的覆盖比例大概到不了 ScaleBFM 的水平；判据 K1 成立的把握约 50 %。

## 判据（运行前写定；`sf_eval.py` 第 4 节打印）

- K1 覆盖：UF1S 第一次伸手在覆盖内的比例 ≥ 60 %，并且比 UF1 高 ≥ 25 个百分点。
- K2 误差：UF1S 第一次伸手的 D 误差中位数比 UF1 低 ≥ 0.5 cm。
- K3 不伤：45 s 成功 UF1S ≥ UF1 − 1，AF1S ≥ AF1 − 1。

结果对应的下一步：
1. K1–K3 都成立：等停稳把第一次伸手带回了数据里、也更准。向用户提议另立登记，在 SONIC 的 SIMPLE 测试局上加 `--settle-first` 重跑（直接发命令和统一方案同样加），问过用户再做。
2. K1 成立、K2 不成立：覆盖补上了但没更准，覆盖不是 D_S 的瓶颈；报告，补采数据的价值要重新评估。
3. K1 不成立：等停稳没能把起点带回数据（姿态缺口，或 6 s 内停不下来）；报告，下一步是补采"手臂垂着、走完就伸手"的起点（第 2 步，先给用户看采集计划）。
4. K1、K2 成立但 K3 不成立：报告哪一组少了，问用户。
- AF1 / UF1 和 uns_check 不同：先查清楚，这次的数都不报。

## 预测修订

## 结果（贴原始输出，不转述）

## 意外

## 结论与下一步

## 独立复核
