# selfmodel_sonic_noisefloor_20261130：SONIC 的"底噪"——同一个起点、同一条命令，落点本身散多少

> 预注册（2026-11-30 写，运行之前提交）。开发局，不碰测试局。上一步：selfmodel_sonic_settlefirst_20261130 及其复核。

- 日期：2026-11-30
- 机器 / GPU：vastgpu，GPU 1，10 路
- 代码：locomanipulation-selfwm 5a2ada27 + 未提交改动；simple_bench.py 新加默认关闭的 `--first-jitter-mm`、`--first-jitter-seed`、`--first-delay-s`、`--stop-after-first`（md5 在运行时记进 run.log，副本存 logs/）；冒烟测试 1 局（SONIC BendPick 30）通过
- 配置：`scripts/experiments/selfmodel_sonic_noisefloor_20261130/nf_dev.sh`，评估 `nf_eval.py`
- 关联：selfmodel_sonic_settlefirst_20261130（先等停稳后，SONIC 自身模型 D_S 对第一次伸手的误差中位数 BendPick 2.23 cm、XMovePick 3.36 cm；D_S 在自己验证集上 3.49 cm）；selfmodel_unified_20261127（ScaleBFM 的 D 在测试局第一次伸手的误差中位数 BendPick 1.34 cm、XMovePick 0.51 cm）

## 为什么做

- 先等停稳以后，SONIC 第一次伸手已经回到 D_S 的数据覆盖里，但 D_S 的误差仍有 2–4 cm，比 ScaleBFM 的 0.5–1.3 cm 大得多。复核指出：这份误差是来自 SONIC 自己（同样的情况，落点本身就散），还是来自 D_S（数据或模型不够），没分开。
- 一个只看起点状态和命令的自身模型，误差不可能低于"起点看起来一样、落点却不一样"的那部分。这部分就是底噪。
- 用户 11-30："按推荐来，先测 SONIC 的底噪"。决定要不要花 1–2 天给 SONIC 补采数据。

## 做法

- 开发局：BendPick 30–39、XMovePick 30–39（树 `simple_dev2_vastgpu_20261128`），直接发命令，SONIC 和 ScaleBFM 各一遍（ScaleBFM 作参照：它的 D 误差小，底噪应该更小）。
- 每局：走到站位 → 按各自数据的停稳标准等停稳（SONIC 5 cm/s，ScaleBFM 2 cm/s，最多 6 s）→ 第一次伸手 → 按同样标准停稳 → 结束（`--stop-after-first`）。仿真是确定的，同一局重跑结果完全相同，所以每局重复 10 次，每次只加一点差别：
  - J：第一次伸手的目标随机挪动，均匀落在半径 1 mm 的球里（`--first-jitter-mm 1 --first-jitter-seed 0..9`）；
  - D：停稳以后再多等 0、0.02、…、0.18 s 才发命令（`--first-delay-s`）：起点在状态上几乎一样，只是微小的晃动不同。
- 量：每局 10 次落点（停稳后手的位置减去这一次用的目标，cm）；离散度 = 10 个落点到它们均值的均方根距离（3 维）；再取各局的中位数。另外报每局平均偏差 |ē|（自身模型要预测的那部分）。
- 2 个控制器 × 2 种扰动 × 10 次 × 2 个任务 × 10 局 = 800 局。
- 运行：`NUMPY_MADVISE_HUGEPAGE=0 SLOTS=10 nf_dev.sh`；评估：`python3 nf_eval.py outputs/selfmodel_sonic_noisefloor_20261130/dev`。

## 假设

SONIC 的落点对极小的差别比 ScaleBFM 敏感得多：D 扰动下 SONIC 的离散度在厘米量级，占了 D_S 误差（2–4 cm）的相当一部分；ScaleBFM 的离散度远小于它自己 D 的误差。

## 预测（启动前写，首次启动后锁定）

- SONIC：D 离散度中位数 0.5–3.0 cm（把握不大）；J 和 D 相差在 2 倍以内；平均偏差 |ē| 中位数 3–8 cm。
- ScaleBFM：D、J 离散度中位数 0.05–0.6 cm；|ē| 1–4 cm。
- SONIC 的离散度是 ScaleBFM 的 3 倍以上。

## 判据（运行前写定；`nf_eval.py` 末尾打印）

以 SONIC 在 D 扰动下、两个任务合在一起的离散度中位数作为底噪：
- ≤ 1.0 cm：底噪小，D_S 的 2–4 cm 误差主要来自数据或模型 → 写补采数据的计划（匹配第一次伸手的起点：手臂垂着、走完停稳就伸手），给用户看了再做。
- ≥ 2.5 cm：SONIC 本身就散这么多，任何只看起点和命令的自身模型都压不到底噪以下 → SONIC 不再补采数据，在报告里维持"没证明"，写明原因。
- 1.0–2.5 cm：两者都有 → 报告拆分（模型部分 ≈ √(D_S 误差² − 底噪²)），由用户决定。
- 方法检查：ScaleBFM 的离散度必须明显小于它 D 的误差（< 0.5 倍）；否则说明这种测法量到的不是底噪，先查方法，不下结论。

## 预测修订

## 结果（贴原始输出，不转述）

## 意外

## 结论与下一步

## 独立复核
