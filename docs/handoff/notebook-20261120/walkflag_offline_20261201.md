# walkflag_offline_20261201：离线把自身模型的"走过路"输入翻过来重算预测，看它能不能解释 ScaleBFM 原地对齐版比走过去差

> 预注册（2026-12-01 写，运行之前）。不跑仿真，只读 targeted_matchstart_20261201 已有的行。

- 日期：2026-12-01
- 机器 / GPU：vastgpu，CPU（模型推理，无仿真）
- 代码版本：分支 selfwm 工作树（未提交）。脚本 `scripts/experiments/targeted_matchstart_20261201/wf_offline.py`（本条目登记时写好，运行前取 md5）。
- 模型：D2 = `outputs/selfmodel_simpledata2_vastgpu_20261128/train/models_D2_s0/E3_ensemble_f1`，形状模板 `outputs/selfmodel_simpledata_vastgpu_20261127/data3/data/all.npz`；环境变量和仿真时相同（REACHWM_APPROACH=1 REACHWM_QFIX=1 REACHWM_FDVEL=1 REACHWM_GOAL_REF=1 REACH_HAND_OFF=0.0415,0,0）。
- 数据：`outputs/targeted_matchstart_20261201/{walk,match}/{PianoPress,ButtonPress,ShelfPick}_RDT.jsonl`，每局两下修正命令（pregrasp、entry），行里存了实际发出那一下的模型输入 x0（278 维，保留 5 位小数）和命令 u。
- 关联：targeted_matchstart_20261201（结果和复核）、TODO 39.12.3、用户 12-01"先做离线那个检查，把走过路输入改成0重算"。

## 为什么做

targeted_matchstart_20261201：起点对齐到走过去的停步位姿后，自身模型那组原地仍更差（钢琴 14 vs 42，书架 39 vs 48，按钮 30 vs 27），直接发命令不差。复核指出两版之间还有三处不同分不开，第一处就是自身模型的"走过路"输入 x0[204]：走过去版 = 1，原地版 = 0。离线检查只回答这一处在一阶上能解释多少。

## 做法

- 对每局每一下（pregrasp、entry），用行里记录的 x0、u 直接喂 D2（五个成员平均，和仿真里一样），得到 13 cm 点位置和手腕朝向。
- 复现门槛：x0[204] 不动时，重算的 13 cm 点和行里的 `pred_h13` 比，逐局差的最大值。
- 翻转：x0[204] 改成另一个值（走过去版 1 → 0，原地版 0 → 1），其他输入不动，重算。
- 指尖：指尖相对手腕的固定偏移从行里还原，v = R(pred_rot6)ᵀ (pred_htip − pred_h13)，翻转后的指尖 = pos′ + R(rot6′) v。
- 量：
  - |Δ|：翻转前后预测指尖的差（cm），以及 z 分量。
  - 翻转后的指尖预测误差 = |land_htip − 翻转后指尖|（cm），和原来的 `pred_err_tip_cm` 配对比；z 分量 = 落点 − 预测（heading 坐标系）。
  - 一阶含义：修正器把预测对准目标，所以"如果当时用了翻转后的输入，落点误差 ≈ 落点 − 翻转后预测"。这只是一阶估计：真换输入后命令会变，entry 的输入也会因 pregrasp 落点不同而变。
- 主指标：entry 这一下（真正按键 / 入位那一下）；pregrasp 作为次要。三个场景各 60 局，按场景分开报告。
- x0 末尾 4 维是"计划的走路量"（REACHWM_APPROACH 的 walk 特征）。脚本先打印它们在两版里是否全为 0；若走过去版不为 0，另报一个次要变体：把这 4 维也换成另一版的取值（置 0）。主指标仍只翻 x0[204]。

## 假设

原地版的额外误差（指尖 z 偏差中位数：钢琴 1.90 vs 1.51，按钮 1.96 vs 1.69，书架 1.93 vs 1.32 cm）来自"走过路"输入为 0。若成立：原地版把输入改成 1 后，预测误差应接近走过去版；走过去版改成 0 后，应变得接近原地版。

## 预测（启动前写，首次启动后锁定）

- 复现：最大差 ≤ 0.05 cm（输入只保留了 5 位小数）。
- entry 的 |Δ| 中位数：每个场景 0.2–1.0 cm。理由：这个输入在训练集里和"刚走完路、身体还在晃"同时出现，模型可能学到了一些效应，但它只是 278 维里的一维。
- 原地版改成 1 后，entry 指尖 z 偏差中位数：钢琴 1.6–2.0 cm，书架 1.6–2.0 cm，按钮 1.7–2.0 cm。我的判断是它最多解释差距的一半。
- 走过去版改成 0 后，entry 指尖 z 偏差中位数：钢琴 1.5–1.9，书架 1.3–1.9，按钮 1.6–2.0 cm。

## 判据（什么结果会让我放弃或修改假设）

记"差距" = 原地版记录的 entry 指尖误差中位数 − 走过去版记录的（三维和 z 各算一次）。

- 输入是主因：钢琴和书架两个场景都满足以下两条。
  - 原地版改成 1 后，误差中位数的下降 ≥ 差距的 50%；
  - 走过去版改成 0 后，误差中位数的上升 ≥ 差距的 50%。
  - 下一步：向用户提议 2×2 仿真（钢琴 60 局：走过去但输入强制 0、原地但输入强制 1）确认成功数，等用户批准。
- 输入不是主因：三个场景 entry 的 |Δ| 中位数都 < 0.3 cm，或者两个方向的变化都 < 差距的 25%。
  - 下一步：在一阶意义上排除这个输入，剩下"重置后约 1.3 秒就发第一下命令 / 那一刻整组输入不同"和"命令几何不同"两个候选，报告给用户，不自行开新实验。
- 介于两者之间：如实报告是部分解释，给出比例。
- 复现不过门槛（最大差 > 0.05 cm）：先查原因，不报告翻转结果。

## 预测修订

## 结果（贴原始输出，不转述）

运行前的哈希（`outputs/targeted_matchstart_20261201/walkflag/prereg_sha256.txt`）：

```
2026-12-01T05:38:27Z
9fea7fab8d8b77f5d2e27878fde66ad89d1f68429f7cd440cf5808d20ee4d3e2  /home/yijie/research-notebook/experiments/walkflag_offline_20261201.md
762720773f24bf7f4eb009a69f127cc6  scripts/experiments/targeted_matchstart_20261201/wf_offline.py
```

命令（selfwm 工作树内，约 1 分钟，CPU）：

```
env -i PATH="$PATH" HOME="$HOME" NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=1 REACHWM_APPROACH=1 REACHWM_QFIX=1 \
  REACHWM_FDVEL=1 REACHWM_GOAL_REF=1 REACH_HAND_OFF=0.0415,0,0 PYTHONPATH=src third_party/GR00T-WholeBodyControl/.venv_sim/bin/python \
  scripts/experiments/targeted_matchstart_20261201/wf_offline.py outputs/targeted_matchstart_20261201 \
  > outputs/targeted_matchstart_20261201/walkflag/wf_offline.txt
```

原始输出（`outputs/targeted_matchstart_20261201/walkflag/wf_offline.txt`，全文）：

```
model /workspace/code/locomanipulation-selfwm/outputs/selfmodel_simpledata2_vastgpu_20261128/train/models_D2_s0/E3_ensemble_f1; x0 dim 278; flipped column 204
== PianoPress walk pregrasp: n 60, x0[204] values [1.0], walk tail nonzero 0
  reproduction: recomputed vs recorded pred_h13 max 0.0012 cm; tip miss recomputed vs recorded max 0.0012 cm
  |dpred tip| (flipped - as run) median 0.29 cm, max 0.61; dz median 0.02, dxy median 0.27
  tip miss 3-D median: as run 2.06, flipped 1.98 cm; flipped smaller in 28/60
  tip z landed - predicted median: as run 1.55, flipped 1.50 cm
    success n 42: miss as run 1.61, flipped 1.53; z as run 1.12, flipped 1.02
    failure n 18: miss as run 2.46, flipped 2.49; z as run 2.00, flipped 2.17
== PianoPress walk entry: n 60, x0[204] values [1.0], walk tail nonzero 0
  reproduction: recomputed vs recorded pred_h13 max 0.0012 cm; tip miss recomputed vs recorded max 0.0012 cm
  |dpred tip| (flipped - as run) median 0.26 cm, max 0.67; dz median -0.06, dxy median 0.25
  tip miss 3-D median: as run 1.96, flipped 2.09 cm; flipped smaller in 8/60
  tip z landed - predicted median: as run 1.51, flipped 1.53 cm
    success n 42: miss as run 1.85, flipped 1.94; z as run 1.43, flipped 1.47
    failure n 18: miss as run 2.30, flipped 2.50; z as run 1.87, flipped 1.99
== PianoPress match pregrasp: n 60, x0[204] values [0.0], walk tail nonzero 0
  reproduction: recomputed vs recorded pred_h13 max 0.0015 cm; tip miss recomputed vs recorded max 0.0013 cm
  |dpred tip| (flipped - as run) median 0.31 cm, max 0.55; dz median 0.12, dxy median 0.29
  tip miss 3-D median: as run 2.73, flipped 2.81 cm; flipped smaller in 13/60
  tip z landed - predicted median: as run 2.27, flipped 2.17 cm
    success n 14: miss as run 2.26, flipped 2.41; z as run 1.76, flipped 1.73
    failure n 46: miss as run 2.92, flipped 2.99; z as run 2.39, flipped 2.27
== PianoPress match entry: n 60, x0[204] values [0.0], walk tail nonzero 0
  reproduction: recomputed vs recorded pred_h13 max 0.0012 cm; tip miss recomputed vs recorded max 0.0012 cm
  |dpred tip| (flipped - as run) median 0.31 cm, max 0.48; dz median 0.07, dxy median 0.30
  tip miss 3-D median: as run 1.96, flipped 1.94 cm; flipped smaller in 49/60
  tip z landed - predicted median: as run 1.90, flipped 1.84 cm
    success n 14: miss as run 1.77, flipped 1.77; z as run 1.71, flipped 1.72
    failure n 46: miss as run 2.08, flipped 2.01; z as run 2.03, flipped 1.94
== ButtonPress walk pregrasp: n 60, x0[204] values [1.0], walk tail nonzero 0
  reproduction: recomputed vs recorded pred_h13 max 0.0012 cm; tip miss recomputed vs recorded max 0.0012 cm
  |dpred tip| (flipped - as run) median 0.27 cm, max 0.94; dz median -0.17, dxy median 0.22
  tip miss 3-D median: as run 1.83, flipped 2.08 cm; flipped smaller in 1/60
  tip z landed - predicted median: as run 1.28, flipped 1.44 cm
    success n 27: miss as run 1.42, flipped 1.75; z as run 1.19, flipped 1.37
    failure n 33: miss as run 2.44, flipped 2.62; z as run 1.39, flipped 1.49
== ButtonPress walk entry: n 60, x0[204] values [1.0], walk tail nonzero 0
  reproduction: recomputed vs recorded pred_h13 max 0.0012 cm; tip miss recomputed vs recorded max 0.0011 cm
  |dpred tip| (flipped - as run) median 0.33 cm, max 0.81; dz median -0.10, dxy median 0.31
  tip miss 3-D median: as run 2.20, flipped 2.43 cm; flipped smaller in 0/60
  tip z landed - predicted median: as run 1.69, flipped 1.91 cm
    success n 27: miss as run 2.19, flipped 2.38; z as run 1.80, flipped 1.95
    failure n 33: miss as run 2.25, flipped 2.45; z as run 1.64, flipped 1.85
== ButtonPress match pregrasp: n 60, x0[204] values [0.0], walk tail nonzero 0
  reproduction: recomputed vs recorded pred_h13 max 0.0012 cm; tip miss recomputed vs recorded max 0.0012 cm
  |dpred tip| (flipped - as run) median 0.25 cm, max 0.82; dz median 0.14, dxy median 0.21
  tip miss 3-D median: as run 1.30, flipped 1.16 cm; flipped smaller in 54/60
  tip z landed - predicted median: as run 1.15, flipped 1.00 cm
    success n 30: miss as run 1.35, flipped 1.16; z as run 1.14, flipped 0.96
    failure n 30: miss as run 1.29, flipped 1.17; z as run 1.15, flipped 1.01
== ButtonPress match entry: n 60, x0[204] values [0.0], walk tail nonzero 0
  reproduction: recomputed vs recorded pred_h13 max 0.0011 cm; tip miss recomputed vs recorded max 0.0012 cm
  |dpred tip| (flipped - as run) median 0.29 cm, max 0.96; dz median 0.21, dxy median 0.20
  tip miss 3-D median: as run 2.19, flipped 1.98 cm; flipped smaller in 60/60
  tip z landed - predicted median: as run 1.96, flipped 1.76 cm
    success n 30: miss as run 2.16, flipped 1.94; z as run 1.89, flipped 1.67
    failure n 30: miss as run 2.21, flipped 2.00; z as run 2.12, flipped 1.82
== ShelfPick walk pregrasp: n 60, x0[204] values [1.0], walk tail nonzero 0
  reproduction: recomputed vs recorded pred_h13 max 0.0012 cm; tip miss recomputed vs recorded max 0.0013 cm
  |dpred tip| (flipped - as run) median 0.40 cm, max 1.00; dz median -0.29, dxy median 0.23
  tip miss 3-D median: as run 1.85, flipped 1.99 cm; flipped smaller in 5/60
  tip z landed - predicted median: as run 1.21, flipped 1.44 cm
    success n 48: miss as run 1.74, flipped 1.85; z as run 1.04, flipped 1.28
    failure n 12: miss as run 5.44, flipped 5.86; z as run 3.19, flipped 3.93
== ShelfPick walk entry: n 60, x0[204] values [1.0], walk tail nonzero 0
  reproduction: recomputed vs recorded pred_h13 max 0.0012 cm; tip miss recomputed vs recorded max 0.0010 cm
  |dpred tip| (flipped - as run) median 0.44 cm, max 1.14; dz median -0.34, dxy median 0.29
  tip miss 3-D median: as run 1.67, flipped 1.82 cm; flipped smaller in 5/60
  tip z landed - predicted median: as run 1.32, flipped 1.69 cm
    success n 48: miss as run 1.47, flipped 1.62; z as run 1.12, flipped 1.56
    failure n 12: miss as run 5.96, flipped 6.64; z as run 4.72, flipped 5.58
== ShelfPick match pregrasp: n 60, x0[204] values [0.0], walk tail nonzero 0
  reproduction: recomputed vs recorded pred_h13 max 0.0014 cm; tip miss recomputed vs recorded max 0.0012 cm
  |dpred tip| (flipped - as run) median 0.51 cm, max 1.05; dz median 0.29, dxy median 0.18
  tip miss 3-D median: as run 3.24, flipped 3.08 cm; flipped smaller in 46/60
  tip z landed - predicted median: as run 1.29, flipped 0.97 cm
    success n 39: miss as run 1.60, flipped 1.34; z as run 1.35, flipped 0.99
    failure n 21: miss as run 5.71, flipped 5.17; z as run 1.07, flipped 0.71
== ShelfPick match entry: n 60, x0[204] values [0.0], walk tail nonzero 0
  reproduction: recomputed vs recorded pred_h13 max 0.0012 cm; tip miss recomputed vs recorded max 0.0014 cm
  |dpred tip| (flipped - as run) median 0.55 cm, max 1.09; dz median 0.36, dxy median 0.15
  tip miss 3-D median: as run 2.87, flipped 2.45 cm; flipped smaller in 57/60
  tip z landed - predicted median: as run 1.93, flipped 1.59 cm
    success n 39: miss as run 1.97, flipped 1.66; z as run 1.70, flipped 1.16
    failure n 21: miss as run 8.75, flipped 8.10; z as run 2.29, flipped 2.13
```

## 意外

1. 钢琴 entry 的三维指尖误差中位数两版完全一样（1.96 vs 1.96 cm）。钢琴 28 局的成功差距只对应 z 方向 0.39 cm 的差（落点比预测高 1.90 vs 1.51 cm）。按键深度对 z 很敏感：按下比例 0.65 vs 1.03（eval.txt）。
2. 原地版把输入改成 1，三个场景的 entry 预测反而都更准：钢琴 49/60、按钮 60/60、书架 57/60 局变小。这些局机器人根本没走路。输入 = 1 时，模型把指尖预测得更高（dz 中位数 +0.07 / +0.21 / +0.36 cm），更靠近实际落点。所有条件下都还有 1.3–1.9 cm 的"落点比预测高"，模型完全没学到。
3. 第一下（pregrasp）原地版误差更大：钢琴 2.73 vs 2.06，书架 3.24 vs 1.85 cm。这一下的差距翻输入解释不了：
   - 钢琴两个方向都朝反方向变（原地改 1 后 2.73 → 2.81，走过去改 0 后 2.06 → 1.98）；
   - 书架约 10%（3.24 → 3.08，1.85 → 1.99）。
   按钮的第一下反而是原地更准（1.30 vs 1.83）。
4. 翻输入对预测的影响比我预期的方向一致：几乎都是"1 预测得更高"。幅度在我预测的 0.2–1.0 cm 区间内（entry 中位数 0.26–0.55 cm）。

## 结论与下一步

按事先定的判据，entry 这一下（"差距" = 原地记录值 − 走过去记录值；"改 1" = 原地版输入改成 1，"改 0" = 走过去版输入改成 0）：

| 场景 | 三维差距 | 改 1 补上 | 改 0 拉开 | z 差距 | 改 1 补上 | 改 0 拉开 |
|---|---|---|---|---|---|---|
| 钢琴 | 0.00 cm（1.96 vs 1.96） | −0.02 | +0.13 | 0.39 cm | 0.06（15%） | 0.02（5%） |
| 按钮 | −0.01 cm | −0.21 | +0.23 | 0.27 cm | 0.20（74%） | 0.22（81%） |
| 书架 | 1.20 cm（2.87 vs 1.67） | 0.42（35%） | 0.15（12%） | 0.61 cm | 0.34（56%） | 0.37（61%） |

- **钢琴（成功差距最大，14 vs 42）：** 一阶上，"走过路"输入不能解释钢琴的成功数差。
  - 三维误差本来就没差距；z 差距两个方向只解释 15% 和 5%，落在"不是主因"一侧（两个方向都 < 25%）。
  - 第一下（pregrasp）的差距（z 2.27 vs 1.55）翻输入也解释不了，方向甚至相反。
- **书架：** 部分解释。
  - z 偏差能解释一半多（56%、61%），达到"主因"那一档；
  - 三维误差只解释 35% 和 12%。
  - 书架成功差 9 局（p 0.035），其中多少来自这个输入，离线算不出来。
- **按钮：** 输入解释了大部分 z 差距，但这个场景两版成功本来就没差别（30 vs 27）。
- **总判定：** 落在判据的中间档（部分解释）。"主因"要求钢琴和书架都满足，钢琴不满足。按判据，下一步是如实报告，不自行开新实验。
- **证据强度：** 每场景、每版 60 局，各一次确定性仿真的记录；离线一阶估计，没有重新仿真。重算和记录的预测最多差 0.0015 cm，复现过关。
- **其他可能的解释：**
  - 一阶估计假定换了输入以后，反解出的命令移动量正好抵消预测的移动量（模型对命令局部是单位增益）。若不是，真正的落点变化会更大或更小。
  - entry 的输入取决于 pregrasp 的落点；换了输入，pregrasp 落点也会变，离线算不进去。
  - 钢琴对 z 的 0.3 cm 级别很敏感，一阶近似的误差可能就在这个量级。2×2 仿真（钢琴、书架强制输入）能直接回答。
- **四类陷阱：**
  - benchmark 选择：三个场景、两下命令、两个方向全部报告，没有挑。
  - 数据泄漏：离线推理不涉及训练；D2 的训练数据是 SIMPLE，不含这三个场景。
  - 指标误用：事先登记了三维和 z 两个量，都报。钢琴的差距只在 z 上，这一点写明了，没有只报有利的那个。
  - 事后挑选：只翻一个事先定好的列；没有可调参数；"计划走路量"那 4 维两版都是 0，次要变体没有触发。
- **剩下的候选：**
  1. 原地版第一下命令在重置后约 1.3 秒就发出，那一刻整组输入（身体姿态、速度）和走过去版不同。第一下的误差差距正好是翻输入解释不了的那部分。
  2. 命令几何不同（进入段目标相对身体差 5–7 cm）。
- **可选的下一步（等用户定，不自行开）：**
  - 原地版把第一下命令推迟到和走过去版停步后相同的时长再发，钢琴 60 局；
  - 或者 2×2 仿真，确认书架上这个输入对成功数的影响。
- **意外 2 的含义：** 对这些场景，输入 = 1 的模型更准，与有没有真走过无关。这像是模型在"输入 = 0"那一侧的训练数据和这里的情形不一致，而不是"走过路的身体真的不一样"。还没验证，只记作线索。

## 独立复核

复核方式：一个独立 agent（general-purpose）。它拿到的是不含结论的条目快照（假设、预测、判据、原始输出）、脚本、原始输出和源行，没有拿到我的推理。原文如下：

> 复核结论：支持（有两点保留）。
>
> 1. 脚本核对
> - 列号正确：walk 版 x0[204] 全是 1.0，match 版全是 0.0，翻转后预测确有变化。
> - 模型和仿真一致（D2 的 E3_ensemble_f1，环境开关有断言，REACHWM_WALKED0 关闭也有断言）。
> - 指尖重建合理：用行内记录的 pred_htip 和 pred_h13 还原指尖相对手腕的偏移，翻转后沿用，全程在 heading 坐标系。
> - 复现门槛有意义：重算的 pred_h13 和指尖误差与记录相差都在 0.0015 cm 以内。但它只验证不翻转的路径，翻转本身没有独立验证。
> - walk 尾部 4 维在两版里全为 0，不是混淆项。
> - 我没有重跑模型。表里的数字与输出一致，但"1.51 对 1.90 的 z 偏差"来自 eval.txt，不是本脚本输出。
>
> 2. 按预注册判据套用
> entry 阶段，3 维中位数 / z 中位数（cm）：
> - PianoPress：walk 1.96/1.51，match 1.96/1.90，match 翻成 1 后 1.94/1.84，walk 翻成 0 后 2.09/1.53。
> - ButtonPress：walk 2.20/1.69，match 2.19/1.96，match 翻成 1 后 1.98/1.76，walk 翻成 0 后 2.43/1.91。
> - ShelfPick：walk 1.67/1.32，match 2.87/1.93，match 翻成 1 后 2.45/1.59，walk 翻成 0 后 1.82/1.69。
>
> 差距（match 减 walk）与被翻转关闭的比例：
> - PianoPress：3 维差距 0.00，比例无意义；z 差距 0.39，match 翻成 1 关闭 15%，walk 翻成 0 只上升 5%。
> - ButtonPress：3 维差距 -0.01；z 差距 0.27，两个方向分别关闭 74% 和 81%。
> - ShelfPick：3 维差距 1.20，两个方向分别关闭 35% 和 12%；z 差距 0.61，两个方向分别关闭 56% 和 61%。
>
> 判据落点：
> - 「输入是主因」要求钢琴和书架都 ≥50%，钢琴不满足，不成立。
> - 「输入不是主因」的第一条（三个场景 |Δ| 中位数都 <0.3 cm）不满足：钢琴 0.26–0.31，按钮 0.29–0.33，书架 0.44–0.55。第二条（两方向都 <25%）只有钢琴满足。
> - 所以钢琴落在「不是主因」，书架落在「介于两者之间，部分解释」。按场景判是我的解释，预注册没写清。
>
> 3. 四类陷阱
> - 场景选择：只看三个已知有差的场景，不能外推到其他任务。
> - 数据泄漏：未发现，模型和输入都是跑时原样。
> - 指标误用（最大问题）：
>   - 钢琴 3 维误差两版相同（1.96），成功数却是 42 对 14，说明该指标没抓住钢琴的差异。真正有差的是进键深度（-1.51 对 -1.90）和目标键占比（1.03 对 0.65），脚本没有重算这两项。
>   - 按钮翻转效应最大（z 关闭 74–81%），成功数却没变差（30 对 27），z 偏差与成功数脱节。
>   - 中位数看不到书架 12 个失败局的长尾（误差约 5.96 cm）。
> - 事后选择：「三维和 z 各算一次」没说明按场景还是合并，钢琴 3 维差距为 0 时比例未定义，都是看了结果后的解释。书架 match 翻成 1 的 z 为 1.59，略低于预测的 1.6–2.0，可忽略。
>
> 一阶推理是否成立：基本成立。真实落点只取决于命令 u，与该输入无关；翻转后修正器换成 u'，新误差约等于翻转后模型在 u' 处的误差，即"落点减翻转后预测"，条件是误差随 u 平滑。它漏掉：pregrasp 落点改变 entry 输入的链式效应；重置后约 1.3 秒发命令那一刻整组输入的差异；命令几何和进键阈值效应；u' 可能超出手臂可达范围。
>
> 4. 能推翻我读法的实验
> - 做预注册里提议的 2×2 仿真：钢琴 60 局，walk 版强制输入 0，match 版强制输入 1，直接比成功数。成功数基本不动才算证实不是主因；match 强制 1 后明显回升则推翻。
> - 另做离线检查：对三个场景重算进键深度和目标键占比在翻转下的变化。
>
> 结论：支持。钢琴的主因不是这个输入；书架只部分解释（z 约一半多，3 维 12–35%）。保留意见：一是这只是一阶离线推断，不是仿真证据；二是指标没覆盖钢琴的真正失败维度。因为按钮翻转效应最大却没变差，"不解释误差"比"不是主因"更难成立，建议措辞用"一阶上不能解释钢琴的成功数差"。

### 对复核的回应（2026-12-01）

- **钢琴的按键深度：** 钢琴上指尖 z 偏差就是按键深度的不足。eval.txt 里"tip z landed − predicted"和"entry tip depth"在钢琴上数值相同、符号相反：walk 1.51 / −1.51，match 1.90 / −1.90。所以表里钢琴的 z 一列已经是深度。
  - 一阶下，原地版改成 1 只让深度加深约 0.06 cm，而差距是 0.39 cm。
  - 按下比例（0.65 vs 1.03）是阈值量，一阶估计算不出来，只能靠仿真。
- **按场景判定：** 预注册确实没写明，是看了结果之后的解释；条目里已经把三维和 z、三个场景全部列出。
- **措辞：** 采纳复核的说法，结论写成"一阶上不能解释钢琴的成功数差；书架部分解释"。
