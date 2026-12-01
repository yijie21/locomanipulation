# targeted_latefirst_20261201：ScaleBFM 钢琴原地对齐版，把第一下命令推迟到走过去版同一局的发令帧，看原地偏弱是不是"重置后太早伸手"

> 预注册（2026-12-01 写，测试局运行之前）。

- 日期：2026-12-01
- 机器 / GPU：vastgpu，GPU 1，3 个仿真进程
- 代码版本：分支 selfwm 工作树（未提交）。
  - 新开关：`simple_bench.py` 的 `TG_FIRST_CMD_FROM`，默认关，md5 ee1b0827。
  - `tg_one.sh` 新增可选第 11 个参数，md5 040c2e43。
  - 新脚本：`scripts/experiments/targeted_latefirst_20261201/lf_run.sh`、`lf_eval.py`。
  - 测试局从冻结副本 `outputs/targeted_latefirst_20261201/asrun` 跑。
- 关联：targeted_matchstart_20261201（原地对齐 14 vs 走过去 42）、walkflag_offline_20261201（"走过路"输入一阶上解释不了钢琴）、TODO 39.12.3.2。
- 用户 12-01："做第一个，推迟第一下命令跑钢琴"。

## 为什么做

- 钢琴自身模型修正：原地对齐版 14/60，走过去版 42/60；直接发命令两版都是 0。
- 离线检查排除了"走过路"输入（一阶）。原地版第一下（pregrasp）的指尖误差已经明显更大（2.73 vs 2.06 cm），翻输入解释不了。
- 两版第一下命令的时机：
  - 原地版在重置后第 64 帧（约 1.3 秒）发出，60 局全一样；
  - 走过去版在第 240–362 帧发出（中位 292，走完路后约 0.3 秒）。
- 候选解释：重置后 1.3 秒身体还没稳下来，或者那一刻的身体状态和模型见过的不一样。

## 做法

- 起点和 targeted_matchstart 的原地对齐版完全相同：每局放到 targeted_dex1_20261130 走过去测试局的停步位姿，用那份 A 行的 `bel`。
- 新开关 `TG_FIRST_CMD_FROM=<targeted_dex1 的 RDT 行>`：第一下命令之前，原地站着多等（那一局走过去版发第一下的帧 − 64）个 50 Hz 周期，再进入照常的 0.3 秒命令前窗口。这样第一下命令在同一帧发出（最多差 1 帧）。
  - 只推迟第一下；之后的一切照旧。
  - 行里记 `first_wait`：等待周期数、等待前后的帧号和骨盆位姿。
- 三组，钢琴 test 0–59，ScaleBFM，Dex1，模型 D2：
  - late A：推迟，直接发命令；
  - late RDT：推迟，修指尖（自身模型）；
  - match RDT：开关关闭，重跑 targeted_matchstart 的原地对齐 RDT，用来核对开关关时逐局完全复现。
- 比较对象：targeted_matchstart 的 match（原地不推迟）和 walk（走过去）行，按（level, index）逐局配对，用精确 McNemar 检验。
- 冒烟（开发局 0、1，登记前已跑，结果我已看到）：
  - 推迟后第一下命令帧 − 走过去版的 = 0 和 +1；等待 240 / 221 个周期；骨盆漂移 0.56 cm。
  - 开关关时和以前的行逐局相同。
  - 这两局 late RDT 成功 0/2、match 0/2、walk 1/2。late 的第一下指尖误差中位数 3.08（match 2.97，walk 1.86），入键 z 偏差 1.91（match 1.87，walk 1.35）。
  - 只有 2 局，但方向是"推迟没用"。下面的预测已考虑这一点。
- 这批钢琴测试局 ScaleBFM 已经跑过多次（走过去、原地旧站位、原地新站位、原地对齐），这是又一次。本实验没有可调参数：等待长度完全由已有的行决定。

## 假设

原地版偏弱，是因为第一下命令在重置后 1.3 秒就发出，身体还没稳。推迟到和走过去版同一帧以后，原地版的成功数应接近走过去版。

## 预测（启动前写，首次启动后锁定）

- 机制：
  - late RDT 每局第一下命令帧 − 走过去版的 ∈ {0, +1}，60/60；
  - 等待周期 176–298；
  - 等待期间骨盆漂移中位数 ≤ 1 cm。
- 复现：match RDT 重跑和 targeted_matchstart 的行比，成功不同 0 局，各阶段误差不同 0 局。
- late A：0–3 / 60（原地不推迟 0，走过去 0）。
- late RDT：10–30 / 60，点估计 17。理由：
  - 冒烟两局的误差几乎没变；
  - 走过去版发命令时身体刚停步、还在动，却更准，说明"身体静不静"未必是关键。
- late RDT 第一下指尖误差中位数：2.4–3.0 cm（match 2.73，walk 2.06）。
- late RDT 入键 z 偏差中位数：1.7–2.0 cm（match 1.90，walk 1.51）。

## 判据（什么结果会让我放弃或修改假设）

- 时机是主因：late RDT ≥ 35，且 late 对 match 的逐局配对 p < 0.05。
  - 含义：原地偏弱来自重置后太早伸手。
  - 下一步：报告用户；之前所有原地结果（targeted_stancepick 等）都用的是 1.3 秒起手，由用户决定是否在书架、按钮上加等待重跑。
- 时机不是原因：late RDT ≤ 20，或 late − match ≤ +6 且 p ≥ 0.05。
  - 含义：排除"太早伸手"。剩下命令几何，以及模型在"没走过"一侧的偏差（walkflag 意外 2）。
  - 下一步：报告用户，不自行开新实验。
- 介于两者之间：部分解释，如实报告。
- 机制不过（帧差超出 {0, +1}，或开关关时复现不一致）：先查原因，不读成功数。

## 预测修订

## 结果（贴原始输出，不转述）

启动前的哈希（`outputs/targeted_latefirst_20261201/prereg_sha256.txt`）：

```
2026-12-01T05:47:52Z
bf529dea58fed1366be35b0467c632f9c78175495ad981fe26d1e4afbd057f76  /home/yijie/research-notebook/experiments/targeted_latefirst_20261201.md
ee1b082774cf723f3d99d5a7bf6cf654  /workspace/code/locomanipulation-selfwm/scripts/experiments/simple_eval_20261112/simple_bench.py
040c2e43206e149bda8b2c2eb25dd7d3  /workspace/code/locomanipulation-selfwm/scripts/experiments/selfmodel_rotcorr_20261201/tg_one.sh
be0f28037d720d13e8adb94ed0ab7ce8  /workspace/code/locomanipulation-selfwm/scripts/experiments/targeted_latefirst_20261201/lf_eval.py
eaa64e6478c6773a5b79a2498915999f  /workspace/code/locomanipulation-selfwm/scripts/experiments/targeted_latefirst_20261201/lf_run.sh
```

（run.log 里记的 entry md5 dcb1aa76 是同一个文件在启动时刻的 md5。）

运行记录（`outputs/targeted_latefirst_20261201/run.log`）：

```
[2026-12-01T05:47:52Z] start; entry md5 dcb1aa76
[2026-12-01T05:47:53Z] frozen: 1718 files, md5 19546b5c
[2026-12-01T05:50:43Z] late A exit 0
[2026-12-01T05:52:09Z] match RDT exit 0
[2026-12-01T05:52:45Z] late RDT exit 0
[2026-12-01T05:52:45Z] eval exit 0
[2026-12-01T05:52:45Z] DONE
```

评估（`python3 scripts/experiments/targeted_latefirst_20261201/lf_eval.py outputs/targeted_latefirst_20261201 outputs/targeted_matchstart_20261201`，`outputs/targeted_latefirst_20261201/eval.txt` 全文）：

```
== mechanism (PianoPress)
  late RDT first command frame - walk RDT's: min 0, max 1, counts {0: 27, 1: 33}
  late A: wait ticks min 176, median 226, max 298; ticks run = asked in 60/60; pelvis xy drift over the wait median 0.56 cm, max 0.56
  late RDT: wait ticks min 176, median 226, max 298; ticks run = asked in 60/60; pelvis xy drift over the wait median 0.56 cm, max 0.56
== reproduction (switch off)
  match RDT rerun vs targeted_matchstart's: 60 common, success differs 0, stage errors differ 0
== success (45 s)
  late  A  : 0/60
  late  RDT: 14/60 | pregrasp tip miss med 2.79 cm; entry tip z landed - predicted med 1.94 cm, entry tip depth med -1.94 cm, target key frac med 0.65
  rerun RDT: 14/60 | pregrasp tip miss med 2.73 cm; entry tip z landed - predicted med 1.90 cm, entry tip depth med -1.90 cm, target key frac med 0.65
  walk  A  : 0/60
  walk  RDT: 42/60 | pregrasp tip miss med 2.06 cm; entry tip z landed - predicted med 1.51 cm, entry tip depth med -1.51 cm, target key frac med 1.03
  match A  : 0/60
  match RDT: 14/60 | pregrasp tip miss med 2.73 cm; entry tip z landed - predicted med 1.90 cm, entry tip depth med -1.90 cm, target key frac med 0.65
== paired (exact McNemar)
  A: late only : match only = 0:0 (diff +0, p 1, n 60)
  A: late only : walk only = 0:0 (diff +0, p 1, n 60)
  RDT: late only : match only = 2:2 (diff +0, p 1, n 60)
  RDT: late only : walk only = 3:31 (diff -28, p 7.66e-07, n 60)
```

行：`outputs/targeted_latefirst_20261201/late/PianoPress_{A,RDT}.jsonl`、`outputs/targeted_latefirst_20261201/match/PianoPress_RDT.jsonl`；修正记录 `outputs/targeted_latefirst_20261201/late/corr_PianoPress_RDT`；日志 `outputs/targeted_latefirst_20261201/{late,match}/logs/`；冻结副本 `outputs/targeted_latefirst_20261201/asrun`（CODE_MD5）。

### 事后补充（看完结果后做，未预注册）

第一下和第二下命令那一刻，late RDT 和 walk RDT 的身体状态差（`outputs/targeted_latefirst_20261201/posthoc_state.txt`，脚本 `scripts/experiments/targeted_latefirst_20261201/posthoc_state.py`）：

```
== pregrasp (n 60), late - walk, median over episodes
  pelvis at command xy |d| cm 1.22, z cm -0.04, yaw deg 0.35
  goal (13 cm point) in the command's heading frame |d| cm 1.97, per axis cm [-1.48, -0.73, 0.0]
  hand at command (jaw0) |d| cm 2.61, per axis cm [0.38, -0.59, -2.44]
  joint angles |d| (29) median of per-episode max deg 23.88; joint speed |dq| max: walk 0.166, late 0.001 rad/s (median of per-episode max)
  largest median joint differences (index: deg) {21: 21.38, 19: -15.07, 22: 12.99, 11: -12.14, 6: -11.93, 24: 11.24}
== entry (n 60), late - walk, median over episodes
  pelvis at command xy |d| cm 4.54, z cm 0.24, yaw deg 2.30
  goal (13 cm point) in the command's heading frame |d| cm 6.04, per axis cm [-4.71, -2.04, 0.0]
  hand at command (jaw0) |d| cm 5.32, per axis cm [-3.94, -0.88, 0.48]
  joint angles |d| (29) median of per-episode max deg 25.39; joint speed |dq| max: walk 0.001, late 0.017 rad/s (median of per-episode max)
  largest median joint differences (index: deg) {22: -15.78, 12: 15.64, 6: -14.14, 24: -11.68, 19: -8.53, 3: -8.13}
```

关节编号（G1 29 自由度）：0–5 左腿，6–11 右腿，12–14 腰，15–21 左臂，22–28 右臂（伸手的是右手）。

## 意外

1. 推迟后几乎什么都没变：
   - 成功数 14 对 14，逐局只有 2 : 2 不同；
   - 第一下指尖误差 2.79 vs 2.73 cm；入键 z 偏差 1.94 vs 1.90 cm；按下比例中位数 0.65 vs 0.65。
   - 多站 3.5–6 秒，对这两下命令的结果几乎没有影响。
2. 等待期间骨盆漂移 60 局全是 0.56 cm（中位数 = 最大值）：重置后站着的身体，不管放在哪，都以同样方式沉降。
3. （事后补充，未预注册）第一下命令那一刻，两版身体姿态差得很多：
   - 关节角逐局最大差的中位数是 24°：右肩俯仰 +13°、右肩偏航 +11°、右髋俯仰 −12°，左臂腕部 15–21°。
   - 原地版的手比走过去版低 2.4 cm。
   - 走过去版身体还在动（关节速度最大 0.17 rad/s），原地版完全静止。
   - 到第二下（入键）时，两版骨盆位置差 4.5 cm，目标相对身体差 6 cm。
   - 也就是说，走完路停下的全身姿态和重置后的站姿不同，推迟并没有改变这一点。

## 结论与下一步

- **机制和复现都过关：**
  - 推迟后第一下命令帧 − 走过去版的：60 局里 0 帧 27 局、+1 帧 33 局；
  - 等待 176–298 个周期；
  - 开关关时重跑和以前的行逐局相同（成功 0 局不同，阶段误差 0 局不同）。
- **结果落在判据的"时机不是原因"一侧：** late RDT 14/60，late − match = 0（2 : 2，p = 1），≤ 20 且 ≤ +6。late 对 walk 仍是 3 : 31（p 7.7e-7）。
  - 结论："重置后太早伸手"不是钢琴原地偏弱的原因。
  - late A 0/60，和以前一样。
- **和预测比：**
  - 成功数 14 在 10–30 区间内，低于点估计 17；
  - 第一下误差 2.79 落在 2.4–3.0 内；z 偏差 1.94 落在 1.7–2.0 内；
  - 机制、复现、late A 都在预测内。
- **证据强度：** 钢琴 test 60 局，一次确定性仿真，逐局配对。
- **其他可能的解释：**
  - 推迟期间身体保持重置后的站姿，所以这次只排除了"时间短"，没有排除"重置站姿本身"。
  - 事后比对显示，两版在命令那一刻的全身姿态差很多（关节最多差约 24°，手低 2.4 cm），第二下时目标相对身体还差 6 cm。这只是线索，没有检验。
- **四类陷阱：**
  - benchmark 选择：只跑了钢琴。这是用户选的，也是差距最大的场景；书架、按钮没测。
  - 数据泄漏：不涉及训练。
  - 指标误用：成功（45 秒）和事先登记的指尖量都报了，口径和 targeted_matchstart 相同。
  - 事后挑选：没有可调参数；姿态比对是看完结果后做的，已标明"未预注册"，不作为结论。
- **剩下的候选：**
  1. 命令那一刻的全身姿态（走完路停下 vs 重置站姿）和由此带来的命令几何差。
  2. 模型在"没走过"一侧的偏差（walkflag 意外 2；一阶上解释不了钢琴）。
- **可选的下一步（等用户定，不自行开）：**
  - 原地起点不只对齐骨盆，也把全身关节放到走过去版停步时的姿态，钢琴 60 局。这能直接检验候选 1。
  - 或者到此为止，把"原地偏弱"记为原因未明，不再追。

## 独立复核

复核方式：一个独立 agent（general-purpose）。它拿到的是不含结论的条目快照（含预测、判据、原始结果、事后补充）、代码路径和输出路径。原文：

> **评审结论（中文，独立复核，未改任何文件、未跑仿真）**
>
> **一、开关是否做到了条目所说**
> - 代码（`simple_bench.py` 第 1011–1017 行）：`first_wait` 只在 `reach()` 里、`"first_wait" not in row` 时执行一次。它在 `rec.start` 和 0.3 秒命令前窗口之前，用 `m.tick()` 站着空转 `f_cmd(走过去行) − 64` 个周期。开关要求 `TG_START_AT_STANCE`，而且 `tg_one.sh` 只有传第 11 个参数才设它。逻辑与条目一致。
> - 冻结副本：`asrun/repo/.../simple_bench.py` 的 md5 是 ee1b0827，与登记哈希、工作树一致，`tg_one.sh` 的 md5 也是 040c2e43。
> - 我自己用 Python 复核：
>   - 60 局都有 `first_wait`，`k_after − k_before == ticks`。
>   - 等待周期 176–298，中位 226.5。
>   - 第一下命令帧减走过去版的差：0 有 27 局，+1 有 33 局。
>   - 骨盆漂移很小，与 eval.txt 的 0.56 cm 同量级。
> - 开关关的复现：match 重跑与 targeted_matchstart 的行相比，成功数都是 14，逐局无差异，复现有意义。`lf_run.sh` 里 match RDT 没传第 11 个参数，这是对的。
> - 小隐患：`FIRST_CMD_BASE=64` 写死。match 行的第一下命令帧确实全是 64，这次没问题。
>
> **二、数字与判据**
> - 14/60（late RDT）、14/60（match）、42/60（walk）、late A 为 0，我都从 `success_45` 复现了。
> - 配对检验也复现了：
>   - late 对 match 是 2:2，p=1。
>   - late 对 walk 是 3:31，p=7.7e-7。
> - 预测对照：
>   - 机制预测全中。
>   - late A 0，在 0–3 内。
>   - late RDT 14，在 10–30 内，但低于点估计 17。
>   - 指尖误差 2.79，在 2.4–3.0 内。
>   - 入键 z 偏差 1.94，在 1.7–2.0 内，接近上沿。
> - 判据：late RDT=14 ≤ 20，且 late−match=0 ≤ +6、p=1。两条都满足，落入"时机不是原因"分支，没有歧义。
>
> **三、四类陷阱**
> - 基准选择：只用钢琴一个任务、test 0–59，是按用户指令做的。但这批 test 局已被反复使用，冒烟用了 dev 0、1，条目已披露。没有可调参数，选择性风险不大。
> - 数据泄漏：等待长度取自走过去版 RDT 行的 `f_cmd`，起点取自 A 行的 `bel`。两者都不含本组结果，没有泄漏。
> - 指标：`success_45` 与前几个实验一致。指尖误差中位数是对所有局（含失败局）统计，只能当辅助。
> - 事后选择：posthoc_state 未预注册，且是看完结果才做的。它给了线索，但不能支持任何结论。
>   - 走过去版发命令时关节速度还有 0.166 rad/s，late 是 0.001，所以"身体静不静"不是关键，这点与预测一致。
>   - 但手位置差 2.6 cm（pregrasp）、关节角中位最大差约 24°，说明两版的姿态不同。
>   - 这个差异混了姿态历史（走过路后的腿、腰、臂形态）、目标在朝向系里的偏移和模型输入分布，不能拆开归因。
>   - 该部分只能称为线索。
>
> **还有一点：** 配对结果只显示成功局没变，没有给出新的机制证据。late 和 match 的 2:2 对调说明系统对微小扰动很敏感（这个仿真是确定性的，但会混沌式翻转）。这就是 14 的噪声底，不应把 14→14 读成"精确不变"。
>
> **四、可能推翻"推迟没用"的实验**
> 本实验只去掉了"重置后经过的时间"，没有去掉"没走过路"的状态。所以更准确的结论是：单独拉长静止时间不够。"原地偏弱与重置后太早无关"只在这个意义上成立。
>
> 1. 状态注入：把走过去版第一下命令那一刻的完整 qpos/qvel（含腿、腰、臂姿态）写入原地版，再发同样命令。
>    - 若成功回到约 40，说明姿态或动力学状态是原因，时机不是。
>    - 若仍约 14，说明问题在命令几何或模型输入的其他部分。
>    - 这个实验最直接，但要保证 qvel 与控制器内部状态（步态相位、滤波器）也一起恢复。
> 2. 反向测试：走过去版走完后再多等 2–4 秒才发第一下命令。
>    - 若成功数不降，等待时间确实无关。
>    - 若成功数降，说明"刚停步"本身是有利状态，对原地版有新的解释。
> 3. 先走一小段（如 0.5 m 往返）再回到同一停步位姿，然后用与走过去版相同的帧发命令。这能把"走过路的姿态历史"与"是否真位移"分开。
>
> **判定：**
> - "推迟第一下命令没有帮助"：支持（条目内证据充分，落入预注册分支）。
> - "原地偏弱不是因为重置后太早伸手"：支持（狭义：时间因素）。
> - 更宽的"问题不在状态而在命令几何"：证据不足。要靠上面的实验 1 或 3 才能判断。

### 对复核的回应（2026-12-01）

- **措辞：** 采纳复核的收窄说法。结论是"单独拉长重置后的静止时间不能补回差距"，不是"状态无关"。条目结论中"剩下的候选 1（全身姿态）"保持为未检验的线索。
- **14 → 14 不是"精确不变"：** 同意。2 : 2 的对调就是这个场景对小扰动的敏感度。
- **FIRST_CMD_BASE 写死：** 本次所有原地行的第一下帧都是 64，评估里也逐局核对了帧差。将来复用这个开关前要先确认基数。
- **下一步：** 复核提的三个实验（注入走过去版的全身状态、走过去版多等几秒、先走一小段再回原位）都需要用户批准，写进 TODO，不自行开。
