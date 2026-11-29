# simple_newtasks_20261129：SIMPLE 上两个没用过的任务——BendPickTeleop、BendPickAndPlaceTeleop——ScaleBFM 自身模型 D2 对直接发命令

> 2026-11-29 写。BendPickTeleop 的预测和判据写在它的开发局结果出来之前；BendPickAndPlaceTeleop 的"放进盒子"要先在开发局上接通，它的预测和判据在接通之后、测试局之前补，单独提交。测试局运行之前冻结代码、单独提交本条。

## 为什么

- 用户 11-29：SIMPLE 更新后不止 4 个任务，其余任务没用自身模型跑过；"按推荐来，先做这两个"。
- 选这两个：站着抓、短（11-27 定的"只测 SIMPLE 这类短任务"）。BendPickTeleop 是 BendPickMP 的遥操作版：桌子 0.4 m、目标远 3–5 cm、官方时限 16 s（800 步），BendPickMP 是 8 s——ScaleBFM 上 R_D 在 BendPickMP 45 s 内 30 / 30、成功时刻 11.7–13.7 s，8 s 赶不上，16 s 赶得上。BendPickAndPlaceTeleop：抓起后放进约 15 cm 外的篮子、松手，SIMPLE 判"在篮子里且手没碰"连续 2 步；自身模型只管抓之前的空手伸手（11-25 定的范围），放的那段两组相同。

## 做法

- 局：SIMPLE 官方测试局 levels 0–2 各 10 局（`dl/simple-eval` 本地包，和四个任务同一来源，解到 `outputs/simple_eval_20261112/x/<任务>/`）；开发局：各自没用过的 hard 档 10 局（`simple_dev3_vastgpu_20261129`、`simple_dev4_vastgpu_20261129`，位置 30–39）。
- 准备：和四个任务相同（blind.py look、GraspGen-X、blind.py run 的桌沿、look_frame.py；感知栏 sensor=rgbd）。
- 组：A（直接发命令）和 RD2（R_D，模型 D2 = `selfmodel_simpledata2_vastgpu_20261128/train/models_D2_s0/E3_ensemble_f1`，val 1.59 cm）；时序是现在的（不提速）；同一台机器、同一份冻结代码，逐局配对。
- 代码改动：`episodes.py` LIFT 加 BendPickTeleop 0.08 m（它的判据：0.1 m 抬升的 0.8）；`simple_bench.py` 的 PICK_TASKS 末尾加 BendPickTeleop、LIMIT_S 16 s；`scmp_correct.py` 的任务序号加两项；BendPickAndPlaceTeleop 的放置阶段（开发局接通后补说明）。

## BendPickTeleop：预测（开发局之前写）

- 参考 BendPickMP（vastgpu 测试局，ScaleBFM）：A 45 s 10–11 / 30，R_D 30 / 30。
- A：45 s 6–16 / 30，官方 5–15；RD2：45 s 22–30，官方 18–30；RD2 − A（官方）+8 到 +22。

## BendPickTeleop：判据

1. 主判据（官方时限 16 s，30 局按局配对）：RD2 − A ≥ +8，并且精确 McNemar p < 0.05 → "BendPickTeleop 上自身模型胜过直接发命令"。+1 到 +7 或 p ≥ 0.05 → 没证明；≤ 0 → 有害。
2. 45 s 同样的检验，只描述。
3. 有效性：两组各 30 行；同一局两组的起点、抓取文件相同。

## BendPickAndPlaceTeleop：预测和判据（开发局接通后、测试局之前补）

## 开发局

### BendPickTeleop（`simple_dev3_vastgpu_20261129`，hard 档位置 30–39，工作区代码，只描述）

- 准备：look 10 / 10 找到目标（IoU 0.97–0.98），抓取 10 个文件，路线 0（这个任务没有障碍，同 BendPickMP）。
- 官方 16 s：A 8 / 10（成功时刻 11.3–12.9 s），RD2 10 / 10（11.3–13.8 s），RD2 多 2、少 0；手掌误差 A 2.0–7.0 cm，RD2 0.3–1.6 cm。
- A 在开发局上比预测高（8 / 10）；预测不改。

## 冻结

- 2026-11-29，BendPickTeleop 测试局的准备和运行都还没开始。
- 代码：`outputs/simple_newtasks_20261129/asrun/repo`（scripts/、src/ 副本，assets、configs、outputs、third_party 为链接），CODE_MD5 md5 705cd8b34b9c07d1a4af2071c417368b；冻结时工作区里另一项（BendPickAndPlaceTeleop 的放置阶段）正在开发，所以核对了冻结副本：开发局 34、36 号两局 A 和 RD2 从冻结副本重跑，成败、手掌误差、成功时刻逐位相同。
- 命令（从冻结副本）：测试树 `outputs/simple_eval_20261112` 上 `blind.py look BendPickTeleop --only 0..29`、`grasps_graspgen.py cloud_blind --only BendPickTeleop`、`blind.py run`（桌沿）、`look_frame.py`；然后 A、RD2 各 30 局（RD2 同开发局的 --correct 参数），一组一路，并行。

## 结果（贴原始输出，不转述）

## 意外

## 结论与下一步

## 独立复核
