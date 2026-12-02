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

- 2026-11-29 用户："按推荐来，停掉这个任务"。BendPickAndPlaceTeleop 不写预测、不跑测试局；原因见"开发局"一节（SIMPLE 的判据太松、16 s 赶不上、难点在放）。本条的测试结果只有 BendPickTeleop。

## 开发局

### BendPickTeleop（`simple_dev3_vastgpu_20261129`，hard 档位置 30–39，工作区代码，只描述）

- 准备：look 10 / 10 找到目标（IoU 0.97–0.98），抓取 10 个文件，路线 0（这个任务没有障碍，同 BendPickMP）。
- 官方 16 s：A 8 / 10（成功时刻 11.3–12.9 s），RD2 10 / 10（11.3–13.8 s），RD2 多 2、少 0；手掌误差 A 2.0–7.0 cm，RD2 0.3–1.6 cm。
- A 在开发局上比预测高（8 / 10）；预测不改。


### BendPickAndPlaceTeleop（`simple_dev4_vastgpu_20261129`，hard 档位置 30–39，子代理接通放置阶段，只描述）

- 放置阶段（`simple_bench.py` 的 `place_phase()`，只对这个任务开）：抓起后把盒子的底提到篮子上方 8 cm，降到 2 cm，张手，退开，再看 1.5 s；篮子位置用开局一眼里 SAM 3 找的 "basket"（10 / 10 找到，没有用仿真里的位置）；放的那几下不经自身模型。回归：TabletopGrasp 30、31 号两局和以前的 A 逐位相同。
- 开发局 10 局（行 `rows/{A,RD2}_final.jsonl`，我重数过）：抓起 A 9、RD2 10；45 s 成功 A 10、RD2 10；官方 16 s A 3、RD2 1；最后盒子真在篮子上 A 4、RD2 6。
- 为什么这个任务量不出自身模型的作用：
  - SIMPLE 的判据很松：3 号局开局时盒子就压进篮子 2–4 mm，0.04 s 就算成功（两组都是）；A 的 9 号局抓的时候把盒子推进了篮子，没抓起也算成功；张手后判据在 9 / 10（A）、10 / 10（RD2）局上成立过，但其中 6 局（A）、4 局（RD2）最后盒子并不在篮子上。所以 45 s 两组都是 10 / 10。
  - 官方 16 s 赶不上：抓起到 14.4 s 左右，张手在 20 s 左右；官方成功只有上面两种"白送"的局，加 A 的 6 号局（15.98 s）。
  - 放不准：合手时盒子在手里挪了约 5 cm、斜了 5–19°；张手后斜的盒子从篮沿翻下，或者拇指还贴着盒子、抬手时把它带走。
- 我的判断：这个任务按 SIMPLE 自己的判据量的是判据的松紧和放的那一段，不是抓之前那一下伸手；抓起这一步和 BendPickTeleop 是同一个动作，已经量过。测试局先不跑，等用户定。

## 冻结

- 2026-11-29，BendPickTeleop 测试局的准备和运行都还没开始。
- 代码：`outputs/simple_newtasks_20261129/asrun/repo`（scripts/、src/ 副本，assets、configs、outputs、third_party 为链接），CODE_MD5 md5 705cd8b34b9c07d1a4af2071c417368b；冻结时工作区里另一项（BendPickAndPlaceTeleop 的放置阶段）正在开发，所以核对了冻结副本：开发局 34、36 号两局 A 和 RD2 从冻结副本重跑，成败、手掌误差、成功时刻逐位相同。
- 命令（从冻结副本）：测试树 `outputs/simple_eval_20261112` 上 `blind.py look BendPickTeleop --only 0..29`、`grasps_graspgen.py cloud_blind --only BendPickTeleop`、`blind.py run`（桌沿）、`look_frame.py`；然后 A、RD2 各 30 局（RD2 同开发局的 --correct 参数），一组一路，并行。

## 结果（贴原始输出，不转述）

### BendPickTeleop（测试局 30 局，`outputs/simple_newtasks_20261129/test/`）

```
[2026-11-29T06:12:51Z] start (registered 5367f4b4, frozen 67fc1929)
[2026-11-29T06:14:41Z] look exit 0 30 clouds
[2026-11-29T06:15:00Z] grasps exit 0 30 files
[2026-11-29T06:19:27Z] table edge exit 0
[2026-11-29T06:21:04Z] look_frame exit 0
[2026-11-29T06:27:10Z] A 30 rows, RD2 30 rows
[2026-11-29T06:27:10Z] done
rows A 30 RD2 30 | same episodes True
success_official: A 22/30, RD2 30/30, diff +8; RD2 only 8, A only 0, exact McNemar p 0.007812
success_45: A 22/30, RD2 30/30, diff +8; RD2 only 8, A only 0, exact McNemar p 0.007812
 level 0 official A 8 RD2 10
 level 1 official A 8 RD2 10
 level 2 official A 6 RD2 10
palm median cm A 2.43 RD2 0.5 | fell A 0 RD2 0 | t_success median A 11.86 RD2 12.030000000000001
same grasp score per episode: True
```
- 冻结副本核对通过；日志里没有报错。

## 意外

- BendPickTeleop 的 A 远高于预测：官方 22 / 30（预测 5–15）。BendPickMP 上 A 45 s 只有 10–11 / 30；这个任务桌子抬高 0.4 m、机器人站在地上，A 的手掌误差中位数 2.43 cm，比 BendPickMP 小，多数局直线伸手就够准。开发局（8 / 10）已经露出这一点，预测按登记没改。
- RD2 − A = +8，正好在判据线上。

## 结论与下一步

- BendPickAndPlaceTeleop：用户 11-29 决定停下，测试局没跑。开发局的接通代码（`place_phase()`，默认只对这个任务开）留在工作区，不影响其他任务。

- BendPickTeleop：判据 1 成立——官方 16 s RD2 30 对 A 22，+8，多 8、少 0，精确 McNemar p 0.0078；45 s 相同（成功都在 16 s 内）。三档各自 10 / 8、10 / 8、10 / 6。手掌误差中位数 A 2.43、RD2 0.50 cm；成功时刻中位数 A 11.9、RD2 12.0 s。
- 预测：RD2（18–30）、差（+8 到 +22）在区间内；A（5–15）出了上沿。

## 独立复核

- 2026-11-29 独立复核（BendPickTeleop 部分，子代理，只读，`outputs/simple_newtasks_20261129/test/review.md`）：判据 1 成立（RD2 30 对 A 22，多 8、少 0，精确 McNemar p 0.0078，自己重算），判据 3 成立，没有使结果作废的问题；+8 正好在线上。预测和判据在 5367f4b4、67fc1929 和现在的条目里相同；67fc1929（06:12:33）早于测试开跑（06:12:51）；CODE_MD5 一致。LIFT 0.08、LIMIT_S 16 s（800 步 × 0.02 s）、PICK_TASKS 追加在末尾，都核对过。测试局只用了 levels 0–2 的 0–29，开发局只用了 hard 档 30–39；两组每局抓取、点云、起点相同。冻结副本核对对本任务足够；BendPickAndPlaceTeleop 要在放置阶段定稿后重新冻结，并复现一局完成放置的开发局。
- 复核指出：第一次提交（06:04:12）并不早于所有开发局输出——BendPickTeleop 开发局的开局一眼和点云（06:02–06:04）早于它；开发局的成败（A、RD2，06:06–06:10）都在它之后。所以"写在开发局结果之前"只对成败成立，照实记在这里。45 s 一列和官方一列相同，不是独立的证据（每局在 13.7–16.8 s 结束）。
