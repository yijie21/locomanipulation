# selfbench_v2_seen_test_20261128：自建基准测试局，真实感知版——自身模型 D2 对直接发命令

> 预注册（2026-11-28 写，测试局感知和运行之前提交）。前一条：`selfbench_v2_test_20261128`（同一批测试局，完美的一眼：A 47 / 120，RD2 67 / 120，判据成立）。设计：`design/selfbench_design_20261127.md` 第 15 节。

## 问题

把"完美的一眼"换成机器人自己的一眼（Isaac 头部相机彩色 + 深度，SAM 3 按指令里的物体名分割，深度得点云，GraspGen-X 出 Dex3 抓取）以后，自身模型 D2 纠正伸手命令（RD2）是否仍比直接发命令（A）抓起得多？

## 做法

- 局：同一批 v2 测试局 120 局（`episodes/test.jsonl` md5 13f640064d63639aa6ef476ed2064d91），两档各 60。这批局只跑过完美的一眼那一条（A、RD2），这一版的感知规则是在开发局上定的。
- 感知（两组相同，每局只算一次）：`sb_lookstate.py`（机器人在起点站稳 1 s）→ `sb_look_isaac.py`（1280×720 路径追踪）→ `sb_look_seg.py`（SAM 3，门槛 0.1，指令短语按类型转、5 类用开发局定的叫法；点云 = 掩码收一圈后的有效深度，去掉离中值 0.3 m 以外的点）→ `grasps_graspgen.py`（GraspGen-X unitree_g1，500 个，按分数排）。找不到目标或点太少 → 该局两组都"no grasp"判失败。
- 运行：同 `selfbench_v2_test_20261128`（站位、正前方中间点、里程计、成功 = 45 s 内比放稳的位置高 5 cm），只多 `SB_CLOUD=cloud_seen`，输出在 `outputs/selfbench_20261127/bench_test_seen/`。冻结代码副本 `asrun_seen`（md5 见"冻结"）。

## 开发局上的数（60 局，用来定感知规则，不作结论）

- 感知：找到 55 / 60，其中 50 个是目标（和真值分割 IoU > 0.5）、5 个是干扰物；点云中心离目标中心中位数 2.95 cm。
- A 17 / 60（28 %），RD2 34 / 60（57 %）；逐局 RD2 多 19、少 2，McNemar p 0.0002。手的中位误差 5.0 / 1.7 cm。

## 预测

| 量 | 预测 |
|---|---|
| 感知找到目标（有抓取）的局 | 100–115 / 120；其中找对目标 90–110 |
| A | 24–46 / 120（20–38 %） |
| RD2 | 56–80 / 120（47–67 %） |
| RD2 − A | +15 到 +40 |
| 手的中位误差 | A 4–7 cm，RD2 1.3–3 cm |

- 中高档的差比中低档大（和完美的一眼、开发局一样）。

## 判据

1. 主判据（合计，按局配对）：RD2 − A ≥ +10 局，并且精确 McNemar p < 0.05 → "真实感知下自身模型仍胜过直接发命令"。
2. +1 到 +9 局，或 p ≥ 0.05 → 没证明；≤ 0 → 有害，先查。
3. 分档、感知成败只描述。
4. 有效性：两组都 120 行，且每局两组用同一个抓取文件（感知只算一次）；感知流程有局没跑完 → 先修，这次不报。

## 冻结

- 2026-11-28，测试局这一版的感知和运行都还没开始。
- 代码：`outputs/selfbench_20261127/asrun_seen/repo`（scripts/、src/ 副本，assets、configs、outputs、third_party 为链接），CODE_MD5 md5 fd248a9f646b7044c5d1c45242f02875；感知规则所在的 `sb_look_seg.py` md5 77016722c66c84e17497d845ca639174（门槛 0.1、PHRASES）。运行前核对。
- D2 model.pt md5 7f5af904c3160e113e948071f5b1532c；模板 data3/data/all.npz 96fd12bf…；test.jsonl 13f640064d63639aa6ef476ed2064d91。
- 命令：从冻结副本依次跑 `sb_lookstate.py`（两段并行）、`sb_look_isaac.py`（SIMPLE 的 Isaac）、`sb_look_seg.py`、`grasps_graspgen.py`（输出 `bench_test_seen/cloud_seen`）；然后 `SB_REPO=<asrun_seen/repo> SB_EPISODES=<test.jsonl> SB_BENCH_OUT=<bench_test_seen> SB_LAST=119 SB_CLOUD=cloud_seen sb_dev.sh A 4 --method direct` 和 RD2（同上加 D2 的 --correct 参数），两组并行各 4 路；`sb_eval.py <bench_test_seen>/rows A RD2`。

## 运行

## 结果（贴原始输出，不转述）

## 意外

## 结论与下一步

## 独立复核
