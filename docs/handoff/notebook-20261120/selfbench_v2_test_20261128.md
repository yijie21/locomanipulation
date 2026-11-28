# selfbench_v2_test_20261128：自建基准（v2，完美的一眼）测试局上，自身模型 D2 对直接发命令

> 预注册（2026-11-28 写，测试局运行之前提交）。基准设计：`design/selfbench_design_20261127.md`（第 13、14 节是开发过程和 v2 的定稿）。

## 问题

自建基准（Isaac/MuJoCo，ArtVIP 客厅和厨房，SimReady 物体，G1 + Dex3，ScaleBFM）上，开局看一眼、靠腿部里程计走到站位、一次伸手抓起：用自身模型 D2 纠正伸手命令（RD2），是否比直接发命令（A）抓起得多？

## 做法

- 局：v2 测试局 120 局（`outputs/selfbench_20261127/episodes/test.jsonl`，中低、中高两档各 60；md5 见"冻结"），每局一个房间、一个放置面、一组物体、一个起点，都由物理（MuJoCo 放 1 秒不动）和开局一眼（Isaac 头部相机 1280×720 看得到目标）把关后留下。测试局生成后没有任何方法在上面跑过。
- 设置（开发局上定的，测试局上不改）：站位面向放置面正面，骨盆离正面 ≥ 0.15 m、抓取在骨盆前 ≥ 0.30 m；所有方法先到"正前方中间点"（正面外 0.10 m、比预抓取高 0.02 m，原样发送），再预抓取、伸入、合手、抬起；走路只靠腿部里程计（`walk_to` face travel），到站后不再看；成功 = 目标在 45 s 内比放稳的位置高 ≥ 5 cm。
- 感知（这一版）："完美的一眼"：目标位姿读仿真，抓取用 Dex3 验证过的那批（`sb_prep.py`），按运行时规则在站位朝向下选第一个可取的。两组相同。
- 组：A（`--method direct`）；RD2（`--correct` D2，规则 R，手掌点，纠正预抓取和伸入两下）。D2：`selfmodel_simpledata2_vastgpu_20261128`（SIMPLE val 1.592 cm）。
- 运行：冻结代码副本（`outputs/selfbench_20261127/asrun_test`），`sb_dev.sh` 指向测试局，8 路仿真，`NUMPY_MADVISE_HUGEPAGE=0`。评估 `sb_eval.py rows A RD2`。

## 开发局上的数（v2，60 局，用来定设置，不作结论）

- A 22 / 60（中低 15 / 30，中高 7 / 30），手离抓取点中位数 6.2 cm；RD2 32 / 60（18 / 30，14 / 30），2.6 cm；逐局 RD2 多 13、少 3，McNemar p 0.021。

## 预测

| 组 | 中低（60） | 中高（60） | 合计（120） | 手的中位误差 |
|---|---|---|---|---|
| A | 24–36 | 9–21 | 36–54（30–45 %） | 5–9 cm |
| RD2 | 30–42 | 22–36 | 54–74（45–62 %） | 2–5 cm |

- RD2 − A：合计 +10 到 +25 局；中高档的差比中低档大。

## 判据

1. 主判据（合计，按局配对）：RD2 − A ≥ +10 局，并且精确 McNemar 检验 p < 0.05 → "自身模型在自建基准（完美的一眼）上胜过直接发命令"。
2. +1 到 +9 局，或 p ≥ 0.05 → 没证明。≤ 0 → 有害，先查。
3. 分档只描述，不作判据。
4. 基准难度（描述）：A 的成功率是否在设计要求的 30–70 %，两档都不接近 0 或 100 %。
5. 有效性：两组都有 120 行、没有"no grasp"；任何一组有局缺失 → 先查，这次不报。

## 冻结

- 2026-11-28 14:10 UTC，测试局还没有任何方法跑过。
- 局：`episodes/test.jsonl` md5 13f640064d63639aa6ef476ed2064d91（候选 240：中低 26 局物体放不稳、7 局看不到目标；中高 18、24），开发局 `dev.jsonl` 23d1b179…。
- 代码：`outputs/selfbench_20261127/asrun_test/repo`（scripts/、src/ 副本，assets、configs、outputs、third_party 为链接），CODE_MD5 1633 个文件，md5 22aa63d489b3ba325a1f758642031c2e；运行前核对。工作树对应 git c96373e5 加之后未提交的改动（sb_* 的 v2、sb_eval、sb_dev 的测试参数、simple_bench 的 SelfBench 分支与正前方中间点、scmp_correct 的 SelfBench 兼容）。
- D2：`models_D2_s0/E3_ensemble_f1/model.pt` md5 7f5af904c3160e113e948071f5b1532c；模板 `selfmodel_simpledata_vastgpu_20261127/data3/data/all.npz` 96fd12bf…。
- 测试局的完美感知输入已从冻结副本生成（`bench_test/cloud_truth`，120 局，每局验证过的抓取至少 25 个）。
- 命令：A：`SB_REPO=<asrun_test/repo> SB_EPISODES=<test.jsonl> SB_BENCH_OUT=<bench_test> SB_LAST=119 sb_dev.sh A 4 --method direct`；RD2：同上加 `REACHWM_APPROACH=1 REACHWM_QFIX=1 REACHWM_FDVEL=1`、`--correct <D2> --correct-template <模板> --correct-rule R --correct-out <bench_test>/corr_RD2 --correct-arm-id 2`，两组并行各 4 路。

## 运行

## 结果（贴原始输出，不转述）

## 意外

## 结论与下一步

## 独立复核
