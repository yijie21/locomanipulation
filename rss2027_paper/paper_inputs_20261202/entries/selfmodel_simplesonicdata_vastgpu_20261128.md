# selfmodel_simplesonicdata_vastgpu_20261128：在 vastgpu 上从头给 SONIC 采 SIMPLE 原地数据、训自身模型 D_S（为 SONIC 版统一方案）

> 预注册（2026-11-28 写，采集开始之前提交）。

## 为什么

- 用户 11-28："按推荐来，在这台机器上从 0 开始做，不要从另一台 mac 上拷贝了"——做 SONIC 版的统一方案（ScaleBFM 版：`selfmodel_unified_20261127`、`selfmodel_unified_f1_20261128`），需要 SONIC 的自身模型。这台机器上没有 SONIC 的数据和模型，只有脚本；SONIC v1.1 的策略和规划器在 `third_party/GR00T-WholeBodyControl/gear_sonic_deploy`。
- 配方照 `selfmodel_simplesonicdata_20261126`（H20b，11-26）：只采原地，停稳 5 cm/s（用户 11-26 批准），最多等 6 s，参考保持 7.5 s；data3 式 3 万次、data3b 式 1.5 万次重置。那一次：data3 跟丢 10.1 %、摔倒 49 次，data3b 跟丢 12.7 %、摔倒 53 次，可用单手段 60 441；D_S 的 SIMPLE val 3.517 cm，frac 1.0 对 0.3 是 0.833。之后在 SIMPLE 上 A 30 / 120 → R_D 36 / 120（45 s，p 0.71），没测出差别。

## 做法

- 代码：ScaleBFM 采集的冻结副本 `outputs/selfmodel_simpledata_vastgpu_20261127/asrun/repo`（CODE_MD5 每片开跑前核对）；其中 `sc_collect.py` md5 7b011795，和 11-26 SONIC 采集用的同一版。场景用副本自己的 `outputs/scene/simple_g1_sonic`。
- 采集：`sc_collect.py drive --controller sonic --no-walk --settle-v 0.05 --settle-max-s 6 --hold-s 7.5`，`REACH_SONIC_NETS=allcpu REACH_SONIC_THREADS=1`，起始扰动和参考延迟用 sc_collect 给 SONIC 的缺省（0.005 rad、4 帧），重置号和种子照 11-26（data3 140 000 000 / 142 000 000，data3b 141 000 000 / 143 000 000），12 片，每片一个进程一个线程，`NUMPY_MADVISE_HUGEPAGE=0`。开发时实测（2 个进程）：data3 9.7 s / 次，data3b 14.5 s / 次。
- 训练：照 11-26 的 ssd_train（mid 文件 `--backend sonic`、FDVEL 关；mid 检查、划分检查；train3b `t3b_train.py` E3_ensemble seed 0，frac 1.0 和 0.3，FDVEL 开），GPU 1；评估 `sd_eval.py`。输出 `outputs/selfmodel_simplesonicdata_vastgpu_20261128/`。

## 预测

- 采集：data3 跟丢 8–14 %，data3b 跟丢 10–15 %，摔倒各 ≤ 0.5 %；可用单手段 55 000–66 000；12 片约 12–16 h。
- D_S：SIMPLE val（data3 val 全部伸手）3.2–3.9 cm；frac 1.0 对 0.3 在 0.78–0.88。

## 判据

| 结果 | 结论和下一步 |
|---|---|
| merge / check 不过，或可用段 < 15 000、摔倒加跟丢 > 40 % | 停下查清，不训练 |
| SIMPLE val ≤ 4.5 cm | 这个 D_S 用于 SONIC 版统一方案（另写预注册：开发局检查、提速档位、测试局） |
| SIMPLE val > 4.5 cm | 模型没学好，先查数据和训练，不进统一方案 |

## 冻结

- 2026-11-28，采集还没开始。
- 代码：`outputs/selfmodel_simpledata_vastgpu_20261127/asrun/repo`，CODE_MD5 md5 95ea2d90dc363cf15a6abb712d090f20（采集每次启动前核对）；本条脚本 `scripts/experiments/selfmodel_simplesonicdata_vastgpu_20261128/`：ssv_collect.sh md5 03322f98，ssv_train.sh md5 beb048cf（随本次提交）。
- 命令：`ssv_collect.sh 12 0 11`，全部片退出码 0 后 `ssv_collect.sh finish 12`；`ssv_train.sh` 同时启动，等 `logs/finished` 后做 mid、检查、训练（frac 1.0 和 0.3 并排，GPU 1）、评估 1。

## 运行

```
2026-11-28T15:50:59Z start shards 0-11 of 12 (SONIC, data3 30000 / data3b 15000 resets), code 95ea2d90
2026-11-29T17:21:00Z data3: 2 of 2 checks passed
2026-11-29T17:23:06Z data3b: 2 of 2 checks passed
2026-11-29T17:23:06Z finished
2026-11-28T15:50:59Z wait for the collection
2026-11-29T17:24:02Z data3: checks passed
2026-11-29T17:24:02Z data3b: checks passed
2026-11-29T17:24:02Z mid
MID CHECKS PASS
MID CHECKS PASS
2026-11-29T17:24:46Z mid check
  FDVEL on, 3000 sampled starts vs the source rows: joint velocity max |d| 4.17e-07 rad/s, angular velocity max |d| 1.11e-07 rad/s; 96 columns replaced, the other 182 equal to FDVEL off: True
  child with REACHWM_FDVEL=1: data.load ran (k0 >= 3), its x0 byte equal to fdvel_x0 here: True
MID FDVEL CHECK PASS
2026-11-29T17:25:34Z split check
SPLIT CHECK PASS
2026-11-29T17:26:12Z train (registered: frac 1.0 and 0.3)
0, 6929 MiB, 0 %
1, 2 MiB, 0 %
2026-11-29T17:26:12Z train D seed 0 frac 1 on GPU 1 (FDVEL 1): pid 1352524
2026-11-29T17:26:37Z train D seed 0 frac 0.3 on GPU 1 (FDVEL 1): pid 1353126
E3_ensemble frac 0.3: best val median 4.047 cm (325.9 s) -> /workspace/code/locomanipulation-selfwm/outputs/selfmodel_simplesonicdata_vastgpu_20261128/train/models_D_s0/E3_ensemble_f0.3
E3_ensemble frac 1.0: best val median 3.384 cm (320.0 s) -> /workspace/code/locomanipulation-selfwm/outputs/selfmodel_simplesonicdata_vastgpu_20261128/train/models_D_s0/E3_ensemble_f1
2026-11-29T17:32:27Z eval 1
SIMPLE val (data3 val, all, kept): D 3.487 cm [3.349, 3.644] (n 2219, 1658 resets); learning curve D / D_f0.3 0.818 (0.7819835529201193, 0.8465410606152692); test_iid: D 3.286741256713867, curve 0.8330113320327595
2026-11-29T17:33:14Z done
```

## 结果（贴原始输出，不转述）

```
30000 resets (0 walked first, 9950 drew a walk); wall 21.6 s/reset median, 22.0 mean
  in place  : 30000 resets, fell 0.2 %, lost 10.0 % (during the walk 0.0 %), fell+lost 10.2 %, wall 22.0 s/reset
  data: 41726 segments (2253 fell/lost); settled_end 81.3 %
  data_both: 20782 segments (1588 fell/lost); settled_end 73.9 %
15000 resets (0 walked first); wall 28.6 s/reset median, 29.0 mean; rel targets that fell back to a table draw 94
  all       : 15000 resets, fell 0.3 %, lost 12.5 %, fell+lost 12.8 %
  in place  : 15000 resets, fell 0.3 %, lost 12.5 %, fell+lost 12.8 %
  data (one hand, no detour): 33720 segments, kept (not fell, settled) 28262
models [('D', '/workspace/code/locomanipulation-selfwm/outputs/selfmodel_simplesonicdata_vastgpu_20261128/train/models_D_s0/E3_ensemble_f1'), ('D_f0.3', '/workspace/code/locomanipulation-selfwm/outputs/selfmodel_simplesonicdata_vastgpu_20261128/train/models_D_s0/E3_ensemble_f0.3')]; device cuda; FDVEL True

== data3 val: 2219 kept segments from 1658 resets
  all | all: all  n 2219 (1658 resets)
    position cm, median: direct 11.73 [11.22, 12.17] | D 3.49 [3.35, 3.64] | D_f0.3 4.26 [4.11, 4.51]
    position cm, p90:    direct 22.93 [22.22, 23.49] | D 10.23 [9.66, 10.81] | D_f0.3 11.69 [11.06, 12.24]
    attitude deg, median: direct 31.34 [30.09, 33.23] | D 9.05 [8.61, 9.43] | D_f0.3 11.29 [10.85, 11.80]
    learning curve D / D_f0.3: 0.818 [0.782, 0.847]
  first | all: all  n 1276 (1276 resets)
    position cm, median: direct 11.29 [10.71, 11.81] | D 2.76 [2.61, 2.92] | D_f0.3 3.29 [3.11, 3.52]
    position cm, p90:    direct 22.91 [22.06, 23.78] | D 9.19 [8.55, 9.78] | D_f0.3 10.31 [9.65, 11.15]
    attitude deg, median: direct 29.08 [27.38, 31.02] | D 6.89 [6.57, 7.14] | D_f0.3 8.76 [8.40, 9.22]
    learning curve D / D_f0.3: 0.838 [0.796, 0.887]
  first | start: in place  n 1276 (1276 resets)
    position cm, median: direct 11.29 [10.77, 11.81] | D 2.76 [2.62, 2.92] | D_f0.3 3.29 [3.10, 3.52]
    position cm, p90:    direct 22.91 [22.11, 23.65] | D 9.19 [8.54, 9.82] | D_f0.3
```
- data3、data3b 的 check 都是 "CHECK PASSED" 和 "SIMPLE CHECK PASSED"。

## 意外

## 结论与下一步

- 判据：merge / check 通过，跟丢 data3 10.0 %、data3b 12.5 %，摔倒 0.2 % / 0.3 %；SIMPLE val 3.487 cm ≤ 4.5 cm → **D_S 用于 SONIC 版统一方案**（`selfmodel_unified_sonic_20261128`）。
- 预测：跟丢（8–14 %、10–15 %）、摔倒（≤ 0.5 %）、SIMPLE val（3.2–3.9 cm）、学习曲线 0.818（0.78–0.88）都在区间内；**采集用时没猜中**：25.5 h（11-28 15:51 到 11-29 17:23），预测 12–16 h——开发时 3 次重置的测速（9.7 s / 次）太短，正式跑稳定在 data3 22.0 s、data3b 28.6 s 一次。和 11-26 H20b 的 D_S（val 3.517 cm，曲线 0.833）几乎相同。
- 训完以后我直到 11-30 02:20 UTC 才看到（链条是独立进程，结束时没有通知到会话），统一方案的开发局晚了约 9 小时开始。

## 独立复核
