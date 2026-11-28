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

## 结果（贴原始输出，不转述）

## 意外

## 结论与下一步

## 独立复核
