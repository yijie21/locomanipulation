# selfmodel_simpledata2_vastgpu_20261128：数据翻倍再训自身模型（D2），看伸手落点是否按学习曲线变准

> 预注册（2026-11-28 写，采集开始之前提交）。上一批：`selfmodel_simpledata_vastgpu_20261127`（D，SIMPLE val 1.847 cm）。

## 为什么

- 用户 11-28："开始补采数据"。上一批的学习曲线还很陡：数据 10 % / 30 % / 60 % / 100 % 时 val 3.38 / 2.60 / 2.09 / 1.85 cm，拟合 e ∝ N^−0.266，翻倍外推 1.54 cm。D 在自己的训练重置上只有 0.37 cm，val / train = 5.0：容量够，差在泛化，多数据应当有用。
- SIMPLE 的成功率已经到顶（unified 两轮 45 s 都是 120 / 120），D 更准不会在 SIMPLE 成功率上看出来；这次只看落点精度，成功率留给自建基准。

## 做法

- 采集：配方和上一批完全相同，用上一批的冻结代码（`outputs/selfmodel_simpledata_vastgpu_20261127/asrun`，CODE_MD5 每片开跑前核对），只换种子和重置编号：data3 `--seed 81100000 --id0 50100000 --resets 30000`，data3b `--b --seed 83100000 --id0 60100000 --resets 15000`（上一批是 81 000 000 / 50 000 000、83 000 000 / 60 000 000，各 3 万、1.5 万，编号不重叠）。12 片，`NUMPY_MADVISE_HUGEPAGE=0`（11-28 查出的内核大页卡顿，只改内存申请）。输出 `outputs/selfmodel_simpledata2_vastgpu_20261128/`。
- 训练 D2：同一训练器（train3b `t3b_train.py` c7ecf581，E3_ensemble，seed 0，frac 1.0，`REACHWM_GOAL_REF / APPROACH / QFIX / FDVEL = 1`），数据 = 上一批的 data3、data3b、两份中间点文件 + 这一批的 data3、data3b、两份中间点文件（`sd_mid.py` 生成）。
- 划分：data.py 按重置编号的 crc32 分桶（8 成训练、1 成 val、1 成 test_iid），新数据同样分桶。D 和 D2 都没见过两批的 val 和 test_iid。
- 评估：`sd_eval.py` 把 D2 当作 f1、D 当作 f0.3（链接），它打印的 "learning curve D / D_f0.3" 就是 D2 / D 的中位数比和按重置重抽 1000 次的配对区间。分别在上一批数据和这一批数据上算一次。

## 预测

- 采集：摔倒加丢失 0.4–1.0 %，没停稳 1.0–1.5 %（和上一批相当）；12 片约 5–7 h。
- D2 在上一批 data3 val（全部伸手）上的落点误差中位数 1.40–1.70 cm（D 是 1.847），D2 / D 在 0.76–0.92。
- 这一批 data3 val 上：D 和上一批 val 相当（1.7–2.0 cm），D2 / D 同样在 0.76–0.92。
- 先走后伸、连续伸手两类降得比原地第一下多（比值更低）。

## 判据

| 结果（上一批 data3 val，全部伸手，D2 / D） | 结论和下一步 |
|---|---|
| ≤ 0.92 且 95 % 区间上限 < 1 | 多数据有用：以后用 D2（自建基准、新的 SIMPLE 对比都用它）；按曲线考虑再加 |
| 0.92–1.0，或区间跨过 1 | 加数据收益很小：这个配方不再加采，转向模型侧（正则化、给连续伸手更多起始状态信息） |
| > 1 | 有问题：先查数据（新旧数据是否一致）再说 |
| 任何检查（merge / check / split check）不过 | 停下查清，不训练 |

## 运行

- 采集 06:01–12:02 UTC（12 片，`NUMPY_MADVISE_HUGEPAGE=0`）；merge、check 两批都过。训练段第一次在 sd_mid 处停下：脚本一开始就开了 REACHWM_FDVEL，而 sd_mid 要求关着（上一批的脚本是训练前才开）；改成训练前再开，12:43 重跑训练段（数据没重采）。
```
2026-11-28T06:01:14Z start shards 0-11 of 12 (data3 30000 / data3b 15000 resets, new seeds), code 95ea2d90
2026-11-28T12:00:36Z data3: 2 of 2 checks passed
2026-11-28T12:02:17Z data3b: 2 of 2 checks passed
2026-11-28T12:02:17Z finished
30000 resets (10051 walked first, 10051 drew a walk); wall 4.7 s/reset median, 5.1 mean
  in place  : 19949 resets, fell 0.2 %, lost 0.4 % (during the walk 0.0 %), fell+lost 0.6 %, wall 4.3 s/reset
  walk first: 10051 resets, fell 0.1 %, lost 0.4 % (during the walk 0.0 %), fell+lost 0.5 %, wall 6.8 s/reset
  reaches right: 23941 tried, unsettled (skipped) 1.3 %, wait before the command median 1.06 s
  reaches left : 23973 tried, unsettled (skipped) 1.2 %, wait before the command median 1.06 s
  reaches both : 12054 tried, unsettled (skipped) 1.1 %, wait before the command median 1.06 s
  reaches all  : 59968 tried, unsettled (skipped) 1.2 %, wait before the command median 1.06 s
15000 resets (4944 walked first); wall 6.4 s/reset median, 6.7 mean; rel targets that fell back to a table draw 12
  all       : 15000 resets, fell 0.1 %, lost 0.6 %, fell+lost 0.8 %
  in place  : 10056 resets, fell 0.1 %, lost 0.6 %, fell+lost 0.7 %
  walk first: 4944 resets, fell 0.1 %, lost 0.8 %, fell+lost 0.9 %
    pre   : 13687 reaches, fell+lost during it 0.2 %, not settled 3 s after the reference ended 2.2 %
    entry : 13357 reaches, fell+lost during it 0.2 %, not settled 3 s after the reference ended 1.4 %
    rel   : 27032 reaches, fell+lost during it 0.2 %, not settled 3 s after the reference ended 1.0 %
    detour:  4930 reaches, fell+lost during it 0.2 %, not settled 3 s after the reference ended 2.0 %
2026-11-28T12:02:17Z wait for the collection
2026-11-28T12:02:17Z mid
2026-11-28T12:02:17Z FAIL sd_mid
2026-11-28T12:43:43Z wait for the collection
2026-11-28T12:43:43Z mid
MID CHECKS PASS
2026-11-28T12:43:58Z split check
SPLIT CHECK PASS
2026-11-28T12:44:26Z train D2
E3_ensemble frac 1.0: best val median 1.618 cm (289.9 s) -> /workspace/code/locomanipulation-selfwm/outputs/selfmodel_simpledata2_vastgpu_20261128/train/models_D2_s0/E3_ensemble_f1
2026-11-28T12:49:55Z eval on the old batch (D2 as f1, D as f0.3)
SIMPLE val (data3 val, all, kept): D 1.592 cm [1.505, 1.678] (n 3247, 2375 resets); learning curve D / D_f0.3 0.862 (0.8283453742760041, 0.9002936972573642); test_iid: D 1.3093349933624268, curve 0.8310638693904976
2026-11-28T12:50:51Z eval on the new batch (D2 as f1, D as f0.3)
SIMPLE val (data3 val, all, kept): D 1.621 cm [1.552, 1.711] (n 3195, 2347 resets); learning curve D / D_f0.3 0.832 (0.8031572653706968, 0.8654706641397665); test_iid: D 1.3286677598953247, curve 0.8583789516163813
2026-11-28T12:51:47Z done
```

## 结果（贴原始输出，不转述）

注意：sd_eval 的输出里 "D" 是 D2，"D_f0.3" 是 D（链接方式见做法），"learning curve D / D_f0.3" 是 D2 / D。

### 上一批数据（eval_old.txt，原文）
```
models [('D', '/workspace/code/locomanipulation-selfwm/outputs/selfmodel_simpledata2_vastgpu_20261128/train/cmp/E3_ensemble_f1'), ('D_f0.3', '/workspace/code/locomanipulation-selfwm/outputs/selfmodel_simpledata2_vastgpu_20261128/train/cmp/E3_ensemble_f0.3')]; device cuda; FDVEL True

== data3 val: 3247 kept segments from 2375 resets
  all | all: all  n 3247 (2375 resets)
    position cm, median: direct 8.01 [7.81, 8.23] | D 1.59 [1.51, 1.68] | D_f0.3 1.85 [1.75, 1.95]
    position cm, p90:    direct 18.30 [17.69, 18.94] | D 6.03 [5.65, 6.35] | D_f0.3 6.94 [6.43, 7.27]
    attitude deg, median: direct 32.36 [31.25, 33.42] | D 3.77 [3.59, 3.91] | D_f0.3 4.32 [4.12, 4.53]
    learning curve D / D_f0.3: 0.862 [0.828, 0.900]
  first | all: all  n 1665 (1665 resets)
    position cm, median: direct 7.10 [6.91, 7.41] | D 0.89 [0.83, 0.96] | D_f0.3 1.10 [1.02, 1.15]
    position cm, p90:    direct 16.12 [15.21, 16.89] | D 3.29 [3.09, 3.64] | D_f0.3 4.11 [3.77, 4.45]
    attitude deg, median: direct 30.81 [29.39, 32.00] | D 2.25 [2.14, 2.37] | D_f0.3 2.73 [2.62, 2.89]
    learning curve D / D_f0.3: 0.815 [0.774, 0.859]
  first | start: in place  n 1125 (1125 resets)
    position cm, median: direct 6.52 [6.22, 6.94] | D 0.65 [0.62, 0.67] | D_f0.3 0.80 [0.77, 0.86]
    position cm, p90:    direct 14.47 [13.59, 16.04] | D 2.62 [2.31, 2.89] | D_f0.3 3.15 [2.80, 3.43]
    attitude deg, median: direct 29.83 [27.47, 31.52] | D 1.80 [1.71, 1.92] | D_f0.3 2.10 [1.96, 2.27]
    learning curve D / D_f0.3: 0.802 [0.760, 0.835]
  first | start: walk first, task walk: no segments
  first | start: walk first, d3 walk  n 540 (540 resets)
    position cm, median: direct 8.20 [7.72, 8.99] | D 1.70 [1.57, 1.83] | D_f0.3 1.94 [1.79, 2.13]
    position cm, p90:    direct 17.65 [16.61, 18.36] | D 4.63 [3.94, 5.15] | D_f0.3 5.37 [4.75, 6.03]
    attitude deg, median: direct 32.96 [30.41, 34.47] | D 3.73 [3.41, 3.96] | D_f0.3 4.22 [3.89, 4.63]
    learning curve D / D_f0.3: 0.876 [0.803, 0.933]
  chained | all: all  n 1582 (1582 resets)
    position cm, median: direct 9.34 [8.97, 9.60] | D 2.62 [2.47, 2.74] | D_f0.3 3.11 [2.96, 3.24]
    position cm, p90:    direct 20.72 [19.82, 21.79] | D 7.92 [7.42, 8.74] | D_f0.3 9.03 [8.50, 9.71]
    attitude deg, median: direct 34.25 [32.60, 35.95] | D 5.86 [5.59, 6.16] | D_f0.3 6.98 [6.61, 7.32]
    learning curve D / D_f0.3: 0.843 [0.806, 0.873]

== data3 test_iid: 3118 kept segments from 2253 resets
  all | all: all  n 3118 (2253 resets)
    position cm, median: direct 7.44 [7.17, 7.65] | D 1.31 [1.24, 1.36] | D_f0.3 1.58 [1.50, 1.64]
    position cm, p90:    direct 17.62 [16.99, 18.16] | D 5.98 [5.65, 6.36] | D_f0.3 6.81 [6.44, 7.34]
    attitude deg, median: direct 31.81 [30.64, 33.00] | D 3.31 [3.19, 3.42] | D_f0.3 3.98 [3.79, 4.14]
    learning curve D / D_f0.3: 0.831 [0.801, 0.859]
  first | all: all  n 1597 (1597 resets)
    position cm, median: direct 6.53 [6.28, 6.85] | D 0.75 [0.72, 0.80] | D_f0.3 0.92 [0.88, 0.97]
    position cm, p90:    direct 15.12 [14.38, 16.15] | D 2.96 [2.63, 3.31] | D_f0.3 3.60 [3.24, 4.05]
    attitude deg, median: direct 29.50 [27.97, 31.15] | D 2.05 [1.98, 2.11] | D_f0.3 2.43 [2.29, 2.53]
    learning curve D / D_f0.3: 0.819 [0.785, 0.861]
  first | start: in place  n 1080 (1080 resets)
    position cm, median: direct 6.47 [6.06, 6.82] | D 0.69 [0.65, 0.75] | D_f0.3 0.85 [0.80, 0.92]
    position cm, p90:    direct 15.39 [14.42, 16.30] | D 2.59 [2.26, 3.07] | D_f0.3 3.43 [2.90, 3.86]
    attitude deg, median: direct 29.12 [26.65, 31.15] | D 1.91 [1.82, 2.01] | D_f0.3 2.21 [2.04, 2.36]
    learning curve D / D_f0.3: 0.814 [0.762, 0.871]
  first | start: walk first, task walk  n 517 (517 resets)
    position cm, median: direct 6.68 [6.35, 7.14] | D 0.87 [0.80, 0.91] | D_f0.3 1.04 [0.96, 1.15]
    position cm, p90:    direct 14.80 [13.59, 16.65] | D 3.54 [2.92, 4.29] | D_f0.3 4.35 [3.53, 5.24]
    attitude deg, median: direct 30.09 [28.00, 32.51] | D 2.33 [2.22, 2.50] | D_f0.3 2.75 [2.56, 3.01]
    learning curve D / D_f0.3: 0.831 [0.755, 0.885]
  first | start: walk first, d3 walk: no segments
  chained | all: all  n 1521 (1521 resets)
    position cm, median: direct 8.45 [8.17, 8.72] | D 2.44 [2.30, 2.60] | D_f0.3 2.77 [2.62, 2.95]
    position cm, p90:    direct 19.67 [18.77, 20.92] | D 8.39 [7.69, 9.15] | D_f0.3 9.41 [8.67, 10.24]
    attitude deg, median: direct 33.72 [32.60, 35.86] | D 5.63 [5.39, 5.98] | D_f0.3 6.46 [6.03, 6.86]
    learning curve D / D_f0.3: 0.882 [0.841, 0.929]

== data3 band_x: 4904 kept segments from 4683 resets
  all | all: all  n 4904 (4683 resets)
    position cm, median: direct 6.77 [6.62, 6.91] | D 1.15 [1.11, 1.19] | D_f0.3 1.35 [1.30, 1.40]
    position cm, p90:    direct 14.05 [13.66, 14.47] | D 4.32 [4.11, 4.57] | D_f0.3 4.84 [4.57, 5.12]
    attitude deg, median: direct 30.97 [30.19, 31.90] | D 2.97 [2.87, 3.05] | D_f0.3 3.42 [3.31, 3.53]
    learning curve D / D_f0.3: 0.850 [0.827, 0.878]
  first | all: all  n 2483 (2483 resets)
    position cm, median: direct 6.19 [6.04, 6.38] | D 0.69 [0.67, 0.71] | D_f0.3 0.82 [0.79, 0.86]
    position cm, p90:    direct 12.29 [11.98, 12.62] | D 1.83 [1.74, 1.97] | D_f0.3 2.18 [2.07, 2.31]
    attitude deg, median: direct 29.69 [28.82, 31.02] | D 1.93 [1.88, 2.00] | D_f0.3 2.26 [2.19, 2.34]
    learning curve D / D_f0.3: 0.839 [0.809, 0.870]
  first | start: in place  n 1680 (1680 resets)
    position cm, median: direct 6.05 [5.86, 6.26] | D 0.60 [0.58, 0.62] | D_f0.3 0.70 [0.67, 0.74]
    position cm, p90:    direct 12.05 [11.70, 12.41] | D 1.39 [1.30, 1.51] | D_f0.3 1.69 [1.61, 1.82]
    attitude deg, median: direct 29.51 [28.13, 31.54] | D 1.73 [1.67, 1.81] | D_f0.3 1.99 [1.90, 2.06]
    learning curve D / D_f0.3: 0.849 [0.809, 0.883]
  first | start: walk first, task walk  n 423 (423 resets)
    position cm, median: direct 5.94 [5.48, 6.25] | D 0.76 [0.73, 0.82] | D_f0.3 0.89 [0.81, 0.98]
    position cm, p90:    direct 11.81 [11.00, 12.63] | D 1.67 [1.42, 2.01] | D_f0.3 2.04 [1.72, 2.36]
    attitude deg, median: direct 28.17 [25.72, 29.99] | D 2.12 [1.94, 2.23] | D_f0.3 2.55 [2.37, 2.69]
    learning curve D / D_f0.3: 0.861 [0.796, 0.939]
  first | start: walk first, d3 walk  n 380 (380 resets)
    position cm, median: direct 7.18 [6.86, 7.67] | D 1.42 [1.26, 1.50] | D_f0.3 1.60 [1.46, 1.74]
    position cm, p90:    direct 14.26 [12.71, 15.45] | D 3.39 [2.86, 4.01] | D_f0.3 3.65 [3.18, 4.13]
    attitude deg, median: direct 32.19 [30.30, 35.43] | D 3.22 [2.94, 3.45] | D_f0.3 3.63 [3.40, 4.02]
    learning curve D / D_f0.3: 0.886 [0.793, 0.963]
  chained | all: all  n 2421 (2421 resets)
    position cm, median: direct 7.65 [7.41, 7.88] | D 2.03 [1.96, 2.12] | D_f0.3 2.35 [2.24, 2.45]
    position cm, p90:    direct 15.59 [15.18, 16.20] | D 5.90 [5.57, 6.20] | D_f0.3 6.51 [6.20, 6.91]
    attitude deg, median: direct 32.28 [30.90, 33.34] | D 4.92 [4.74, 5.09] | D_f0.3 5.65 [5.47, 5.86]
    learning curve D / D_f0.3: 0.867 [0.840, 0.906]

== data3 band_z: 2977 kept segments from 2895 resets
  all | all: all  n 2977 (2895 resets)
    position cm, median: direct 6.18 [6.03, 6.36] | D 1.18 [1.13, 1.23] | D_f0.3 1.33 [1.28, 1.40]
    position cm, p90:    direct 13.37 [12.83, 13.96] | D 3.94 [3.73, 4.20] | D_f0.3 4.44 [4.24, 4.66]
    attitude deg, median: direct 23.47 [22.55, 24.31] | D 2.80 [2.69, 2.90] | D_f0.3 3.24 [3.07, 3.38]
    learning curve D / D_f0.3: 0.885 [0.852, 0.912]
  first | all: all  n 1492 (1492 resets)
    position cm, median: direct 5.78 [5.55, 6.01] | D 0.71 [0.68, 0.75] | D_f0.3 0.81 [0.77, 0.86]
    position cm, p90:    direct 12.14 [11.59, 12.80] | D 2.07 [1.93, 2.24] | D_f0.3 2.44 [2.19, 2.78]
    attitude deg, median: direct 22.50 [21.25, 23.86] | D 1.90 [1.83, 1.95] | D_f0.3 2.06 [1.99, 2.18]
    learning curve D / D_f0.3: 0.873 [0.833, 0.921]
  first | start: in place  n 1025 (1025 resets)
    position cm, median: direct 5.64 [5.39, 5.87] | D 0.62 [0.59, 0.65] | D_f0.3 0.69 [0.65, 0.73]
    position cm, p90:    direct 11.88 [11.35, 12.62] | D 1.73 [1.52, 1.91] | D_f0.3 1.93 [1.74, 2.33]
    attitude deg, median: direct 22.10 [20.63, 23.62] | D 1.68 [1.60, 1.77] | D_f0.3 1.86 [1.78, 1.96]
    learning curve D / D_f0.3: 0.890 [0.851, 0.937]
  first | start: walk first, task walk  n 248 (248 resets)
    position cm, median: direct 5.92 [5.12, 6.75] | D 0.74 [0.68, 0.81] | D_f0.3 0.87 [0.78, 0.97]
    position cm, p90:    direct 12.74 [10.63, 14.80] | D 1.81 [1.37, 2.50] | D_f0.3 2.16 [1.74, 2.86]
    attitude deg, median: direct 22.44 [19.83, 26.60] | D 1.93 [1.74, 2.14] | D_f0.3 2.13 [1.97, 2.39]
    learning curve D / D_f0.3: 0.855 [0.766, 0.964]
  first | start: walk first, d3 walk  n 219 (219 resets)
    position cm, median: direct 6.42 [5.85, 7.56] | D 1.39 [1.25, 1.65] | D_f0.3 1.59 [1.45, 1.73]
    position cm, p90:    direct 12.79 [11.10, 14.43] | D 3.81 [3.25, 4.39] | D_f0.3 3.86 [3.44, 4.55]
    attitude deg, median: direct 24.46 [21.70, 26.71] | D 2.84 [2.59, 3.12] | D_f0.3 3.56 [3.15, 4.07]
    learning curve D / D_f0.3: 0.876 [0.809, 0.998]
  chained | all: all  n 1485 (1485 resets)
    position cm, median: direct 6.64 [6.43, 6.93] | D 1.94 [1.88, 2.03] | D_f0.3 2.25 [2.14, 2.32]
    position cm, p90:    direct 14.64 [13.77, 15.17] | D 5.20 [4.84, 5.51] | D_f0.3 5.73 [5.39, 6.22]
    attitude deg, median: direct 24.35 [23.41, 25.84] | D 4.37 [4.21, 4.68] | D_f0.3 4.92 [4.64, 5.15]
    learning curve D / D_f0.3: 0.864 [0.837, 0.897]

== data3 band_yaw: 3032 kept segments from 2944 resets
  all | all: all  n 3032 (2944 resets)
    position cm, median: direct 7.09 [6.90, 7.32] | D 1.46 [1.37, 1.54] | D_f0.3 1.69 [1.62, 1.80]
    position cm, p90:    direct 16.98 [16.19, 17.88] | D 5.99 [5.59, 6.44] | D_f0.3 6.82 [6.29, 7.19]
    attitude deg, median: direct 29.15 [27.97, 30.12] | D 3.48 [3.32, 3.66] | D_f0.3 4.14 [3.95, 4.34]
    learning curve D / D_f0.3: 0.862 [0.824, 0.894]
  first | all: all  n 1528 (1528 resets)
    position cm, median: direct 6.19 [6.05, 6.42] | D 0.79 [0.76, 0.83] | D_f0.3 0.96 [0.91, 1.02]
    position cm, p90:    direct 14.23 [13.41, 14.86] | D 3.16 [2.74, 3.49] | D_f0.3 3.71 [3.44, 4.03]
    attitude deg, median: direct 27.58 [26.38, 29.28] | D 2.15 [2.01, 2.28] | D_f0.3 2.59 [2.44, 2.69]
    learning curve D / D_f0.3: 0.825 [0.788, 0.865]
  first | start: in place  n 1040 (1040 resets)
    position cm, median: direct 5.99 [5.74, 6.21] | D 0.68 [0.63, 0.72] | D_f0.3 0.76 [0.72, 0.83]
    position cm, p90:    direct 13.36 [12.65, 15.08] | D 2.62 [2.24, 3.34] | D_f0.3 3.49 [2.99, 3.94]
    attitude deg, median: direct 27.43 [25.83, 29.15] | D 1.83 [1.73, 1.95] | D_f0.3 2.13 [2.03, 2.32]
    learning curve D / D_f0.3: 0.888 [0.829, 0.930]
  first | start: walk first, task walk  n 254 (254 resets)
    position cm, median: direct 5.86 [5.13, 6.42] | D 0.80 [0.69, 0.88] | D_f0.3 1.02 [0.90, 1.12]
    position cm, p90:    direct 14.21 [12.02, 15.06] | D 2.57 [2.14, 3.62] | D_f0.3 3.42 [2.49, 5.06]
    attitude deg, median: direct 28.84 [25.79, 33.15] | D 2.26 [1.99, 2.47] | D_f0.3 2.81 [2.51, 3.09]
    learning curve D / D_f0.3: 0.787 [0.703, 0.873]
  first | start: walk first, d3 walk  n 234 (234 resets)
    position cm, median: direct 8.45 [7.20, 9.25] | D 1.62 [1.47, 1.74] | D_f0.3 1.91 [1.78, 2.07]
    position cm, p90:    direct 15.04 [14.29, 17.95] | D 4.32 [3.50, 5.95] | D_f0.3 4.98 [3.79, 6.28]
    attitude deg, median: direct 27.89 [25.27, 32.29] | D 3.80 [3.17, 4.14] | D_f0.3 4.78 [4.32, 5.59]
    learning curve D / D_f0.3: 0.852 [0.771, 0.898]
  chained | all: all  n 1504 (1504 resets)
    position cm, median: direct 8.41 [8.03, 8.77] | D 2.49 [2.38, 2.60] | D_f0.3 2.84 [2.70, 2.98]
    position cm, p90:    direct 19.10 [18.29, 20.30] | D 7.99 [7.50, 8.51] | D_f0.3 8.54 [8.01, 9.05]
    attitude deg, median: direct 30.63 [29.16, 32.13] | D 5.80 [5.39, 5.98] | D_f0.3 6.54 [6.25, 6.89]
    learning curve D / D_f0.3: 0.874 [0.843, 0.912]

== data3 band_pel: 4177 kept segments from 4026 resets
  all | all: all  n 4177 (4026 resets)
    position cm, median: direct 8.17 [7.99, 8.39] | D 1.66 [1.59, 1.73] | D_f0.3 1.95 [1.88, 2.04]
    position cm, p90:    direct 18.36 [17.88, 18.87] | D 6.60 [6.26, 7.03] | D_f0.3 7.37 [7.06, 7.88]
    attitude deg, median: direct 33.14 [32.19, 34.18] | D 3.99 [3.87, 4.13] | D_f0.3 4.63 [4.49, 4.82]
    learning curve D / D_f0.3: 0.850 [0.822, 0.873]
  first | all: all  n 2089 (2089 resets)
    position cm, median: direct 7.28 [6.99, 7.52] | D 0.97 [0.93, 1.03] | D_f0.3 1.16 [1.10, 1.22]
    position cm, p90:    direct 16.50 [15.74, 17.25] | D 4.35 [3.89, 4.76] | D_f0.3 5.09 [4.63, 5.47]
    attitude deg, median: direct 31.28 [30.08, 32.39] | D 2.50 [2.37, 2.63] | D_f0.3 2.98 [2.85, 3.12]
    learning curve D / D_f0.3: 0.834 [0.801, 0.878]
  first | start: in place  n 1387 (1387 resets)
    position cm, median: direct 6.99 [6.71, 7.37] | D 0.82 [0.79, 0.86] | D_f0.3 0.96 [0.90, 1.01]
    position cm, p90:    direct 16.07 [14.83, 17.38] | D 4.08 [3.47, 4.50] | D_f0.3 4.51 [3.91, 5.16]
    attitude deg, median: direct 30.34 [28.47, 31.89] | D 2.18 [2.09, 2.30] | D_f0.3 2.56 [2.42, 2.71]
    learning curve D / D_f0.3: 0.861 [0.821, 0.901]
  first | start: walk first, task walk  n 349 (349 resets)
    position cm, median: direct 6.87 [6.36, 7.52] | D 0.97 [0.88, 1.11] | D_f0.3 1.18 [1.08, 1.29]
    position cm, p90:    direct 15.82 [13.99, 17.11] | D 3.59 [2.98, 4.37] | D_f0.3 4.51 [3.40, 5.37]
    attitude deg, median: direct 32.16 [29.51, 35.81] | D 2.51 [2.29, 2.79] | D_f0.3 3.05 [2.74, 3.31]
    learning curve D / D_f0.3: 0.822 [0.761, 0.930]
  first | start: walk first, d3 walk  n 353 (353 resets)
    position cm, median: direct 8.51 [7.85, 9.51] | D 1.86 [1.74, 2.00] | D_f0.3 2.20 [2.06, 2.42]
    position cm, p90:    direct 17.50 [16.51, 20.05] | D 6.37 [4.98, 6.99] | D_f0.3 7.14 [5.59, 8.47]
    attitude deg, median: direct 34.28 [30.60, 37.13] | D 4.14 [3.85, 4.41] | D_f0.3 4.83 [4.36, 5.44]
    learning curve D / D_f0.3: 0.845 [0.785, 0.910]
  chained | all: all  n 2088 (2088 resets)
    position cm, median: direct 9.18 [8.84, 9.45] | D 2.60 [2.47, 2.72] | D_f0.3 2.96 [2.83, 3.13]
    position cm, p90:    direct 19.79 [19.17, 20.82] | D 8.28 [7.82, 8.72] | D_f0.3 9.32 [8.66, 9.76]
    attitude deg, median: direct 35.14 [33.73, 36.38] | D 5.97 [5.70, 6.23] | D_f0.3 6.86 [6.52, 7.23]
    learning curve D / D_f0.3: 0.879 [0.841, 0.917]

== data3 edge: 2107 kept segments from 2083 resets
  all | all: all  n 2107 (2083 resets)
    position cm, median: direct 9.77 [9.61, 9.99] | D 2.15 [2.06, 2.27] | D_f0.3 2.53 [2.44, 2.63]
    position cm, p90:    direct 17.57 [16.99, 18.13] | D 6.34 [5.91, 6.84] | D_f0.3 6.98 [6.43, 7.63]
    attitude deg, median: direct 44.01 [42.61, 45.51] | D 5.48 [5.30, 5.73] | D_f0.3 7.02 [6.77, 7.35]
    learning curve D / D_f0.3: 0.848 [0.819, 0.882]
  first | all: all  n 1091 (1091 resets)
    position cm, median: direct 9.56 [9.30, 9.75] | D 1.60 [1.50, 1.69] | D_f0.3 1.94 [1.84, 2.06]
    position cm, p90:    direct 16.60 [15.93, 17.52] | D 4.48 [4.02, 4.85] | D_f0.3 5.17 [4.73, 5.71]
    attitude deg, median: direct 41.22 [39.01, 42.94] | D 4.22 [4.09, 4.51] | D_f0.3 5.45 [5.21, 5.71]
    learning curve D / D_f0.3: 0.827 [0.778, 0.874]
  first | start: in place  n 755 (755 resets)
    position cm, median: direct 9.38 [9.05, 9.64] | D 1.42 [1.32, 1.54] | D_f0.3 1.80 [1.68, 1.92]
    position cm, p90:    direct 15.59 [14.71, 16.15] | D 4.14 [3.64, 4.75] | D_f0.3 4.95 [4.15, 5.61]
    attitude deg, median: direct 40.81 [38.36, 42.95] | D 3.98 [3.75, 4.14] | D_f0.3 5.10 [4.86, 5.50]
    learning curve D / D_f0.3: 0.793 [0.743, 0.844]
  first | start: walk first, task walk  n 173 (173 resets)
    position cm, median: direct 9.31 [8.58, 9.91] | D 1.64 [1.41, 1.83] | D_f0.3 1.86 [1.65, 2.05]
    position cm, p90:    direct 17.09 [14.48, 18.91] | D 4.45 [3.16, 6.94] | D_f0.3 4.74 [3.67, 5.97]
    attitude deg, median: direct 39.01 [34.77, 44.84] | D 4.24 [3.98, 4.73] | D_f0.3 5.24 [4.53, 5.89]
    learning curve D / D_f0.3: 0.882 [0.785, 0.987]
  first | start: walk first, d3 walk  n 163 (163 resets)
    position cm, median: direct 10.96 [10.00, 12.22] | D 2.36 [2.05, 2.54] | D_f0.3 2.69 [2.51, 3.06]
    position cm, p90:    direct 20.65 [18.88, 21.16] | D 5.45 [4.43, 6.82] | D_f0.3 5.96 [4.92, 7.68]
    attitude deg, median: direct 43.42 [39.02, 50.85] | D 6.48 [5.52, 7.38] | D_f0.3 7.82 [6.80, 8.95]
    learning curve D / D_f0.3: 0.874 [0.767, 0.937]
  chained | all: all  n 1016 (1016 resets)
    position cm, median: direct 10.22 [9.77, 10.56] | D 2.93 [2.78, 3.09] | D_f0.3 3.34 [3.21, 3.48]
    position cm, p90:    direct 18.27 [17.51, 19.30] | D 7.76 [7.14, 8.63] | D_f0.3 8.46 [7.78, 8.94]
    attitude deg, median: direct 47.17 [45.37, 48.98] | D 7.44 [7.11, 7.82] | D_f0.3 9.09 [8.61, 9.53]
    learning curve D / D_f0.3: 0.876 [0.844, 0.918]

== data3b val: 2923 kept segments from 1294 resets
  all | all: all  n 2923 (1294 resets)
    position cm, median: direct 5.98 [5.76, 6.24] | D 1.61 [1.53, 1.68] | D_f0.3 1.77 [1.70, 1.87]
    position cm, p90:    direct 14.98 [14.16, 15.79] | D 4.97 [4.71, 5.46] | D_f0.3 5.64 [5.18, 6.10]
    attitude deg, median: direct 20.41 [19.41, 21.37] | D 3.58 [3.42, 3.72] | D_f0.3 4.02 [3.89, 4.25]
    learning curve D / D_f0.3: 0.911 [0.876, 0.941]
  all | kind: entry  n 730 (675 resets)
    position cm, median: direct 6.85 [6.54, 7.31] | D 1.62 [1.48, 1.72] | D_f0.3 1.85 [1.70, 1.96]
    position cm, p90:    direct 16.53 [15.49, 18.18] | D 5.13 [4.71, 6.09] | D_f0.3 5.82 [5.17, 6.77]
    attitude deg, median: direct 25.08 [23.32, 26.53] | D 3.55 [3.17, 3.78] | D_f0.3 4.23 [3.89, 4.64]
    learning curve D / D_f0.3: 0.874 [0.829, 0.943]
  all | kind: pre-grasp  n 720 (664 resets)
    position cm, median: direct 6.76 [6.49, 7.09] | D 1.68 [1.51, 1.83] | D_f0.3 1.85 [1.72, 2.03]
    position cm, p90:    direct 16.13 [14.80, 17.55] | D 6.09 [5.35, 6.98] | D_f0.3 6.90 [6.03, 8.01]
    attitude deg, median: direct 25.45 [24.03, 28.41] | D 3.63 [3.47, 3.92] | D_f0.3 4.20 [3.88, 4.51]
    learning curve D / D_f0.3: 0.907 [0.840, 0.973]
  all | kind: relative  n 1473 (956 resets)
    position cm, median: direct 5.17 [4.91, 5.39] | D 1.59 [1.49, 1.68] | D_f0.3 1.71 [1.62, 1.83]
    position cm, p90:    direct 13.12 [12.40, 13.93] | D 4.44 [4.02, 4.80] | D_f0.3 5.02 [4.56, 5.43]
    attitude deg, median: direct 15.70 [14.76, 16.83] | D 3.57 [3.31, 3.81] | D_f0.3 3.91 [3.74, 4.09]
    learning curve D / D_f0.3: 0.930 [0.883, 0.964]
  first | all: all  n 564 (564 resets)
    position cm, median: direct 4.74 [4.31, 5.17] | D 0.75 [0.67, 0.84] | D_f0.3 0.83 [0.75, 0.94]
    position cm, p90:    direct 12.33 [11.39, 13.40] | D 2.40 [2.06, 2.85] | D_f0.3 2.98 [2.52, 3.48]
    attitude deg, median: direct 15.30 [13.39, 17.41] | D 1.83 [1.64, 2.01] | D_f0.3 1.99 [1.88, 2.14]
    learning curve D / D_f0.3: 0.909 [0.824, 0.987]
  first | kind: entry: no segments
  first | kind: pre-grasp  n 233 (233 resets)
    position cm, median: direct 6.57 [5.64, 7.09] | D 0.87 [0.73, 1.02] | D_f0.3 1.06 [0.93, 1.34]
    position cm, p90:    direct 14.59 [12.83, 16.47] | D 3.27 [2.44, 3.92] | D_f0.3 3.69 [3.08, 5.90]
    attitude deg, median: direct 23.45 [21.31, 26.38] | D 2.09 [1.87, 2.36] | D_f0.3 2.18 [2.00, 2.66]
    learning curve D / D_f0.3: 0.822 [0.672, 0.914]
  first | kind: relative  n 331 (331 resets)
    position cm, median: direct 3.78 [3.42, 4.28] | D 0.69 [0.64, 0.80] | D_f0.3 0.73 [0.66, 0.80]
    position cm, p90:    direct 10.48 [9.39, 11.47] | D 2.00 [1.84, 2.36] | D_f0.3 2.36 [2.00, 2.65]
    attitude deg, median: direct 10.72 [9.53, 12.25] | D 1.64 [1.45, 1.86] | D_f0.3 1.82 [1.62, 2.03]
    learning curve D / D_f0.3: 0.948 [0.874, 1.064]
  chained | all: all  n 2359 (1242 resets)
    position cm, median: direct 6.29 [6.03, 6.56] | D 1.85 [1.75, 1.93] | D_f0.3 2.03 [1.93, 2.12]
    position cm, p90:    direct 15.54 [14.68, 16.42] | D 5.50 [5.11, 6.04] | D_f0.3 6.08 [5.61, 6.67]
    attitude deg, median: direct 21.58 [20.53, 22.39] | D 4.13 [3.91, 4.31] | D_f0.3 4.68 [4.43, 4.93]
    learning curve D / D_f0.3: 0.911 [0.881, 0.946]
  chained | kind: entry  n 730 (675 resets)
    position cm, median: direct 6.85 [6.57, 7.44] | D 1.62 [1.49, 1.72] | D_f0.3 1.85 [1.70, 1.96]
    position cm, p90:    direct 16.53 [15.51, 17.99] | D 5.13 [4.72, 6.12] | D_f0.3 5.82 [5.17, 6.77]
    attitude deg, median: direct 25.08 [23.43, 26.50] | D 3.55 [3.15, 3.80] | D_f0.3 4.23 [3.89, 4.71]
    learning curve D / D_f0.3: 0.874 [0.828, 0.940]
  chained | kind: pre-grasp  n 487 (487 resets)
    position cm, median: direct 6.83 [6.52, 7.40] | D 2.09 [1.94, 2.30] | D_f0.3 2.21 [2.08, 2.37]
    position cm, p90:    direct 16.78 [15.34, 19.23] | D 7.11 [6.11, 8.56] | D_f0.3 7.99 [6.51, 8.87]
    attitude deg, median: direct 27.63 [24.72, 29.85] | D 4.58 [4.06, 5.07] | D_f0.3 5.22 [4.77, 5.90]
    learning curve D / D_f0.3: 0.945 [0.891, 1.018]
  chained | kind: relative  n 1142 (844 resets)
    position cm, median: direct 5.53 [5.29, 5.82] | D 1.89 [1.79, 1.98] | D_f0.3 2.05 [1.93, 2.17]
    position cm, p90:    direct 13.93 [13.00, 15.15] | D 4.91 [4.52, 5.49] | D_f0.3 5.53 [5.11, 6.20]
    attitude deg, median: direct 17.07 [16.06, 18.57] | D 4.31 [4.11, 4.56] | D_f0.3 4.66 [4.37, 4.97]
    learning curve D / D_f0.3: 0.918 [0.881, 0.964]

== data3b test_iid: 2915 kept segments from 1315 resets
  all | all: all  n 2915 (1315 resets)
    position cm, median: direct 5.80 [5.59, 6.04] | D 1.45 [1.40, 1.53] | D_f0.3 1.65 [1.55, 1.75]
    position cm, p90:    direct 15.57 [14.52, 16.50] | D 5.06 [4.71, 5.42] | D_f0.3 5.65 [5.30, 6.05]
    attitude deg, median: direct 19.54 [18.80, 20.57] | D 3.29 [3.15, 3.46] | D_f0.3 3.82 [3.65, 4.02]
    learning curve D / D_f0.3: 0.883 [0.852, 0.916]
  all | kind: entry  n 689 (649 resets)
    position cm, median: direct 6.80 [6.43, 7.31] | D 1.45 [1.34, 1.57] | D_f0.3 1.71 [1.46, 1.91]
    position cm, p90:    direct 17.85 [16.65, 19.46] | D 5.11 [4.69, 5.54] | D_f0.3 6.04 [5.40, 6.35]
    attitude deg, median: direct 23.76 [22.18, 25.50] | D 3.37 [3.08, 3.63] | D_f0.3 4.19 [3.88, 4.49]
    learning curve D / D_f0.3: 0.852 [0.793, 0.949]
  all | kind: pre-grasp  n 698 (649 resets)
    position cm, median: direct 6.76 [6.35, 7.30] | D 1.42 [1.27, 1.59] | D_f0.3 1.73 [1.49, 1.92]
    position cm, p90:    direct 17.39 [15.89, 18.48] | D 5.93 [5.39, 6.78] | D_f0.3 6.61 [5.71, 7.92]
    attitude deg, median: direct 25.55 [22.79, 27.01] | D 3.49 [3.18, 3.77] | D_f0.3 3.93 [3.60, 4.17]
    learning curve D / D_f0.3: 0.819 [0.775, 0.917]
  all | kind: relative  n 1528 (981 resets)
    position cm, median: direct 5.04 [4.83, 5.28] | D 1.46 [1.40, 1.57] | D_f0.3 1.62 [1.53, 1.72]
    position cm, p90:    direct 13.19 [12.17, 14.11] | D 4.51 [4.08, 5.06] | D_f0.3 5.10 [4.69, 5.59]
    attitude deg, median: direct 16.20 [15.44, 17.26] | D 3.18 [3.07, 3.35] | D_f0.3 3.65 [3.47, 3.85]
    learning curve D / D_f0.3: 0.901 [0.868, 0.957]
  first | all: all  n 605 (605 resets)
    position cm, median: direct 3.97 [3.72, 4.33] | D 0.67 [0.62, 0.73] | D_f0.3 0.76 [0.72, 0.82]
    position cm, p90:    direct 11.51 [10.29, 13.45] | D 2.00 [1.73, 2.33] | D_f0.3 2.38 [2.05, 2.80]
    attitude deg, median: direct 14.26 [13.21, 15.28] | D 1.66 [1.57, 1.79] | D_f0.3 1.84 [1.69, 2.02]
    learning curve D / D_f0.3: 0.881 [0.814, 0.933]
  first | kind: entry: no segments
  first | kind: pre-grasp  n 215 (215 resets)
    position cm, median: direct 5.59 [4.86, 5.98] | D 0.68 [0.58, 0.81] | D_f0.3 0.82 [0.71, 1.02]
    position cm, p90:    direct 13.63 [10.99, 15.40] | D 2.06 [1.69, 3.04] | D_f0.3 2.81 [2.14, 4.74]
    attitude deg, median: direct 18.73 [15.97, 22.91] | D 1.66 [1.49, 1.94] | D_f0.3 2.05 [1.73, 2.29]
    learning curve D / D_f0.3: 0.819 [0.715, 0.952]
  first | kind: relative  n 390 (390 resets)
    position cm, median: direct 3.46 [3.14, 3.72] | D 0.67 [0.62, 0.73] | D_f0.3 0.74 [0.70, 0.79]
    position cm, p90:    direct 10.10 [8.05, 11.84] | D 1.99 [1.73, 2.34] | D_f0.3 2.26 [1.72, 2.58]
    attitude deg, median: direct 11.26 [10.16, 13.25] | D 1.66 [1.57, 1.82] | D_f0.3 1.79 [1.57, 1.96]
    learning curve D / D_f0.3: 0.900 [0.830, 0.959]
  chained | all: all  n 2310 (1234 resets)
    position cm, median: direct 6.37 [6.09, 6.60] | D 1.74 [1.67, 1.85] | D_f0.3 2.02 [1.94, 2.14]
    position cm, p90:    direct 16.53 [15.31, 17.61] | D 5.61 [5.18, 6.03] | D_f0.3 6.20 [5.78, 6.62]
    attitude deg, median: direct 21.23 [19.95, 22.17] | D 3.96 [3.78, 4.13] | D_f0.3 4.59 [4.37, 4.79]
    learning curve D / D_f0.3: 0.861 [0.835, 0.892]
  chained | kind: entry  n 689 (649 resets)
    position cm, median: direct 6.80 [6.40, 7.33] | D 1.45 [1.33, 1.57] | D_f0.3 1.71 [1.50, 1.91]
    position cm, p90:    direct 17.85 [16.82, 19.53] | D 5.11 [4.48, 5.61] | D_f0.3 6.04 [5.40, 6.35]
    attitude deg, median: direct 23.76 [22.23, 25.46] | D 3.37 [3.08, 3.63] | D_f0.3 4.19 [3.88, 4.50]
    learning curve D / D_f0.3: 0.852 [0.794, 0.940]
  chained | kind: pre-grasp  n 483 (483 resets)
    position cm, median: direct 7.52 [6.87, 8.06] | D 2.06 [1.85, 2.25] | D_f0.3 2.35 [2.12, 2.65]
    position cm, p90:    direct 18.36 [17.24, 21.01] | D 7.40 [6.18, 8.60] | D_f0.3 8.26 [6.63, 9.77]
    attitude deg, median: direct 27.19 [25.05, 29.10] | D 4.61 [4.19, 4.95] | D_f0.3 5.12 [4.66, 5.70]
    learning curve D / D_f0.3: 0.878 [0.807, 0.947]
  chained | kind: relative  n 1138 (845 resets)
    position cm, median: direct 5.71 [5.39, 6.01] | D 1.81 [1.72, 1.89] | D_f0.3 2.07 [1.95, 2.20]
    position cm, p90:    direct 13.85 [12.73, 15.19] | D 5.22 [4.70, 5.77] | D_f0.3 5.72 [5.20, 6.31]
    attitude deg, median: direct 17.88 [16.69, 19.01] | D 4.00 [3.80, 4.24] | D_f0.3 4.63 [4.36, 4.94]
    learning curve D / D_f0.3: 0.875 [0.832, 0.915]

== data3b band_x: 3646 kept segments from 3084 resets
  all | all: all  n 3646 (3084 resets)
    position cm, median: direct 5.80 [5.63, 5.94] | D 1.35 [1.30, 1.39] | D_f0.3 1.50 [1.45, 1.55]
    position cm, p90:    direct 12.80 [12.30, 13.25] | D 3.82 [3.61, 3.99] | D_f0.3 4.28 [4.08, 4.43]
    attitude deg, median: direct 21.62 [20.68, 22.55] | D 3.17 [3.07, 3.26] | D_f0.3 3.44 [3.35, 3.58]
    learning curve D / D_f0.3: 0.900 [0.876, 0.924]
  all | kind: entry  n 1111 (1100 resets)
    position cm, median: direct 5.98 [5.70, 6.28] | D 1.13 [1.08, 1.20] | D_f0.3 1.29 [1.22, 1.38]
    position cm, p90:    direct 13.24 [12.27, 13.86] | D 3.26 [3.02, 3.54] | D_f0.3 3.73 [3.40, 4.13]
    attitude deg, median: direct 21.77 [20.38, 23.09] | D 2.83 [2.70, 2.98] | D_f0.3 3.06 [2.86, 3.19]
    learning curve D / D_f0.3: 0.878 [0.836, 0.924]
  all | kind: pre-grasp  n 1056 (1043 resets)
    position cm, median: direct 5.86 [5.55, 6.14] | D 1.14 [1.08, 1.24] | D_f0.3 1.26 [1.15, 1.37]
    position cm, p90:    direct 12.99 [12.37, 14.03] | D 3.82 [3.55, 4.06] | D_f0.3 4.24 [3.83, 4.51]
    attitude deg, median: direct 24.84 [23.06, 26.61] | D 2.84 [2.64, 3.02] | D_f0.3 3.06 [2.93, 3.27]
    learning curve D / D_f0.3: 0.904 [0.853, 0.971]
  all | kind: relative  n 1479 (1407 resets)
    position cm, median: direct 5.65 [5.40, 5.85] | D 1.61 [1.53, 1.70] | D_f0.3 1.79 [1.69, 1.85]
    position cm, p90:    direct 12.29 [11.89, 13.13] | D 4.23 [3.97, 4.61] | D_f0.3 4.65 [4.30, 4.95]
    attitude deg, median: direct 19.92 [18.87, 20.79] | D 3.63 [3.50, 3.80] | D_f0.3 4.02 [3.85, 4.18]
    learning curve D / D_f0.3: 0.899 [0.866, 0.942]
  first | all: all  n 463 (463 resets)
    position cm, median: direct 5.34 [5.12, 5.84] | D 0.61 [0.57, 0.66] | D_f0.3 0.71 [0.68, 0.75]
    position cm, p90:    direct 10.31 [9.40, 11.55] | D 1.70 [1.51, 1.91] | D_f0.3 1.95 [1.66, 2.27]
    attitude deg, median: direct 22.76 [20.79, 25.31] | D 1.67 [1.53, 1.80] | D_f0.3 1.87 [1.77, 2.00]
    learning curve D / D_f0.3: 0.859 [0.800, 0.924]
  first | kind: entry: no segments
  first | kind: pre-grasp  n 358 (358 resets)
    position cm, median: direct 5.28 [4.82, 5.82] | D 0.59 [0.53, 0.65] | D_f0.3 0.69 [0.65, 0.72]
    position cm, p90:    direct 9.78 [8.96, 11.37] | D 1.62 [1.37, 1.89] | D_f0.3 1.92 [1.58, 2.27]
    attitude deg, median: direct 23.38 [20.61, 25.55] | D 1.63 [1.49, 1.78] | D_f0.3 1.82 [1.64, 1.99]
    learning curve D / D_f0.3: 0.852 [0.791, 0.934]
  first | kind: relative  n 105 (105 resets)
    position cm, median: direct 5.83 [5.03, 6.60] | D 0.66 [0.61, 0.77] | D_f0.3 0.82 [0.73, 0.92]
    position cm, p90:    direct 12.17 [9.83, 13.26] | D 1.82 [1.51, 2.97] | D_f0.3 2.09 [1.47, 2.95]
    attitude deg, median: direct 22.14 [18.65, 26.32] | D 1.80 [1.50, 2.17] | D_f0.3 1.99 [1.87, 2.35]
    learning curve D / D_f0.3: 0.804 [0.742, 0.952]
  chained | all: all  n 3183 (2768 resets)
    position cm, median: direct 5.85 [5.68, 6.01] | D 1.47 [1.43, 1.52] | D_f0.3 1.66 [1.60, 1.71]
    position cm, p90:    direct 13.13 [12.61, 13.55] | D 4.00 [3.83, 4.21] | D_f0.3 4.47 [4.29, 4.70]
    attitude deg, median: direct 21.47 [20.54, 22.38] | D 3.41 [3.32, 3.54] | D_f0.3 3.76 [3.61, 3.92]
    learning curve D / D_f0.3: 0.891 [0.869, 0.913]
  chained | kind: entry  n 1111 (1100 resets)
    position cm, median: direct 5.98 [5.70, 6.28] | D 1.13 [1.08, 1.20] | D_f0.3 1.29 [1.21, 1.37]
    position cm, p90:    direct 13.24 [12.25, 13.77] | D 3.26 [3.02, 3.55] | D_f0.3 3.73 [3.40, 4.15]
    attitude deg, median: direct 21.77 [20.48, 22.96] | D 2.83 [2.68, 2.98] | D_f0.3 3.06 [2.87, 3.20]
    learning curve D / D_f0.3: 0.878 [0.837, 0.923]
  chained | kind: pre-grasp  n 698 (698 resets)
    position cm, median: direct 6.42 [5.82, 6.80] | D 1.59 [1.50, 1.71] | D_f0.3 1.78 [1.65, 1.92]
    position cm, p90:    direct 14.31 [13.14, 15.11] | D 4.33 [4.02, 4.95] | D_f0.3 4.97 [4.50, 5.47]
    attitude deg, median: direct 26.03 [23.64, 28.17] | D 3.69 [3.42, 3.93] | D_f0.3 3.99 [3.67, 4.12]
    learning curve D / D_f0.3: 0.893 [0.842, 0.957]
  chained | kind: relative  n 1374 (1314 resets)
    position cm, median: direct 5.64 [5.39, 5.87] | D 1.70 [1.60, 1.79] | D_f0.3 1.86 [1.79, 1.95]
    position cm, p90:    direct 12.29 [11.84, 13.15] | D 4.38 [4.03, 4.71] | D_f0.3 4.75 [4.34, 5.15]
    attitude deg, median: direct 19.83 [18.45, 20.56] | D 3.80 [3.62, 4.06] | D_f0.3 4.18 [4.03, 4.40]
    learning curve D / D_f0.3: 0.918 [0.873, 0.947]

== data3b band_z: 2661 kept segments from 2011 resets
  all | all: all  n 2661 (2011 resets)
    position cm, median: direct 5.47 [5.29, 5.66] | D 1.38 [1.32, 1.45] | D_f0.3 1.53 [1.47, 1.59]
    position cm, p90:    direct 12.04 [11.60, 12.61] | D 4.08 [3.78, 4.43] | D_f0.3 4.60 [4.31, 4.91]
    attitude deg, median: direct 16.40 [15.64, 17.06] | D 3.09 [2.99, 3.19] | D_f0.3 3.32 [3.20, 3.46]
    learning curve D / D_f0.3: 0.905 [0.875, 0.937]
  all | kind: entry  n 705 (698 resets)
    position cm, median: direct 5.83 [5.54, 6.14] | D 1.11 [1.02, 1.20] | D_f0.3 1.25 [1.16, 1.34]
    position cm, p90:    direct 13.08 [12.13, 14.42] | D 3.52 [3.12, 3.98] | D_f0.3 4.15 [3.75, 4.69]
    attitude deg, median: direct 15.57 [14.39, 16.86] | D 2.69 [2.54, 2.90] | D_f0.3 3.02 [2.79, 3.23]
    learning curve D / D_f0.3: 0.882 [0.835, 0.951]
  all | kind: pre-grasp  n 690 (687 resets)
    position cm, median: direct 5.48 [5.18, 5.84] | D 1.16 [1.07, 1.25] | D_f0.3 1.28 [1.18, 1.36]
    position cm, p90:    direct 11.92 [10.90, 13.20] | D 3.43 [2.99, 4.06] | D_f0.3 3.66 [3.25, 4.60]
    attitude deg, median: direct 18.31 [17.32, 19.15] | D 2.68 [2.57, 2.92] | D_f0.3 2.94 [2.79, 3.09]
    learning curve D / D_f0.3: 0.906 [0.859, 0.970]
  all | kind: relative  n 1266 (1166 resets)
    position cm, median: direct 5.21 [5.02, 5.45] | D 1.65 [1.57, 1.77] | D_f0.3 1.83 [1.75, 1.91]
    position cm, p90:    direct 11.60 [10.79, 12.09] | D 4.59 [4.20, 4.98] | D_f0.3 5.05 [4.67, 5.43]
    attitude deg, median: direct 15.72 [14.79, 16.58] | D 3.54 [3.40, 3.74] | D_f0.3 3.82 [3.62, 4.02]
    learning curve D / D_f0.3: 0.904 [0.862, 0.957]
  first | all: all  n 384 (384 resets)
    position cm, median: direct 5.14 [4.76, 5.44] | D 0.62 [0.56, 0.70] | D_f0.3 0.68 [0.62, 0.75]
    position cm, p90:    direct 10.72 [9.97, 11.71] | D 2.01 [1.69, 2.34] | D_f0.3 2.39 [1.99, 2.73]
    attitude deg, median: direct 15.71 [14.28, 17.34] | D 1.65 [1.53, 1.82] | D_f0.3 1.82 [1.67, 1.97]
    learning curve D / D_f0.3: 0.917 [0.834, 1.016]
  first | kind: entry: no segments
  first | kind: pre-grasp  n 228 (228 resets)
    position cm, median: direct 5.19 [4.78, 5.62] | D 0.60 [0.54, 0.70] | D_f0.3 0.65 [0.60, 0.73]
    position cm, p90:    direct 10.66 [9.57, 12.00] | D 1.67 [1.26, 1.90] | D_f0.3 1.84 [1.52, 2.38]
    attitude deg, median: direct 17.83 [15.71, 19.50] | D 1.66 [1.53, 1.84] | D_f0.3 1.78 [1.53, 1.95]
    learning curve D / D_f0.3: 0.927 [0.824, 1.047]
  first | kind: relative  n 156 (156 resets)
    position cm, median: direct 5.01 [4.33, 5.68] | D 0.66 [0.53, 0.83] | D_f0.3 0.82 [0.61, 0.97]
    position cm, p90:    direct 10.86 [9.47, 13.22] | D 2.32 [1.99, 3.19] | D_f0.3 2.96 [2.33, 4.13]
    attitude deg, median: direct 12.88 [11.46, 15.32] | D 1.65 [1.35, 2.00] | D_f0.3 1.86 [1.66, 2.23]
    learning curve D / D_f0.3: 0.804 [0.723, 1.048]
  chained | all: all  n 2277 (1815 resets)
    position cm, median: direct 5.55 [5.37, 5.73] | D 1.54 [1.49, 1.59] | D_f0.3 1.68 [1.60, 1.75]
    position cm, p90:    direct 12.21 [11.71, 13.12] | D 4.42 [4.05, 4.74] | D_f0.3 4.90 [4.60, 5.25]
    attitude deg, median: direct 16.49 [15.79, 17.16] | D 3.39 [3.24, 3.53] | D_f0.3 3.67 [3.53, 3.81]
    learning curve D / D_f0.3: 0.919 [0.888, 0.946]
  chained | kind: entry  n 705 (698 resets)
    position cm, median: direct 5.83 [5.56, 6.12] | D 1.11 [1.02, 1.20] | D_f0.3 1.25 [1.15, 1.34]
    position cm, p90:    direct 13.08 [12.13, 14.44] | D 3.52 [3.13, 3.97] | D_f0.3 4.15 [3.78, 4.70]
    attitude deg, median: direct 15.57 [14.43, 16.66] | D 2.69 [2.54, 2.90] | D_f0.3 3.02 [2.81, 3.23]
    learning curve D / D_f0.3: 0.882 [0.833, 0.953]
  chained | kind: pre-grasp  n 462 (462 resets)
    position cm, median: direct 5.73 [5.25, 6.18] | D 1.52 [1.44, 1.65] | D_f0.3 1.58 [1.50, 1.66]
    position cm, p90:    direct 12.76 [11.26, 13.98] | D 4.29 [3.62, 4.97] | D_f0.3 4.76 [3.75, 5.49]
    attitude deg, median: direct 18.54 [17.55, 19.89] | D 3.44 [3.17, 3.82] | D_f0.3 3.67 [3.37, 3.94]
    learning curve D / D_f0.3: 0.956 [0.917, 1.028]
  chained | kind: relative  n 1110 (1038 resets)
    position cm, median: direct 5.26 [5.03, 5.60] | D 1.82 [1.71, 1.89] | D_f0.3 1.94 [1.87, 2.01]
    position cm, p90:    direct 11.65 [10.79, 12.36] | D 4.79 [4.43, 5.30] | D_f0.3 5.30 [4.85, 5.77]
    attitude deg, median: direct 16.02 [15.10, 17.02] | D 3.81 [3.63, 3.96] | D_f0.3 4.14 [3.94, 4.36]
    learning curve D / D_f0.3: 0.940 [0.895, 0.973]

== data3b band_yaw: 3308 kept segments from 2491 resets
  all | all: all  n 3308 (2491 resets)
    position cm, median: direct 5.97 [5.79, 6.20] | D 1.51 [1.44, 1.58] | D_f0.3 1.67 [1.60, 1.74]
    position cm, p90:    direct 14.08 [13.37, 14.99] | D 4.70 [4.44, 5.03] | D_f0.3 5.27 [4.98, 5.62]
    attitude deg, median: direct 21.41 [20.66, 22.47] | D 3.54 [3.42, 3.66] | D_f0.3 3.85 [3.73, 4.01]
    learning curve D / D_f0.3: 0.901 [0.873, 0.931]
  all | kind: entry  n 901 (890 resets)
    position cm, median: direct 6.53 [6.28, 6.80] | D 1.37 [1.30, 1.48] | D_f0.3 1.53 [1.42, 1.65]
    position cm, p90:    direct 15.38 [13.88, 16.37] | D 3.93 [3.67, 4.43] | D_f0.3 4.75 [4.45, 5.17]
    attitude deg, median: direct 24.32 [22.73, 25.27] | D 3.44 [3.17, 3.63] | D_f0.3 3.83 [3.63, 4.05]
    learning curve D / D_f0.3: 0.899 [0.852, 0.956]
  all | kind: pre-grasp  n 944 (928 resets)
    position cm, median: direct 6.65 [6.27, 7.02] | D 1.45 [1.28, 1.59] | D_f0.3 1.56 [1.42, 1.70]
    position cm, p90:    direct 15.26 [14.24, 16.34] | D 5.26 [4.82, 6.02] | D_f0.3 5.84 [5.19, 6.22]
    attitude deg, median: direct 25.83 [24.27, 27.80] | D 3.27 [3.07, 3.50] | D_f0.3 3.56 [3.39, 3.84]
    learning curve D / D_f0.3: 0.928 [0.851, 0.985]
  all | kind: relative  n 1463 (1375 resets)
    position cm, median: direct 5.31 [5.12, 5.51] | D 1.61 [1.54, 1.70] | D_f0.3 1.81 [1.73, 1.91]
    position cm, p90:    direct 12.13 [11.66, 13.23] | D 4.81 [4.44, 5.17] | D_f0.3 5.31 [4.96, 5.88]
    attitude deg, median: direct 17.97 [17.09, 18.93] | D 3.78 [3.60, 3.95] | D_f0.3 4.07 [3.86, 4.37]
    learning curve D / D_f0.3: 0.892 [0.850, 0.928]
  first | all: all  n 583 (583 resets)
    position cm, median: direct 4.58 [4.21, 4.91] | D 0.66 [0.62, 0.72] | D_f0.3 0.77 [0.71, 0.83]
    position cm, p90:    direct 10.97 [10.20, 11.51] | D 2.17 [1.91, 2.69] | D_f0.3 2.54 [2.02, 3.15]
    attitude deg, median: direct 19.35 [17.36, 21.00] | D 1.88 [1.72, 2.03] | D_f0.3 1.99 [1.84, 2.19]
    learning curve D / D_f0.3: 0.860 [0.799, 0.943]
  first | kind: entry: no segments
  first | kind: pre-grasp  n 294 (294 resets)
    position cm, median: direct 5.70 [5.16, 6.32] | D 0.63 [0.59, 0.71] | D_f0.3 0.73 [0.67, 0.82]
    position cm, p90:    direct 11.51 [10.62, 13.25] | D 2.61 [2.01, 3.55] | D_f0.3 2.85 [2.18, 3.45]
    attitude deg, median: direct 23.39 [20.20, 25.55] | D 1.84 [1.64, 2.05] | D_f0.3 1.96 [1.79, 2.24]
    learning curve D / D_f0.3: 0.853 [0.775, 0.975]
  first | kind: relative  n 289 (289 resets)
    position cm, median: direct 3.51 [3.21, 3.89] | D 0.71 [0.64, 0.78] | D_f0.3 0.81 [0.71, 0.90]
    position cm, p90:    direct 9.93 [8.70, 10.96] | D 1.90 [1.57, 2.35] | D_f0.3 2.14 [1.85, 2.80]
    attitude deg, median: direct 15.31 [13.70, 17.65] | D 1.92 [1.69, 2.08] | D_f0.3 2.02 [1.81, 2.23]
    learning curve D / D_f0.3: 0.875 [0.786, 0.974]
  chained | all: all  n 2725 (2165 resets)
    position cm, median: direct 6.28 [6.05, 6.49] | D 1.73 [1.67, 1.80] | D_f0.3 1.92 [1.85, 2.01]
    position cm, p90:    direct 15.00 [14.05, 15.53] | D 5.07 [4.82, 5.41] | D_f0.3 5.76 [5.37, 6.17]
    attitude deg, median: direct 21.92 [20.94, 22.98] | D 3.94 [3.82, 4.09] | D_f0.3 4.42 [4.25, 4.62]
    learning curve D / D_f0.3: 0.902 [0.873, 0.930]
  chained | kind: entry  n 901 (890 resets)
    position cm, median: direct 6.53 [6.31, 6.79] | D 1.37 [1.29, 1.48] | D_f0.3 1.53 [1.42, 1.65]
    position cm, p90:    direct 15.38 [13.96, 16.36] | D 3.93 [3.67, 4.40] | D_f0.3 4.75 [4.46, 5.14]
    attitude deg, median: direct 24.32 [22.85, 25.21] | D 3.44 [3.17, 3.63] | D_f0.3 3.83 [3.60, 4.05]
    learning curve D / D_f0.3: 0.899 [0.852, 0.957]
  chained | kind: pre-grasp  n 650 (650 resets)
    position cm, median: direct 7.10 [6.65, 7.61] | D 1.92 [1.82, 2.09] | D_f0.3 2.08 [1.95, 2.27]
    position cm, p90:    direct 16.73 [15.28, 19.04] | D 6.22 [5.27, 7.15] | D_f0.3 6.83 [6.06, 8.04]
    attitude deg, median: direct 27.95 [25.63, 29.14] | D 4.35 [3.96, 4.74] | D_f0.3 4.80 [4.36, 5.14]
    learning curve D / D_f0.3: 0.920 [0.868, 0.988]
  chained | kind: relative  n 1174 (1115 resets)
    position cm, median: direct 5.68 [5.46, 5.95] | D 1.87 [1.78, 2.01] | D_f0.3 2.14 [2.02, 2.28]
    position cm, p90:    direct 12.95 [12.07, 14.09] | D 5.20 [4.86, 5.87] | D_f0.3 5.99 [5.35, 6.62]
    attitude deg, median: direct 18.53 [17.44, 19.53] | D 4.27 [4.05, 4.43] | D_f0.3 4.78 [4.50, 5.12]
    learning curve D / D_f0.3: 0.875 [0.834, 0.925]

== data3b band_pel: 3853 kept segments from 2713 resets
  all | all: all  n 3853 (2713 resets)
    position cm, median: direct 6.40 [6.18, 6.62] | D 1.63 [1.55, 1.70] | D_f0.3 1.83 [1.77, 1.91]
    position cm, p90:    direct 14.92 [14.22, 15.46] | D 5.19 [4.80, 5.56] | D_f0.3 5.67 [5.25, 6.07]
    attitude deg, median: direct 22.05 [21.28, 22.83] | D 3.72 [3.57, 3.88] | D_f0.3 4.21 [4.00, 4.39]
    learning curve D / D_f0.3: 0.889 [0.858, 0.914]
  all | kind: entry  n 959 (950 resets)
    position cm, median: direct 7.14 [6.71, 7.70] | D 1.57 [1.45, 1.71] | D_f0.3 1.82 [1.71, 1.93]
    position cm, p90:    direct 16.67 [15.54, 18.21] | D 5.05 [4.38, 5.77] | D_f0.3 5.62 [5.07, 6.24]
    attitude deg, median: direct 26.38 [24.51, 27.83] | D 3.73 [3.51, 3.93] | D_f0.3 4.29 [4.01, 4.64]
    learning curve D / D_f0.3: 0.865 [0.813, 0.922]
  all | kind: pre-grasp  n 968 (959 resets)
    position cm, median: direct 7.08 [6.81, 7.36] | D 1.63 [1.50, 1.77] | D_f0.3 1.89 [1.74, 2.02]
    position cm, p90:    direct 15.49 [14.69, 16.94] | D 6.29 [5.55, 6.92] | D_f0.3 6.66 [5.83, 7.62]
    attitude deg, median: direct 26.72 [24.97, 28.50] | D 3.83 [3.52, 4.11] | D_f0.3 4.17 [3.80, 4.60]
    learning curve D / D_f0.3: 0.863 [0.805, 0.927]
  all | kind: relative  n 1926 (1828 resets)
    position cm, median: direct 5.70 [5.51, 5.95] | D 1.66 [1.57, 1.74] | D_f0.3 1.83 [1.77, 1.92]
    position cm, p90:    direct 13.35 [12.94, 13.97] | D 4.74 [4.45, 5.17] | D_f0.3 5.16 [4.86, 5.61]
    attitude deg, median: direct 18.52 [17.75, 19.61] | D 3.69 [3.48, 3.88] | D_f0.3 4.16 [3.94, 4.39]
    learning curve D / D_f0.3: 0.905 [0.868, 0.935]
  first | all: all  n 725 (725 resets)
    position cm, median: direct 5.19 [4.92, 5.55] | D 0.86 [0.81, 0.93] | D_f0.3 0.98 [0.90, 1.03]
    position cm, p90:    direct 12.94 [11.58, 13.88] | D 2.62 [2.22, 3.02] | D_f0.3 3.43 [2.91, 3.84]
    attitude deg, median: direct 18.48 [16.41, 20.36] | D 1.95 [1.82, 2.09] | D_f0.3 2.17 [2.04, 2.27]
    learning curve D / D_f0.3: 0.882 [0.836, 0.943]
  first | kind: entry: no segments
  first | kind: pre-grasp  n 308 (308 resets)
    position cm, median: direct 6.30 [5.87, 6.85] | D 0.84 [0.75, 0.95] | D_f0.3 1.02 [0.90, 1.14]
    position cm, p90:    direct 14.53 [13.03, 16.54] | D 3.20 [2.49, 4.81] | D_f0.3 3.91 [3.45, 4.46]
    attitude deg, median: direct 26.69 [24.12, 29.07] | D 2.13 [1.82, 2.33] | D_f0.3 2.32 [2.05, 2.71]
    learning curve D / D_f0.3: 0.824 [0.753, 0.902]
  first | kind: relative  n 417 (417 resets)
    position cm, median: direct 4.57 [4.13, 4.78] | D 0.88 [0.82, 0.94] | D_f0.3 0.94 [0.87, 1.02]
    position cm, p90:    direct 11.14 [9.99, 12.68] | D 2.14 [1.82, 2.78] | D_f0.3 2.80 [2.30, 3.06]
    attitude deg, median: direct 14.02 [12.57, 15.05] | D 1.89 [1.70, 2.00] | D_f0.3 2.10 [1.92, 2.23]
    learning curve D / D_f0.3: 0.935 [0.861, 1.007]
  chained | all: all  n 3128 (2344 resets)
    position cm, median: direct 6.72 [6.51, 6.98] | D 1.86 [1.80, 1.92] | D_f0.3 2.05 [1.99, 2.13]
    position cm, p90:    direct 15.27 [14.69, 15.99] | D 5.62 [5.25, 5.98] | D_f0.3 6.12 [5.69, 6.52]
    attitude deg, median: direct 22.58 [21.77, 23.75] | D 4.20 [4.02, 4.34] | D_f0.3 4.80 [4.60, 5.01]
    learning curve D / D_f0.3: 0.904 [0.879, 0.926]
  chained | kind: entry  n 959 (950 resets)
    position cm, median: direct 7.14 [6.71, 7.68] | D 1.57 [1.43, 1.70] | D_f0.3 1.82 [1.70, 1.92]
    position cm, p90:    direct 16.67 [15.55, 18.19] | D 5.05 [4.41, 5.76] | D_f0.3 5.62 [5.07, 6.19]
    attitude deg, median: direct 26.38 [24.42, 27.73] | D 3.73 [3.50, 3.91] | D_f0.3 4.29 [4.01, 4.62]
    learning curve D / D_f0.3: 0.865 [0.809, 0.924]
  chained | kind: pre-grasp  n 660 (660 resets)
    position cm, median: direct 7.36 [7.08, 7.94] | D 2.08 [1.89, 2.26] | D_f0.3 2.24 [2.13, 2.41]
    position cm, p90:    direct 16.33 [14.94, 18.59] | D 6.90 [6.31, 7.79] | D_f0.3 7.69 [6.65, 8.52]
    attitude deg, median: direct 26.77 [24.31, 29.05] | D 4.73 [4.38, 5.12] | D_f0.3 5.34 [4.90, 5.79]
    learning curve D / D_f0.3: 0.929 [0.862, 0.988]
  chained | kind: relative  n 1509 (1446 resets)
    position cm, median: direct 6.09 [5.85, 6.45] | D 1.94 [1.86, 2.02] | D_f0.3 2.13 [2.04, 2.28]
    position cm, p90:    direct 13.90 [13.29, 14.85] | D 5.31 [4.82, 5.69] | D_f0.3 5.70 [5.25, 6.34]
    attitude deg, median: direct 19.92 [18.71, 20.76] | D 4.31 [4.09, 4.53] | D_f0.3 4.90 [4.62, 5.12]
    learning curve D / D_f0.3: 0.909 [0.864, 0.940]

== data3b edge: 2210 kept segments from 1676 resets
  all | all: all  n 2210 (1676 resets)
    position cm, median: direct 7.72 [7.55, 7.96] | D 2.00 [1.94, 2.10] | D_f0.3 2.34 [2.25, 2.42]
    position cm, p90:    direct 14.09 [13.66, 14.47] | D 4.82 [4.54, 5.10] | D_f0.3 5.37 [5.15, 5.69]
    attitude deg, median: direct 31.21 [29.95, 32.53] | D 5.13 [4.98, 5.29] | D_f0.3 6.07 [5.82, 6.34]
    learning curve D / D_f0.3: 0.855 [0.833, 0.886]
  all | kind: entry  n 343 (343 resets)
    position cm, median: direct 7.80 [7.33, 8.48] | D 1.85 [1.65, 1.97] | D_f0.3 2.19 [2.01, 2.41]
    position cm, p90:    direct 15.67 [14.02, 17.26] | D 4.52 [4.05, 5.71] | D_f0.3 4.87 [4.53, 6.08]
    attitude deg, median: direct 30.63 [27.42, 33.69] | D 5.47 [5.17, 6.00] | D_f0.3 6.43 [5.86, 6.98]
    learning curve D / D_f0.3: 0.843 [0.770, 0.908]
  all | kind: pre-grasp  n 477 (475 resets)
    position cm, median: direct 9.00 [8.64, 9.39] | D 1.96 [1.79, 2.16] | D_f0.3 2.37 [2.16, 2.60]
    position cm, p90:    direct 16.25 [15.22, 16.87] | D 5.35 [4.76, 6.27] | D_f0.3 6.01 [5.35, 6.62]
    attitude deg, median: direct 41.10 [37.84, 44.10] | D 4.87 [4.43, 5.21] | D_f0.3 6.10 [5.73, 6.45]
    learning curve D / D_f0.3: 0.831 [0.771, 0.899]
  all | kind: relative  n 1390 (1223 resets)
    position cm, median: direct 7.32 [7.02, 7.59] | D 2.09 [1.98, 2.17] | D_f0.3 2.36 [2.28, 2.49]
    position cm, p90:    direct 12.97 [12.65, 13.30] | D 4.72 [4.44, 4.97] | D_f0.3 5.27 [4.93, 5.57]
    attitude deg, median: direct 28.89 [27.42, 30.02] | D 5.12 [4.94, 5.32] | D_f0.3 5.98 [5.66, 6.34]
    learning curve D / D_f0.3: 0.885 [0.845, 0.913]
  first | all: all  n 367 (367 resets)
    position cm, median: direct 8.18 [7.85, 8.61] | D 1.35 [1.19, 1.47] | D_f0.3 1.48 [1.36, 1.64]
    position cm, p90:    direct 13.43 [12.68, 14.48] | D 3.12 [2.81, 3.38] | D_f0.3 3.55 [3.28, 4.02]
    attitude deg, median: direct 29.69 [27.17, 32.10] | D 3.15 [2.98, 3.44] | D_f0.3 4.09 [3.83, 4.55]
    learning curve D / D_f0.3: 0.909 [0.826, 0.989]
  first | kind: entry: no segments
  first | kind: pre-grasp  n 157 (157 resets)
    position cm, median: direct 8.61 [7.96, 9.12] | D 1.32 [1.15, 1.48] | D_f0.3 1.50 [1.36, 1.79]
    position cm, p90:    direct 15.00 [13.43, 16.95] | D 3.46 [2.82, 4.41] | D_f0.3 4.03 [3.50, 5.12]
    attitude deg, median: direct 32.66 [30.41, 37.71] | D 2.92 [2.60, 3.17] | D_f0.3 3.91 [3.45, 4.31]
    learning curve D / D_f0.3: 0.881 [0.737, 0.989]
  first | kind: relative  n 210 (210 resets)
    position cm, median: direct 7.97 [7.37, 8.52] | D 1.36 [1.19, 1.52] | D_f0.3 1.45 [1.31, 1.63]
    position cm, p90:    direct 12.44 [11.49, 13.31] | D 3.02 [2.66, 3.26] | D_f0.3 3.31 [2.86, 3.77]
    attitude deg, median: direct 26.72 [23.40, 30.05] | D 3.43 [3.10, 3.99] | D_f0.3 4.53 [3.88, 4.96]
    learning curve D / D_f0.3: 0.939 [0.827, 1.050]
  chained | all: all  n 1843 (1464 resets)
    position cm, median: direct 7.64 [7.46, 7.90] | D 2.15 [2.09, 2.26] | D_f0.3 2.54 [2.42, 2.63]
    position cm, p90:    direct 14.23 [13.75, 14.66] | D 5.14 [4.83, 5.47] | D_f0.3 5.72 [5.38, 6.08]
    attitude deg, median: direct 31.53 [30.29, 33.01] | D 5.55 [5.34, 5.77] | D_f0.3 6.58 [6.35, 6.91]
    learning curve D / D_f0.3: 0.847 [0.824, 0.881]
  chained | kind: entry  n 343 (343 resets)
    position cm, median: direct 7.80 [7.34, 8.48] | D 1.85 [1.66, 1.98] | D_f0.3 2.19 [2.01, 2.41]
    position cm, p90:    direct 15.67 [14.03, 17.28] | D 4.52 [4.03, 5.71] | D_f0.3 4.87 [4.54, 6.06]
    attitude deg, median: direct 30.63 [27.48, 33.76] | D 5.47 [5.17, 6.00] | D_f0.3 6.43 [5.86, 6.99]
    learning curve D / D_f0.3: 0.843 [0.772, 0.911]
  chained | kind: pre-grasp  n 320 (320 resets)
    position cm, median: direct 9.32 [8.81, 10.01] | D 2.49 [2.19, 2.74] | D_f0.3 2.86 [2.58, 3.14]
    position cm, p90:    direct 16.43 [15.67, 17.11] | D 6.22 [5.27, 6.67] | D_f0.3 6.53 [5.73, 7.59]
    attitude deg, median: direct 44.54 [41.10, 48.53] | D 6.10 [5.59, 6.46] | D_f0.3 7.55 [6.92, 8.19]
    learning curve D / D_f0.3: 0.871 [0.790, 0.953]
  chained | kind: relative  n 1180 (1059 resets)
    position cm, median: direct 7.18 [6.86, 7.43] | D 2.22 [2.11, 2.30] | D_f0.3 2.56 [2.43, 2.65]
    position cm, p90:    direct 13.04 [12.69, 13.46] | D 4.95 [4.63, 5.32] | D_f0.3 5.54 [5.26, 6.04]
    attitude deg, median: direct 29.08 [27.65, 30.40] | D 5.39 [5.13, 5.67] | D_f0.3 6.40 [6.04, 6.68]
    learning curve D / D_f0.3: 0.867 [0.829, 0.899]

SIMPLE val (data3 val, all, kept): D 1.592 cm [1.505, 1.678] (n 3247, 2375 resets); learning curve D / D_f0.3 0.862 (0.8283453742760041, 0.9002936972573642); test_iid: D 1.3093349933624268, curve 0.8310638693904976
```

### 这一批数据（eval_new.txt，原文）
```
models [('D', '/workspace/code/locomanipulation-selfwm/outputs/selfmodel_simpledata2_vastgpu_20261128/train/cmp/E3_ensemble_f1'), ('D_f0.3', '/workspace/code/locomanipulation-selfwm/outputs/selfmodel_simpledata2_vastgpu_20261128/train/cmp/E3_ensemble_f0.3')]; device cuda; FDVEL True

== data3 val: 3195 kept segments from 2347 resets
  all | all: all  n 3195 (2347 resets)
    position cm, median: direct 8.14 [7.91, 8.37] | D 1.62 [1.55, 1.71] | D_f0.3 1.95 [1.86, 2.03]
    position cm, p90:    direct 19.17 [18.43, 20.05] | D 6.75 [6.27, 7.17] | D_f0.3 7.45 [7.01, 7.94]
    attitude deg, median: direct 33.23 [31.96, 34.40] | D 3.97 [3.78, 4.15] | D_f0.3 4.63 [4.44, 4.84]
    learning curve D / D_f0.3: 0.832 [0.803, 0.865]
  first | all: all  n 1620 (1620 resets)
    position cm, median: direct 7.08 [6.85, 7.33] | D 0.95 [0.89, 1.01] | D_f0.3 1.12 [1.05, 1.18]
    position cm, p90:    direct 16.38 [15.60, 17.39] | D 3.68 [3.31, 4.02] | D_f0.3 4.10 [3.72, 4.70]
    attitude deg, median: direct 30.81 [29.04, 32.69] | D 2.38 [2.26, 2.48] | D_f0.3 2.75 [2.63, 2.92]
    learning curve D / D_f0.3: 0.851 [0.813, 0.895]
  first | start: in place  n 1068 (1068 resets)
    position cm, median: direct 6.63 [6.37, 7.03] | D 0.67 [0.64, 0.74] | D_f0.3 0.84 [0.78, 0.89]
    position cm, p90:    direct 15.63 [14.47, 16.70] | D 2.94 [2.59, 3.27] | D_f0.3 3.32 [2.89, 3.70]
    attitude deg, median: direct 29.65 [27.97, 31.52] | D 1.86 [1.75, 1.95] | D_f0.3 2.19 [2.04, 2.35]
    learning curve D / D_f0.3: 0.803 [0.764, 0.865]
  first | start: walk first, task walk: no segments
  first | start: walk first, d3 walk  n 552 (552 resets)
    position cm, median: direct 8.06 [7.54, 8.67] | D 1.56 [1.43, 1.69] | D_f0.3 1.89 [1.72, 2.06]
    position cm, p90:    direct 17.89 [15.94, 19.00] | D 4.59 [3.98, 5.34] | D_f0.3 5.76 [4.71, 7.05]
    attitude deg, median: direct 33.67 [29.92, 36.20] | D 3.68 [3.35, 4.02] | D_f0.3 4.41 [4.02, 4.74]
    learning curve D / D_f0.3: 0.826 [0.764, 0.898]
  chained | all: all  n 1575 (1575 resets)
    position cm, median: direct 9.28 [8.94, 9.73] | D 2.74 [2.60, 2.91] | D_f0.3 3.13 [2.96, 3.28]
    position cm, p90:    direct 21.31 [20.61, 22.31] | D 8.60 [7.94, 9.15] | D_f0.3 9.84 [9.06, 10.50]
    attitude deg, median: direct 35.48 [33.77, 37.02] | D 6.44 [6.05, 6.90] | D_f0.3 7.52 [7.14, 7.87]
    learning curve D / D_f0.3: 0.877 [0.840, 0.921]

== data3 test_iid: 3069 kept segments from 2228 resets
  all | all: all  n 3069 (2228 resets)
    position cm, median: direct 7.50 [7.31, 7.71] | D 1.33 [1.27, 1.40] | D_f0.3 1.55 [1.48, 1.63]
    position cm, p90:    direct 18.11 [17.23, 18.81] | D 5.76 [5.43, 6.16] | D_f0.3 6.47 [6.08, 6.83]
    attitude deg, median: direct 31.50 [30.53, 32.71] | D 3.29 [3.17, 3.47] | D_f0.3 3.91 [3.75, 4.11]
    learning curve D / D_f0.3: 0.858 [0.827, 0.892]
  first | all: all  n 1588 (1588 resets)
    position cm, median: direct 6.58 [6.26, 6.79] | D 0.75 [0.72, 0.79] | D_f0.3 0.89 [0.85, 0.94]
    position cm, p90:    direct 14.68 [13.59, 15.46] | D 2.78 [2.57, 3.26] | D_f0.3 3.28 [2.89, 3.64]
    attitude deg, median: direct 28.84 [27.21, 30.57] | D 1.97 [1.89, 2.05] | D_f0.3 2.29 [2.20, 2.41]
    learning curve D / D_f0.3: 0.844 [0.805, 0.883]
  first | start: in place  n 1050 (1050 resets)
    position cm, median: direct 6.44 [6.11, 6.79] | D 0.68 [0.63, 0.72] | D_f0.3 0.80 [0.76, 0.84]
    position cm, p90:    direct 13.61 [13.18, 14.96] | D 2.46 [2.14, 3.13] | D_f0.3 2.97 [2.58, 3.33]
    attitude deg, median: direct 28.68 [26.98, 30.40] | D 1.81 [1.70, 1.90] | D_f0.3 2.10 [2.00, 2.24]
    learning curve D / D_f0.3: 0.850 [0.800, 0.895]
  first | start: walk first, task walk  n 538 (538 resets)
    position cm, median: direct 6.68 [6.20, 7.25] | D 0.90 [0.82, 0.95] | D_f0.3 1.10 [1.01, 1.17]
    position cm, p90:    direct 15.48 [14.19, 17.19] | D 3.27 [2.77, 4.06] | D_f0.3 3.84 [3.22, 4.71]
    attitude deg, median: direct 29.71 [26.68, 32.29] | D 2.23 [2.10, 2.39] | D_f0.3 2.69 [2.50, 2.91]
    learning curve D / D_f0.3: 0.815 [0.757, 0.881]
  first | start: walk first, d3 walk: no segments
  chained | all: all  n 1481 (1481 resets)
    position cm, median: direct 8.78 [8.36, 9.19] | D 2.48 [2.35, 2.66] | D_f0.3 2.83 [2.68, 3.01]
    position cm, p90:    direct 21.09 [19.79, 22.19] | D 7.78 [7.22, 8.20] | D_f0.3 8.37 [7.85, 8.95]
    attitude deg, median: direct 34.58 [33.01, 36.32] | D 5.90 [5.64, 6.33] | D_f0.3 6.64 [6.37, 7.05]
    learning curve D / D_f0.3: 0.877 [0.842, 0.923]

== data3 band_x: 4891 kept segments from 4667 resets
  all | all: all  n 4891 (4667 resets)
    position cm, median: direct 6.94 [6.81, 7.07] | D 1.20 [1.16, 1.24] | D_f0.3 1.44 [1.38, 1.49]
    position cm, p90:    direct 14.33 [13.95, 14.79] | D 4.33 [4.19, 4.58] | D_f0.3 5.01 [4.80, 5.25]
    attitude deg, median: direct 31.01 [30.34, 31.96] | D 3.08 [2.99, 3.20] | D_f0.3 3.66 [3.55, 3.79]
    learning curve D / D_f0.3: 0.834 [0.813, 0.860]
  first | all: all  n 2420 (2420 resets)
    position cm, median: direct 6.31 [6.14, 6.49] | D 0.71 [0.69, 0.74] | D_f0.3 0.86 [0.84, 0.89]
    position cm, p90:    direct 12.72 [12.34, 13.21] | D 2.05 [1.93, 2.16] | D_f0.3 2.49 [2.35, 2.62]
    attitude deg, median: direct 30.66 [29.28, 31.90] | D 1.97 [1.91, 2.02] | D_f0.3 2.33 [2.25, 2.43]
    learning curve D / D_f0.3: 0.825 [0.802, 0.854]
  first | start: in place  n 1608 (1608 resets)
    position cm, median: direct 5.87 [5.68, 6.09] | D 0.59 [0.57, 0.61] | D_f0.3 0.73 [0.69, 0.75]
    position cm, p90:    direct 12.12 [11.68, 12.70] | D 1.47 [1.37, 1.61] | D_f0.3 1.91 [1.73, 2.07]
    attitude deg, median: direct 30.18 [28.42, 31.49] | D 1.70 [1.61, 1.76] | D_f0.3 1.99 [1.91, 2.06]
    learning curve D / D_f0.3: 0.809 [0.780, 0.844]
  first | start: walk first, task walk  n 395 (395 resets)
    position cm, median: direct 6.68 [6.04, 7.07] | D 0.79 [0.75, 0.84] | D_f0.3 0.94 [0.88, 1.03]
    position cm, p90:    direct 13.10 [11.42, 14.24] | D 1.75 [1.55, 1.97] | D_f0.3 2.19 [1.89, 2.46]
    attitude deg, median: direct 32.63 [28.70, 35.58] | D 2.15 [1.98, 2.30] | D_f0.3 2.56 [2.41, 2.79]
    learning curve D / D_f0.3: 0.846 [0.770, 0.908]
  first | start: walk first, d3 walk  n 417 (417 resets)
    position cm, median: direct 7.98 [7.50, 8.56] | D 1.50 [1.42, 1.63] | D_f0.3 1.78 [1.63, 1.91]
    position cm, p90:    direct 14.10 [13.25, 15.85] | D 3.57 [3.07, 4.24] | D_f0.3 4.05 [3.67, 4.94]
    attitude deg, median: direct 30.84 [28.39, 34.62] | D 3.58 [3.42, 3.86] | D_f0.3 3.99 [3.72, 4.25]
    learning curve D / D_f0.3: 0.844 [0.786, 0.930]
  chained | all: all  n 2471 (2471 resets)
    position cm, median: direct 7.65 [7.37, 7.85] | D 2.05 [1.98, 2.14] | D_f0.3 2.33 [2.26, 2.42]
    position cm, p90:    direct 15.84 [15.34, 16.44] | D 5.68 [5.40, 6.03] | D_f0.3 6.55 [6.28, 6.88]
    attitude deg, median: direct 31.43 [30.31, 33.00] | D 4.82 [4.67, 4.98] | D_f0.3 5.60 [5.42, 5.87]
    learning curve D / D_f0.3: 0.882 [0.856, 0.909]

== data3 band_z: 2994 kept segments from 2903 resets
  all | all: all  n 2994 (2903 resets)
    position cm, median: direct 6.29 [6.09, 6.45] | D 1.19 [1.14, 1.24] | D_f0.3 1.39 [1.33, 1.44]
    position cm, p90:    direct 13.18 [12.75, 13.60] | D 4.04 [3.84, 4.30] | D_f0.3 4.53 [4.26, 4.82]
    attitude deg, median: direct 23.66 [22.77, 24.35] | D 2.84 [2.74, 2.95] | D_f0.3 3.32 [3.17, 3.49]
    learning curve D / D_f0.3: 0.859 [0.828, 0.887]
  first | all: all  n 1543 (1543 resets)
    position cm, median: direct 5.90 [5.66, 6.12] | D 0.73 [0.70, 0.77] | D_f0.3 0.85 [0.82, 0.89]
    position cm, p90:    direct 12.56 [11.86, 13.00] | D 2.32 [2.08, 2.50] | D_f0.3 2.60 [2.37, 2.90]
    attitude deg, median: direct 22.77 [21.49, 24.16] | D 1.90 [1.82, 1.96] | D_f0.3 2.22 [2.12, 2.33]
    learning curve D / D_f0.3: 0.859 [0.818, 0.900]
  first | start: in place  n 1032 (1032 resets)
    position cm, median: direct 5.79 [5.48, 6.12] | D 0.63 [0.60, 0.65] | D_f0.3 0.71 [0.67, 0.74]
    position cm, p90:    direct 12.61 [11.90, 13.21] | D 1.71 [1.51, 1.89] | D_f0.3 2.02 [1.80, 2.33]
    attitude deg, median: direct 22.10 [20.55, 23.75] | D 1.59 [1.53, 1.70] | D_f0.3 1.89 [1.80, 2.00]
    learning curve D / D_f0.3: 0.887 [0.851, 0.933]
  first | start: walk first, task walk  n 244 (244 resets)
    position cm, median: direct 5.67 [5.18, 6.00] | D 0.81 [0.72, 0.89] | D_f0.3 0.93 [0.90, 1.03]
    position cm, p90:    direct 10.16 [9.71, 11.74] | D 2.03 [1.60, 2.41] | D_f0.3 2.27 [1.87, 2.87]
    attitude deg, median: direct 24.09 [21.43, 26.63] | D 1.99 [1.85, 2.31] | D_f0.3 2.42 [2.22, 2.73]
    learning curve D / D_f0.3: 0.873 [0.768, 0.950]
  first | start: walk first, d3 walk  n 267 (267 resets)
    position cm, median: direct 6.56 [6.06, 7.20] | D 1.40 [1.31, 1.65] | D_f0.3 1.73 [1.53, 1.92]
    position cm, p90:    direct 13.27 [11.96, 14.19] | D 3.55 [2.95, 4.26] | D_f0.3 4.18 [3.37, 4.65]
    attitude deg, median: direct 24.65 [21.17, 27.22] | D 3.17 [2.84, 3.43] | D_f0.3 3.75 [3.34, 3.93]
    learning curve D / D_f0.3: 0.808 [0.746, 0.911]
  chained | all: all  n 1451 (1451 resets)
    position cm, median: direct 6.71 [6.45, 6.98] | D 1.98 [1.89, 2.09] | D_f0.3 2.17 [2.08, 2.24]
    position cm, p90:    direct 13.87 [13.29, 14.79] | D 5.13 [4.87, 5.59] | D_f0.3 5.93 [5.53, 6.24]
    attitude deg, median: direct 24.08 [23.27, 25.22] | D 4.57 [4.32, 4.80] | D_f0.3 5.08 [4.84, 5.36]
    learning curve D / D_f0.3: 0.912 [0.878, 0.949]

== data3 band_yaw: 3072 kept segments from 2989 resets
  all | all: all  n 3072 (2989 resets)
    position cm, median: direct 7.13 [6.96, 7.33] | D 1.48 [1.42, 1.53] | D_f0.3 1.73 [1.64, 1.82]
    position cm, p90:    direct 16.65 [16.07, 17.40] | D 5.92 [5.62, 6.22] | D_f0.3 6.87 [6.51, 7.36]
    attitude deg, median: direct 30.17 [28.84, 31.23] | D 3.52 [3.36, 3.73] | D_f0.3 4.14 [3.98, 4.36]
    learning curve D / D_f0.3: 0.853 [0.823, 0.884]
  first | all: all  n 1551 (1551 resets)
    position cm, median: direct 6.37 [6.08, 6.57] | D 0.78 [0.73, 0.83] | D_f0.3 0.96 [0.89, 1.02]
    position cm, p90:    direct 13.69 [12.96, 14.40] | D 3.36 [2.98, 3.82] | D_f0.3 4.06 [3.53, 4.41]
    attitude deg, median: direct 28.13 [26.88, 29.74] | D 2.03 [1.95, 2.15] | D_f0.3 2.50 [2.38, 2.63]
    learning curve D / D_f0.3: 0.811 [0.770, 0.863]
  first | start: in place  n 1028 (1028 resets)
    position cm, median: direct 6.20 [5.91, 6.46] | D 0.63 [0.60, 0.67] | D_f0.3 0.78 [0.73, 0.83]
    position cm, p90:    direct 13.06 [12.24, 14.40] | D 2.44 [2.12, 2.91] | D_f0.3 3.12 [2.60, 3.49]
    attitude deg, median: direct 27.94 [26.37, 29.41] | D 1.81 [1.71, 1.89] | D_f0.3 2.16 [1.99, 2.28]
    learning curve D / D_f0.3: 0.807 [0.772, 0.859]
  first | start: walk first, task walk  n 269 (269 resets)
    position cm, median: direct 5.88 [5.37, 6.52] | D 0.87 [0.75, 1.00] | D_f0.3 1.02 [0.93, 1.17]
    position cm, p90:    direct 13.09 [12.22, 14.28] | D 3.29 [2.46, 3.95] | D_f0.3 3.35 [2.69, 5.14]
    attitude deg, median: direct 26.07 [22.01, 29.54] | D 2.12 [1.92, 2.37] | D_f0.3 2.72 [2.42, 2.96]
    learning curve D / D_f0.3: 0.860 [0.752, 0.949]
  first | start: walk first, d3 walk  n 254 (254 resets)
    position cm, median: direct 7.80 [7.18, 8.71] | D 1.80 [1.57, 2.05] | D_f0.3 2.01 [1.82, 2.28]
    position cm, p90:    direct 16.15 [13.76, 17.22] | D 5.19 [4.50, 6.06] | D_f0.3 6.25 [5.20, 7.13]
    attitude deg, median: direct 33.43 [28.39, 35.96] | D 3.99 [3.42, 4.42] | D_f0.3 4.66 [4.09, 5.25]
    learning curve D / D_f0.3: 0.894 [0.784, 0.984]
  chained | all: all  n 1521 (1521 resets)
    position cm, median: direct 8.12 [7.76, 8.45] | D 2.43 [2.32, 2.61] | D_f0.3 2.83 [2.70, 2.93]
    position cm, p90:    direct 19.56 [18.36, 20.24] | D 7.50 [7.04, 8.02] | D_f0.3 8.69 [8.16, 9.51]
    attitude deg, median: direct 31.68 [30.28, 33.60] | D 5.70 [5.45, 6.01] | D_f0.3 6.65 [6.32, 6.98]
    learning curve D / D_f0.3: 0.859 [0.832, 0.910]

== data3 band_pel: 4253 kept segments from 4107 resets
  all | all: all  n 4253 (4107 resets)
    position cm, median: direct 8.05 [7.82, 8.26] | D 1.61 [1.56, 1.67] | D_f0.3 1.92 [1.84, 2.00]
    position cm, p90:    direct 18.62 [18.05, 19.03] | D 6.55 [6.24, 6.99] | D_f0.3 7.45 [6.88, 7.85]
    attitude deg, median: direct 32.90 [31.86, 33.71] | D 3.86 [3.72, 4.01] | D_f0.3 4.62 [4.46, 4.78]
    learning curve D / D_f0.3: 0.839 [0.813, 0.868]
  first | all: all  n 2189 (2189 resets)
    position cm, median: direct 7.14 [6.91, 7.39] | D 0.99 [0.92, 1.03] | D_f0.3 1.18 [1.12, 1.24]
    position cm, p90:    direct 16.55 [16.03, 17.30] | D 4.10 [3.70, 4.55] | D_f0.3 4.92 [4.54, 5.31]
    attitude deg, median: direct 32.13 [30.80, 33.39] | D 2.44 [2.35, 2.54] | D_f0.3 2.88 [2.75, 3.05]
    learning curve D / D_f0.3: 0.837 [0.795, 0.872]
  first | start: in place  n 1450 (1450 resets)
    position cm, median: direct 7.02 [6.76, 7.32] | D 0.82 [0.78, 0.87] | D_f0.3 0.99 [0.94, 1.05]
    position cm, p90:    direct 16.49 [16.00, 17.64] | D 3.51 [3.00, 3.86] | D_f0.3 4.23 [3.68, 4.92]
    attitude deg, median: direct 31.83 [30.16, 33.63] | D 2.10 [1.99, 2.20] | D_f0.3 2.46 [2.34, 2.59]
    learning curve D / D_f0.3: 0.825 [0.787, 0.869]
  first | start: walk first, task walk  n 379 (379 resets)
    position cm, median: direct 6.58 [6.14, 6.94] | D 1.02 [0.90, 1.14] | D_f0.3 1.18 [1.07, 1.34]
    position cm, p90:    direct 15.03 [13.19, 16.28] | D 3.26 [2.82, 4.47] | D_f0.3 4.26 [3.50, 5.15]
    attitude deg, median: direct 29.85 [25.45, 33.23] | D 2.58 [2.39, 2.84] | D_f0.3 3.07 [2.72, 3.25]
    learning curve D / D_f0.3: 0.864 [0.780, 0.949]
  first | start: walk first, d3 walk  n 360 (360 resets)
    position cm, median: direct 8.91 [8.02, 9.52] | D 2.00 [1.82, 2.16] | D_f0.3 2.26 [2.04, 2.42]
    position cm, p90:    direct 17.97 [16.75, 19.19] | D 6.04 [4.68, 7.07] | D_f0.3 6.44 [5.58, 8.19]
    attitude deg, median: direct 35.04 [32.13, 39.15] | D 4.54 [4.09, 4.99] | D_f0.3 5.07 [4.50, 5.45]
    learning curve D / D_f0.3: 0.884 [0.817, 0.995]
  chained | all: all  n 2064 (2064 resets)
    position cm, median: direct 9.18 [8.86, 9.49] | D 2.60 [2.45, 2.71] | D_f0.3 3.02 [2.89, 3.12]
    position cm, p90:    direct 20.72 [19.54, 21.62] | D 8.19 [7.74, 8.76] | D_f0.3 9.36 [8.64, 10.05]
    attitude deg, median: direct 33.71 [32.04, 35.42] | D 5.93 [5.63, 6.29] | D_f0.3 6.80 [6.51, 7.19]
    learning curve D / D_f0.3: 0.859 [0.826, 0.888]

== data3 edge: 2094 kept segments from 2045 resets
  all | all: all  n 2094 (2045 resets)
    position cm, median: direct 10.01 [9.79, 10.32] | D 2.32 [2.22, 2.45] | D_f0.3 2.74 [2.63, 2.83]
    position cm, p90:    direct 18.29 [17.82, 18.88] | D 6.70 [6.22, 7.08] | D_f0.3 7.43 [6.93, 7.95]
    attitude deg, median: direct 44.59 [43.03, 46.14] | D 6.05 [5.77, 6.28] | D_f0.3 7.34 [7.01, 7.54]
    learning curve D / D_f0.3: 0.848 [0.817, 0.890]
  first | all: all  n 1032 (1032 resets)
    position cm, median: direct 9.84 [9.52, 10.27] | D 1.75 [1.66, 1.84] | D_f0.3 2.03 [1.92, 2.14]
    position cm, p90:    direct 17.69 [16.84, 18.31] | D 5.42 [4.86, 6.25] | D_f0.3 5.68 [5.19, 6.32]
    attitude deg, median: direct 42.51 [40.49, 44.90] | D 4.48 [4.22, 4.76] | D_f0.3 5.58 [5.16, 5.94]
    learning curve D / D_f0.3: 0.861 [0.820, 0.910]
  first | start: in place  n 695 (695 resets)
    position cm, median: direct 9.47 [9.04, 9.84] | D 1.56 [1.45, 1.69] | D_f0.3 1.89 [1.76, 2.03]
    position cm, p90:    direct 16.93 [15.68, 18.04] | D 5.13 [4.13, 6.30] | D_f0.3 5.54 [4.73, 6.14]
    attitude deg, median: direct 41.69 [39.01, 44.47] | D 4.12 [3.88, 4.42] | D_f0.3 5.09 [4.83, 5.42]
    learning curve D / D_f0.3: 0.825 [0.777, 0.881]
  first | start: walk first, task walk  n 173 (173 resets)
    position cm, median: direct 10.28 [9.11, 11.23] | D 1.91 [1.67, 2.08] | D_f0.3 2.04 [1.80, 2.50]
    position cm, p90:    direct 17.47 [15.86, 18.59] | D 5.00 [3.84, 6.54] | D_f0.3 5.78 [4.35, 7.24]
    attitude deg, median: direct 42.01 [38.32, 45.87] | D 4.47 [3.88, 5.31] | D_f0.3 5.85 [4.80, 6.29]
    learning curve D / D_f0.3: 0.933 [0.786, 1.041]
  first | start: walk first, d3 walk  n 164 (164 resets)
    position cm, median: direct 11.53 [10.68, 12.61] | D 2.60 [2.21, 2.83] | D_f0.3 2.84 [2.56, 3.11]
    position cm, p90:    direct 19.99 [17.95, 22.51] | D 6.10 [5.03, 6.96] | D_f0.3 6.40 [5.34, 7.80]
    attitude deg, median: direct 46.89 [40.46, 57.10] | D 6.16 [5.24, 7.18] | D_f0.3 7.88 [7.11, 9.65]
    learning curve D / D_f0.3: 0.915 [0.821, 0.988]
  chained | all: all  n 1062 (1062 resets)
    position cm, median: direct 10.29 [9.85, 10.59] | D 2.96 [2.80, 3.14] | D_f0.3 3.48 [3.34, 3.60]
    position cm, p90:    direct 18.98 [18.11, 20.43] | D 7.65 [7.07, 8.27] | D_f0.3 8.72 [7.74, 9.73]
    attitude deg, median: direct 46.15 [44.35, 48.57] | D 7.99 [7.59, 8.30] | D_f0.3 9.51 [8.93, 10.15]
    learning curve D / D_f0.3: 0.849 [0.813, 0.891]

== data3b val: 2900 kept segments from 1309 resets
  all | all: all  n 2900 (1309 resets)
    position cm, median: direct 6.10 [5.90, 6.30] | D 1.55 [1.49, 1.64] | D_f0.3 1.78 [1.70, 1.86]
    position cm, p90:    direct 16.06 [15.19, 17.05] | D 5.09 [4.80, 5.42] | D_f0.3 5.89 [5.55, 6.31]
    attitude deg, median: direct 21.14 [19.87, 22.08] | D 3.64 [3.51, 3.85] | D_f0.3 4.10 [3.96, 4.34]
    learning curve D / D_f0.3: 0.874 [0.845, 0.905]
  all | kind: entry  n 720 (671 resets)
    position cm, median: direct 7.20 [6.62, 7.65] | D 1.59 [1.49, 1.72] | D_f0.3 1.87 [1.76, 1.97]
    position cm, p90:    direct 19.58 [17.08, 21.07] | D 5.36 [4.88, 6.14] | D_f0.3 6.09 [5.56, 6.74]
    attitude deg, median: direct 25.62 [23.44, 27.71] | D 3.87 [3.61, 4.07] | D_f0.3 4.47 [4.07, 4.94]
    learning curve D / D_f0.3: 0.849 [0.816, 0.908]
  all | kind: pre-grasp  n 706 (658 resets)
    position cm, median: direct 6.68 [6.24, 7.18] | D 1.56 [1.42, 1.73] | D_f0.3 1.88 [1.69, 2.07]
    position cm, p90:    direct 17.31 [16.70, 19.70] | D 6.22 [5.28, 7.24] | D_f0.3 6.56 [6.00, 7.55]
    attitude deg, median: direct 27.36 [24.84, 29.47] | D 3.99 [3.50, 4.38] | D_f0.3 4.33 [3.89, 4.74]
    learning curve D / D_f0.3: 0.834 [0.778, 0.902]
  all | kind: relative  n 1474 (961 resets)
    position cm, median: direct 5.29 [5.08, 5.60] | D 1.53 [1.45, 1.63] | D_f0.3 1.72 [1.62, 1.79]
    position cm, p90:    direct 13.47 [12.62, 14.38] | D 4.46 [4.20, 4.96] | D_f0.3 5.26 [4.72, 5.85]
    attitude deg, median: direct 16.51 [15.50, 17.65] | D 3.50 [3.33, 3.64] | D_f0.3 3.96 [3.79, 4.18]
    learning curve D / D_f0.3: 0.891 [0.859, 0.930]
  first | all: all  n 602 (602 resets)
    position cm, median: direct 4.72 [4.37, 5.21] | D 0.82 [0.74, 0.87] | D_f0.3 0.92 [0.86, 0.99]
    position cm, p90:    direct 13.07 [11.68, 14.34] | D 2.61 [2.30, 2.90] | D_f0.3 3.04 [2.65, 3.47]
    attitude deg, median: direct 15.81 [14.99, 17.46] | D 1.97 [1.85, 2.18] | D_f0.3 2.14 [1.99, 2.39]
    learning curve D / D_f0.3: 0.886 [0.817, 0.943]
  first | kind: entry: no segments
  first | kind: pre-grasp  n 226 (226 resets)
    position cm, median: direct 6.08 [5.61, 6.92] | D 0.83 [0.72, 0.96] | D_f0.3 0.97 [0.81, 1.07]
    position cm, p90:    direct 16.39 [12.89, 19.82] | D 3.12 [2.62, 4.01] | D_f0.3 3.57 [3.15, 4.56]
    attitude deg, median: direct 24.93 [22.84, 28.32] | D 2.03 [1.88, 2.35] | D_f0.3 2.38 [2.07, 2.71]
    learning curve D / D_f0.3: 0.858 [0.782, 0.989]
  first | kind: relative  n 376 (376 resets)
    position cm, median: direct 3.84 [3.63, 4.28] | D 0.80 [0.71, 0.87] | D_f0.3 0.91 [0.83, 0.99]
    position cm, p90:    direct 11.74 [10.14, 13.49] | D 2.31 [2.08, 2.62] | D_f0.3 2.59 [2.28, 2.94]
    attitude deg, median: direct 12.29 [11.29, 14.28] | D 1.95 [1.70, 2.19] | D_f0.3 1.99 [1.83, 2.36]
    learning curve D / D_f0.3: 0.886 [0.805, 0.947]
  chained | all: all  n 2298 (1229 resets)
    position cm, median: direct 6.40 [6.21, 6.69] | D 1.79 [1.73, 1.89] | D_f0.3 2.02 [1.93, 2.12]
    position cm, p90:    direct 16.79 [15.70, 17.77] | D 5.72 [5.26, 6.22] | D_f0.3 6.49 [6.06, 7.10]
    attitude deg, median: direct 22.14 [21.22, 23.30] | D 4.15 [4.02, 4.39] | D_f0.3 4.82 [4.63, 5.08]
    learning curve D / D_f0.3: 0.888 [0.857, 0.925]
  chained | kind: entry  n 720 (671 resets)
    position cm, median: direct 7.20 [6.62, 7.65] | D 1.59 [1.50, 1.73] | D_f0.3 1.87 [1.76, 1.96]
    position cm, p90:    direct 19.58 [17.02, 21.01] | D 5.36 [4.83, 6.17] | D_f0.3 6.09 [5.56, 6.74]
    attitude deg, median: direct 25.62 [23.47, 27.66] | D 3.87 [3.61, 4.07] | D_f0.3 4.47 [4.11, 4.96]
    learning curve D / D_f0.3: 0.849 [0.818, 0.907]
  chained | kind: pre-grasp  n 480 (480 resets)
    position cm, median: direct 7.10 [6.40, 7.77] | D 2.12 [1.87, 2.36] | D_f0.3 2.38 [2.16, 2.69]
    position cm, p90:    direct 17.81 [16.77, 21.06] | D 7.40 [6.34, 8.94] | D_f0.3 8.08 [7.03, 8.91]
    attitude deg, median: direct 28.48 [25.21, 31.30] | D 5.12 [4.71, 5.70] | D_f0.3 5.63 [5.22, 6.15]
    learning curve D / D_f0.3: 0.888 [0.804, 0.966]
  chained | kind: relative  n 1098 (834 resets)
    position cm, median: direct 5.78 [5.47, 6.06] | D 1.84 [1.73, 1.96] | D_f0.3 2.00 [1.91, 2.11]
    position cm, p90:    direct 14.09 [12.96, 15.54] | D 5.10 [4.61, 5.74] | D_f0.3 5.97 [5.47, 6.72]
    attitude deg, median: direct 18.27 [17.33, 19.46] | D 4.08 [3.89, 4.35] | D_f0.3 4.69 [4.43, 4.94]
    learning curve D / D_f0.3: 0.917 [0.873, 0.964]

== data3b test_iid: 2946 kept segments from 1324 resets
  all | all: all  n 2946 (1324 resets)
    position cm, median: direct 5.96 [5.77, 6.12] | D 1.42 [1.35, 1.49] | D_f0.3 1.65 [1.57, 1.72]
    position cm, p90:    direct 15.10 [14.26, 16.12] | D 4.74 [4.45, 5.13] | D_f0.3 5.32 [4.96, 5.75]
    attitude deg, median: direct 20.70 [19.66, 21.50] | D 3.32 [3.18, 3.47] | D_f0.3 3.97 [3.81, 4.13]
    learning curve D / D_f0.3: 0.860 [0.835, 0.897]
  all | kind: entry  n 725 (667 resets)
    position cm, median: direct 7.25 [6.64, 7.52] | D 1.40 [1.30, 1.53] | D_f0.3 1.59 [1.49, 1.75]
    position cm, p90:    direct 17.76 [16.16, 19.61] | D 4.74 [4.15, 5.49] | D_f0.3 5.11 [4.75, 6.01]
    attitude deg, median: direct 24.67 [22.90, 26.53] | D 3.52 [3.20, 3.80] | D_f0.3 4.14 [3.95, 4.45]
    learning curve D / D_f0.3: 0.879 [0.814, 0.927]
  all | kind: pre-grasp  n 729 (675 resets)
    position cm, median: direct 6.79 [6.34, 7.15] | D 1.40 [1.26, 1.54] | D_f0.3 1.69 [1.54, 1.84]
    position cm, p90:    direct 16.62 [15.22, 18.40] | D 5.78 [4.86, 6.47] | D_f0.3 5.98 [5.39, 6.76]
    attitude deg, median: direct 24.75 [23.13, 26.23] | D 3.22 [2.94, 3.59] | D_f0.3 4.07 [3.66, 4.41]
    learning curve D / D_f0.3: 0.829 [0.774, 0.890]
  all | kind: relative  n 1492 (978 resets)
    position cm, median: direct 5.06 [4.85, 5.33] | D 1.44 [1.34, 1.53] | D_f0.3 1.66 [1.55, 1.72]
    position cm, p90:    direct 12.53 [11.87, 13.43] | D 4.43 [4.08, 4.77] | D_f0.3 4.92 [4.44, 5.43]
    attitude deg, median: direct 15.93 [15.03, 17.17] | D 3.29 [3.11, 3.46] | D_f0.3 3.87 [3.64, 4.03]
    learning curve D / D_f0.3: 0.870 [0.835, 0.915]
  first | all: all  n 570 (570 resets)
    position cm, median: direct 4.45 [4.18, 4.75] | D 0.64 [0.59, 0.70] | D_f0.3 0.76 [0.69, 0.82]
    position cm, p90:    direct 11.35 [10.23, 12.36] | D 1.86 [1.54, 2.23] | D_f0.3 2.45 [2.20, 2.92]
    attitude deg, median: direct 16.14 [14.02, 17.47] | D 1.62 [1.52, 1.75] | D_f0.3 1.81 [1.63, 1.96]
    learning curve D / D_f0.3: 0.842 [0.787, 0.908]
  first | kind: entry: no segments
  first | kind: pre-grasp  n 248 (248 resets)
    position cm, median: direct 6.03 [5.50, 6.53] | D 0.68 [0.59, 0.75] | D_f0.3 0.78 [0.66, 0.88]
    position cm, p90:    direct 13.24 [11.51, 14.16] | D 2.81 [1.74, 3.41] | D_f0.3 3.30 [2.43, 4.64]
    attitude deg, median: direct 21.14 [18.35, 23.64] | D 1.68 [1.54, 1.90] | D_f0.3 1.99 [1.76, 2.15]
    learning curve D / D_f0.3: 0.871 [0.763, 0.960]
  first | kind: relative  n 322 (322 resets)
    position cm, median: direct 3.73 [3.33, 3.97] | D 0.62 [0.56, 0.68] | D_f0.3 0.74 [0.64, 0.82]
    position cm, p90:    direct 8.89 [7.67, 9.54] | D 1.47 [1.29, 1.74] | D_f0.3 2.19 [1.83, 2.36]
    attitude deg, median: direct 10.86 [9.43, 12.21] | D 1.58 [1.39, 1.74] | D_f0.3 1.60 [1.42, 1.93]
    learning curve D / D_f0.3: 0.845 [0.766, 0.935]
  chained | all: all  n 2376 (1254 resets)
    position cm, median: direct 6.31 [6.06, 6.60] | D 1.69 [1.60, 1.79] | D_f0.3 1.91 [1.81, 1.99]
    position cm, p90:    direct 16.02 [15.03, 17.14] | D 5.24 [4.84, 5.65] | D_f0.3 5.77 [5.35, 6.18]
    attitude deg, median: direct 21.85 [20.94, 22.77] | D 3.89 [3.71, 4.10] | D_f0.3 4.59 [4.37, 4.83]
    learning curve D / D_f0.3: 0.886 [0.861, 0.919]
  chained | kind: entry  n 725 (667 resets)
    position cm, median: direct 7.25 [6.65, 7.52] | D 1.40 [1.30, 1.54] | D_f0.3 1.59 [1.49, 1.75]
    position cm, p90:    direct 17.76 [16.16, 19.21] | D 4.74 [4.12, 5.28] | D_f0.3 5.11 [4.69, 6.01]
    attitude deg, median: direct 24.67 [22.89, 26.55] | D 3.52 [3.19, 3.80] | D_f0.3 4.14 [3.91, 4.43]
    learning curve D / D_f0.3: 0.879 [0.815, 0.926]
  chained | kind: pre-grasp  n 481 (481 resets)
    position cm, median: direct 7.28 [6.80, 7.98] | D 2.06 [1.82, 2.32] | D_f0.3 2.32 [2.09, 2.49]
    position cm, p90:    direct 18.43 [16.11, 19.99] | D 6.75 [6.06, 7.21] | D_f0.3 7.14 [5.97, 8.72]
    attitude deg, median: direct 26.45 [24.92, 28.24] | D 4.84 [4.34, 5.11] | D_f0.3 5.61 [5.07, 6.08]
    learning curve D / D_f0.3: 0.889 [0.804, 0.972]
  chained | kind: relative  n 1170 (873 resets)
    position cm, median: direct 5.67 [5.33, 5.90] | D 1.79 [1.68, 1.89] | D_f0.3 1.94 [1.84, 2.05]
    position cm, p90:    direct 13.48 [12.53, 14.85] | D 4.88 [4.51, 5.20] | D_f0.3 5.62 [4.99, 6.04]
    attitude deg, median: direct 17.97 [16.49, 19.05] | D 3.84 [3.66, 4.13] | D_f0.3 4.49 [4.29, 4.80]
    learning curve D / D_f0.3: 0.923 [0.879, 0.962]

== data3b band_x: 3732 kept segments from 3152 resets
  all | all: all  n 3732 (3152 resets)
    position cm, median: direct 5.70 [5.54, 5.84] | D 1.32 [1.28, 1.36] | D_f0.3 1.55 [1.49, 1.59]
    position cm, p90:    direct 12.22 [11.82, 12.64] | D 3.87 [3.68, 4.03] | D_f0.3 4.49 [4.27, 4.77]
    attitude deg, median: direct 20.55 [19.99, 21.34] | D 3.13 [3.02, 3.23] | D_f0.3 3.65 [3.51, 3.79]
    learning curve D / D_f0.3: 0.851 [0.830, 0.877]
  all | kind: entry  n 1140 (1134 resets)
    position cm, median: direct 5.58 [5.35, 5.82] | D 1.07 [1.01, 1.13] | D_f0.3 1.32 [1.23, 1.41]
    position cm, p90:    direct 12.28 [11.56, 13.20] | D 3.11 [2.86, 3.35] | D_f0.3 3.82 [3.48, 4.18]
    attitude deg, median: direct 20.87 [19.46, 21.97] | D 2.70 [2.48, 2.85] | D_f0.3 3.29 [3.10, 3.43]
    learning curve D / D_f0.3: 0.815 [0.761, 0.868]
  all | kind: pre-grasp  n 1101 (1088 resets)
    position cm, median: direct 5.69 [5.47, 5.98] | D 1.19 [1.11, 1.29] | D_f0.3 1.37 [1.32, 1.48]
    position cm, p90:    direct 12.18 [11.54, 12.71] | D 3.86 [3.42, 4.24] | D_f0.3 4.50 [4.06, 5.00]
    attitude deg, median: direct 23.18 [21.65, 24.46] | D 2.94 [2.70, 3.09] | D_f0.3 3.34 [3.14, 3.64]
    learning curve D / D_f0.3: 0.867 [0.812, 0.911]
  all | kind: relative  n 1491 (1411 resets)
    position cm, median: direct 5.81 [5.57, 6.04] | D 1.66 [1.58, 1.75] | D_f0.3 1.85 [1.75, 1.95]
    position cm, p90:    direct 12.19 [11.41, 12.87] | D 4.45 [4.04, 4.75] | D_f0.3 5.00 [4.56, 5.64]
    attitude deg, median: direct 18.76 [17.92, 19.95] | D 3.76 [3.59, 4.02] | D_f0.3 4.15 [3.95, 4.41]
    learning curve D / D_f0.3: 0.894 [0.859, 0.939]
  first | all: all  n 448 (448 resets)
    position cm, median: direct 4.98 [4.65, 5.35] | D 0.59 [0.55, 0.64] | D_f0.3 0.70 [0.65, 0.75]
    position cm, p90:    direct 10.07 [9.56, 11.54] | D 1.56 [1.40, 1.75] | D_f0.3 2.03 [1.78, 2.30]
    attitude deg, median: direct 21.37 [19.48, 23.16] | D 1.56 [1.45, 1.68] | D_f0.3 1.70 [1.57, 1.89]
    learning curve D / D_f0.3: 0.841 [0.785, 0.894]
  first | kind: entry: no segments
  first | kind: pre-grasp  n 344 (344 resets)
    position cm, median: direct 4.96 [4.66, 5.41] | D 0.57 [0.53, 0.64] | D_f0.3 0.68 [0.63, 0.73]
    position cm, p90:    direct 9.92 [9.29, 11.65] | D 1.56 [1.41, 1.92] | D_f0.3 2.04 [1.79, 2.41]
    attitude deg, median: direct 21.67 [19.78, 23.50] | D 1.56 [1.40, 1.69] | D_f0.3 1.67 [1.55, 1.87]
    learning curve D / D_f0.3: 0.833 [0.780, 0.911]
  first | kind: relative  n 104 (104 resets)
    position cm, median: direct 5.02 [4.28, 5.74] | D 0.62 [0.55, 0.71] | D_f0.3 0.81 [0.65, 0.89]
    position cm, p90:    direct 10.65 [9.42, 13.22] | D 1.41 [1.15, 1.77] | D_f0.3 1.91 [1.55, 2.65]
    attitude deg, median: direct 19.97 [17.14, 23.51] | D 1.58 [1.39, 1.94] | D_f0.3 1.89 [1.46, 2.40]
    learning curve D / D_f0.3: 0.767 [0.690, 0.922]
  chained | all: all  n 3284 (2844 resets)
    position cm, median: direct 5.80 [5.64, 5.97] | D 1.46 [1.41, 1.51] | D_f0.3 1.69 [1.63, 1.75]
    position cm, p90:    direct 12.46 [11.99, 12.94] | D 4.04 [3.86, 4.26] | D_f0.3 4.77 [4.47, 5.07]
    attitude deg, median: direct 20.46 [19.68, 21.25] | D 3.44 [3.32, 3.54] | D_f0.3 4.01 [3.86, 4.16]
    learning curve D / D_f0.3: 0.862 [0.834, 0.889]
  chained | kind: entry  n 1140 (1134 resets)
    position cm, median: direct 5.58 [5.30, 5.81] | D 1.07 [1.01, 1.14] | D_f0.3 1.32 [1.23, 1.41]
    position cm, p90:    direct 12.28 [11.56, 13.12] | D 3.11 [2.90, 3.35] | D_f0.3 3.82 [3.49, 4.17]
    attitude deg, median: direct 20.87 [19.46, 21.98] | D 2.70 [2.51, 2.87] | D_f0.3 3.29 [3.10, 3.44]
    learning curve D / D_f0.3: 0.815 [0.764, 0.870]
  chained | kind: pre-grasp  n 757 (757 resets)
    position cm, median: direct 6.11 [5.72, 6.45] | D 1.59 [1.49, 1.70] | D_f0.3 1.87 [1.74, 1.98]
    position cm, p90:    direct 12.68 [11.96, 13.48] | D 4.48 [4.13, 4.81] | D_f0.3 5.26 [4.75, 5.65]
    attitude deg, median: direct 24.17 [22.09, 25.51] | D 3.78 [3.52, 4.10] | D_f0.3 4.50 [4.26, 4.73]
    learning curve D / D_f0.3: 0.849 [0.805, 0.902]
  chained | kind: relative  n 1387 (1319 resets)
    position cm, median: direct 5.87 [5.62, 6.09] | D 1.77 [1.68, 1.84] | D_f0.3 1.96 [1.87, 2.04]
    position cm, p90:    direct 12.35 [11.64, 13.15] | D 4.54 [4.24, 4.91] | D_f0.3 5.19 [4.77, 5.77]
    attitude deg, median: direct 18.70 [17.76, 20.00] | D 4.00 [3.78, 4.24] | D_f0.3 4.41 [4.17, 4.61]
    learning curve D / D_f0.3: 0.899 [0.866, 0.938]

== data3b band_z: 2704 kept segments from 2078 resets
  all | all: all  n 2704 (2078 resets)
    position cm, median: direct 5.36 [5.20, 5.50] | D 1.38 [1.32, 1.44] | D_f0.3 1.60 [1.52, 1.67]
    position cm, p90:    direct 11.72 [11.22, 12.27] | D 4.00 [3.79, 4.21] | D_f0.3 4.55 [4.27, 4.90]
    attitude deg, median: direct 16.43 [15.84, 17.09] | D 3.13 [3.01, 3.24] | D_f0.3 3.53 [3.38, 3.70]
    learning curve D / D_f0.3: 0.866 [0.830, 0.897]
  all | kind: entry  n 668 (663 resets)
    position cm, median: direct 5.70 [5.46, 5.98] | D 1.15 [1.06, 1.27] | D_f0.3 1.40 [1.29, 1.52]
    position cm, p90:    direct 12.77 [11.69, 13.71] | D 3.31 [3.04, 3.63] | D_f0.3 3.91 [3.49, 4.56]
    attitude deg, median: direct 17.29 [16.00, 18.88] | D 2.76 [2.62, 2.99] | D_f0.3 3.25 [3.00, 3.49]
    learning curve D / D_f0.3: 0.822 [0.768, 0.890]
  all | kind: pre-grasp  n 689 (683 resets)
    position cm, median: direct 5.50 [5.24, 5.78] | D 1.16 [1.08, 1.29] | D_f0.3 1.40 [1.32, 1.59]
    position cm, p90:    direct 11.20 [10.16, 12.05] | D 3.81 [3.35, 4.24] | D_f0.3 4.30 [3.96, 4.82]
    attitude deg, median: direct 18.66 [17.73, 19.62] | D 2.85 [2.63, 3.05] | D_f0.3 3.24 [3.00, 3.50]
    learning curve D / D_f0.3: 0.831 [0.766, 0.898]
  all | kind: relative  n 1347 (1231 resets)
    position cm, median: direct 5.00 [4.72, 5.29] | D 1.60 [1.53, 1.71] | D_f0.3 1.77 [1.68, 1.86]
    position cm, p90:    direct 11.44 [10.88, 12.28] | D 4.36 [4.04, 4.71] | D_f0.3 4.95 [4.46, 5.41]
    attitude deg, median: direct 14.78 [13.90, 15.47] | D 3.53 [3.31, 3.68] | D_f0.3 3.85 [3.69, 4.06]
    learning curve D / D_f0.3: 0.902 [0.862, 0.950]
  first | all: all  n 416 (416 resets)
    position cm, median: direct 5.12 [4.76, 5.57] | D 0.68 [0.61, 0.73] | D_f0.3 0.77 [0.72, 0.84]
    position cm, p90:    direct 11.21 [10.19, 11.74] | D 2.18 [1.80, 2.79] | D_f0.3 2.51 [2.21, 3.13]
    attitude deg, median: direct 15.51 [13.99, 17.15] | D 1.63 [1.48, 1.83] | D_f0.3 1.95 [1.78, 2.11]
    learning curve D / D_f0.3: 0.875 [0.791, 0.934]
  first | kind: entry: no segments
  first | kind: pre-grasp  n 222 (222 resets)
    position cm, median: direct 5.26 [4.83, 5.79] | D 0.62 [0.56, 0.69] | D_f0.3 0.76 [0.67, 0.85]
    position cm, p90:    direct 10.22 [9.30, 11.29] | D 1.74 [1.33, 2.36] | D_f0.3 2.25 [1.93, 2.51]
    attitude deg, median: direct 17.69 [15.92, 19.11] | D 1.62 [1.42, 1.81] | D_f0.3 1.80 [1.59, 2.02]
    learning curve D / D_f0.3: 0.814 [0.729, 0.906]
  first | kind: relative  n 194 (194 resets)
    position cm, median: direct 5.00 [4.39, 5.68] | D 0.73 [0.65, 0.81] | D_f0.3 0.79 [0.70, 0.91]
    position cm, p90:    direct 11.65 [10.68, 13.68] | D 2.75 [1.98, 3.59] | D_f0.3 3.07 [2.32, 3.89]
    attitude deg, median: direct 13.11 [11.52, 14.85] | D 1.68 [1.48, 2.06] | D_f0.3 2.14 [1.87, 2.37]
    learning curve D / D_f0.3: 0.934 [0.825, 1.023]
  chained | all: all  n 2288 (1836 resets)
    position cm, median: direct 5.39 [5.22, 5.53] | D 1.53 [1.47, 1.60] | D_f0.3 1.77 [1.70, 1.85]
    position cm, p90:    direct 12.03 [11.32, 12.60] | D 4.23 [3.98, 4.50] | D_f0.3 4.83 [4.46, 5.30]
    attitude deg, median: direct 16.57 [15.97, 17.29] | D 3.43 [3.29, 3.61] | D_f0.3 3.88 [3.76, 4.01]
    learning curve D / D_f0.3: 0.862 [0.837, 0.895]
  chained | kind: entry  n 668 (663 resets)
    position cm, median: direct 5.70 [5.46, 5.96] | D 1.15 [1.06, 1.24] | D_f0.3 1.40 [1.27, 1.51]
    position cm, p90:    direct 12.77 [11.68, 13.73] | D 3.31 [3.06, 3.62] | D_f0.3 3.91 [3.49, 4.54]
    attitude deg, median: direct 17.29 [16.00, 18.87] | D 2.76 [2.62, 2.99] | D_f0.3 3.25 [3.02, 3.48]
    learning curve D / D_f0.3: 0.822 [0.766, 0.891]
  chained | kind: pre-grasp  n 467 (467 resets)
    position cm, median: direct 5.56 [5.31, 5.96] | D 1.54 [1.44, 1.66] | D_f0.3 1.89 [1.76, 2.00]
    position cm, p90:    direct 11.91 [10.29, 13.23] | D 4.35 [3.94, 5.06] | D_f0.3 4.97 [4.32, 5.57]
    attitude deg, median: direct 19.30 [17.86, 20.52] | D 3.62 [3.25, 3.94] | D_f0.3 4.10 [3.89, 4.36]
    learning curve D / D_f0.3: 0.817 [0.769, 0.883]
  chained | kind: relative  n 1153 (1066 resets)
    position cm, median: direct 5.00 [4.71, 5.29] | D 1.77 [1.67, 1.90] | D_f0.3 1.93 [1.85, 2.03]
    position cm, p90:    direct 11.40 [10.75, 12.39] | D 4.52 [4.22, 5.06] | D_f0.3 5.22 [4.77, 5.68]
    attitude deg, median: direct 15.03 [14.25, 16.10] | D 3.79 [3.63, 3.98] | D_f0.3 4.13 [3.95, 4.32]
    learning curve D / D_f0.3: 0.918 [0.876, 0.968]

== data3b band_yaw: 3213 kept segments from 2430 resets
  all | all: all  n 3213 (2430 resets)
    position cm, median: direct 5.94 [5.79, 6.17] | D 1.43 [1.39, 1.49] | D_f0.3 1.71 [1.63, 1.78]
    position cm, p90:    direct 13.87 [13.07, 14.60] | D 4.68 [4.36, 4.97] | D_f0.3 5.27 [4.97, 5.69]
    attitude deg, median: direct 20.95 [20.03, 21.85] | D 3.41 [3.31, 3.55] | D_f0.3 3.94 [3.81, 4.10]
    learning curve D / D_f0.3: 0.838 [0.815, 0.871]
  all | kind: entry  n 891 (882 resets)
    position cm, median: direct 6.41 [5.96, 6.79] | D 1.36 [1.29, 1.47] | D_f0.3 1.63 [1.51, 1.78]
    position cm, p90:    direct 15.64 [14.64, 16.64] | D 4.79 [4.15, 5.17] | D_f0.3 5.49 [4.99, 6.14]
    attitude deg, median: direct 23.81 [22.47, 24.99] | D 3.45 [3.24, 3.72] | D_f0.3 4.03 [3.80, 4.26]
    learning curve D / D_f0.3: 0.835 [0.789, 0.892]
  all | kind: pre-grasp  n 942 (935 resets)
    position cm, median: direct 6.80 [6.37, 7.02] | D 1.37 [1.28, 1.46] | D_f0.3 1.64 [1.53, 1.81]
    position cm, p90:    direct 14.77 [13.68, 15.93] | D 5.29 [4.71, 6.00] | D_f0.3 5.89 [5.23, 6.65]
    attitude deg, median: direct 24.30 [22.85, 26.70] | D 3.42 [3.22, 3.69] | D_f0.3 3.81 [3.54, 4.11]
    learning curve D / D_f0.3: 0.840 [0.775, 0.894]
  all | kind: relative  n 1380 (1309 resets)
    position cm, median: direct 5.31 [5.07, 5.53] | D 1.52 [1.44, 1.59] | D_f0.3 1.76 [1.69, 1.85]
    position cm, p90:    direct 11.89 [11.20, 12.79] | D 4.14 [3.88, 4.57] | D_f0.3 4.64 [4.36, 5.17]
    attitude deg, median: direct 17.07 [16.08, 17.81] | D 3.40 [3.26, 3.58] | D_f0.3 3.96 [3.81, 4.17]
    learning curve D / D_f0.3: 0.865 [0.825, 0.899]
  first | all: all  n 594 (594 resets)
    position cm, median: direct 4.90 [4.52, 5.32] | D 0.74 [0.68, 0.77] | D_f0.3 0.86 [0.80, 0.91]
    position cm, p90:    direct 11.71 [10.65, 12.14] | D 2.11 [1.82, 2.54] | D_f0.3 2.46 [2.23, 2.94]
    attitude deg, median: direct 18.14 [16.71, 20.00] | D 1.89 [1.77, 2.01] | D_f0.3 2.10 [1.98, 2.25]
    learning curve D / D_f0.3: 0.860 [0.804, 0.913]
  first | kind: entry: no segments
  first | kind: pre-grasp  n 315 (315 resets)
    position cm, median: direct 6.26 [5.78, 6.68] | D 0.73 [0.65, 0.78] | D_f0.3 0.84 [0.75, 0.92]
    position cm, p90:    direct 12.08 [11.62, 13.75] | D 2.53 [1.87, 3.28] | D_f0.3 2.87 [2.23, 3.59]
    attitude deg, median: direct 23.63 [21.33, 27.64] | D 1.90 [1.71, 2.03] | D_f0.3 2.11 [1.92, 2.38]
    learning curve D / D_f0.3: 0.866 [0.776, 0.934]
  first | kind: relative  n 279 (279 resets)
    position cm, median: direct 3.74 [3.38, 4.20] | D 0.75 [0.69, 0.83] | D_f0.3 0.88 [0.79, 0.99]
    position cm, p90:    direct 10.00 [7.99, 11.65] | D 1.83 [1.62, 2.13] | D_f0.3 2.29 [1.96, 2.60]
    attitude deg, median: direct 13.94 [12.57, 15.17] | D 1.89 [1.70, 2.06] | D_f0.3 2.10 [1.88, 2.35]
    learning curve D / D_f0.3: 0.855 [0.782, 0.941]
  chained | all: all  n 2619 (2094 resets)
    position cm, median: direct 6.19 [5.95, 6.41] | D 1.65 [1.58, 1.72] | D_f0.3 1.96 [1.87, 2.02]
    position cm, p90:    direct 14.44 [13.77, 15.05] | D 4.98 [4.72, 5.23] | D_f0.3 5.75 [5.31, 6.10]
    attitude deg, median: direct 21.43 [20.65, 22.27] | D 3.91 [3.75, 4.03] | D_f0.3 4.49 [4.30, 4.71]
    learning curve D / D_f0.3: 0.844 [0.820, 0.872]
  chained | kind: entry  n 891 (882 resets)
    position cm, median: direct 6.41 [5.99, 6.82] | D 1.36 [1.29, 1.47] | D_f0.3 1.63 [1.50, 1.78]
    position cm, p90:    direct 15.64 [14.64, 16.64] | D 4.79 [4.15, 5.17] | D_f0.3 5.49 [5.00, 6.13]
    attitude deg, median: direct 23.81 [22.32, 25.13] | D 3.45 [3.26, 3.68] | D_f0.3 4.03 [3.80, 4.24]
    learning curve D / D_f0.3: 0.835 [0.788, 0.896]
  chained | kind: pre-grasp  n 627 (627 resets)
    position cm, median: direct 7.14 [6.80, 7.54] | D 1.91 [1.70, 2.02] | D_f0.3 2.26 [2.09, 2.46]
    position cm, p90:    direct 15.88 [14.67, 17.35] | D 6.09 [5.33, 6.88] | D_f0.3 6.69 [5.97, 7.70]
    attitude deg, median: direct 24.59 [22.86, 27.18] | D 4.42 [4.19, 4.68] | D_f0.3 5.08 [4.70, 5.47]
    learning curve D / D_f0.3: 0.845 [0.781, 0.897]
  chained | kind: relative  n 1101 (1059 resets)
    position cm, median: direct 5.64 [5.44, 5.89] | D 1.77 [1.66, 1.88] | D_f0.3 2.01 [1.94, 2.12]
    position cm, p90:    direct 12.44 [11.71, 13.33] | D 4.62 [4.14, 5.02] | D_f0.3 5.21 [4.66, 5.76]
    attitude deg, median: direct 17.77 [17.11, 18.89] | D 3.90 [3.70, 4.09] | D_f0.3 4.57 [4.34, 4.81]
    learning curve D / D_f0.3: 0.880 [0.832, 0.926]

== data3b band_pel: 4037 kept segments from 2827 resets
  all | all: all  n 4037 (2827 resets)
    position cm, median: direct 6.42 [6.23, 6.62] | D 1.63 [1.56, 1.69] | D_f0.3 1.84 [1.77, 1.93]
    position cm, p90:    direct 15.56 [14.69, 16.33] | D 5.25 [4.87, 5.44] | D_f0.3 5.97 [5.58, 6.24]
    attitude deg, median: direct 21.51 [20.77, 22.45] | D 3.79 [3.66, 3.94] | D_f0.3 4.31 [4.14, 4.46]
    learning curve D / D_f0.3: 0.884 [0.857, 0.906]
  all | kind: entry  n 1002 (992 resets)
    position cm, median: direct 7.53 [7.15, 7.97] | D 1.63 [1.52, 1.72] | D_f0.3 1.82 [1.67, 1.97]
    position cm, p90:    direct 18.53 [16.76, 19.64] | D 5.28 [4.57, 5.67] | D_f0.3 6.04 [5.65, 6.70]
    attitude deg, median: direct 26.39 [24.81, 27.87] | D 3.85 [3.68, 4.04] | D_f0.3 4.54 [4.26, 4.88]
    learning curve D / D_f0.3: 0.897 [0.841, 0.943]
  all | kind: pre-grasp  n 1011 (1001 resets)
    position cm, median: direct 7.15 [6.79, 7.59] | D 1.69 [1.59, 1.82] | D_f0.3 1.90 [1.74, 2.03]
    position cm, p90:    direct 18.05 [16.67, 19.42] | D 6.84 [6.07, 7.65] | D_f0.3 7.79 [6.90, 8.67]
    attitude deg, median: direct 27.11 [25.41, 29.13] | D 3.98 [3.73, 4.35] | D_f0.3 4.44 [4.12, 4.75]
    learning curve D / D_f0.3: 0.889 [0.846, 0.943]
  all | kind: relative  n 2024 (1909 resets)
    position cm, median: direct 5.74 [5.50, 5.93] | D 1.59 [1.53, 1.69] | D_f0.3 1.84 [1.76, 1.93]
    position cm, p90:    direct 12.96 [12.43, 13.48] | D 4.53 [4.22, 4.90] | D_f0.3 5.02 [4.79, 5.32]
    attitude deg, median: direct 17.53 [17.00, 18.32] | D 3.65 [3.54, 3.82] | D_f0.3 4.15 [3.98, 4.34]
    learning curve D / D_f0.3: 0.868 [0.842, 0.903]
  first | all: all  n 764 (764 resets)
    position cm, median: direct 5.15 [4.83, 5.53] | D 0.82 [0.79, 0.89] | D_f0.3 0.94 [0.90, 1.01]
    position cm, p90:    direct 12.75 [11.51, 14.06] | D 2.58 [2.36, 2.98] | D_f0.3 2.87 [2.61, 3.44]
    attitude deg, median: direct 18.08 [16.84, 19.02] | D 1.99 [1.86, 2.19] | D_f0.3 2.24 [2.14, 2.39]
    learning curve D / D_f0.3: 0.876 [0.835, 0.926]
  first | kind: entry: no segments
  first | kind: pre-grasp  n 304 (304 resets)
    position cm, median: direct 6.47 [5.81, 6.92] | D 0.82 [0.75, 0.89] | D_f0.3 1.00 [0.86, 1.12]
    position cm, p90:    direct 14.70 [13.61, 17.01] | D 3.38 [2.62, 3.96] | D_f0.3 3.72 [2.77, 4.03]
    attitude deg, median: direct 23.97 [21.53, 28.64] | D 1.98 [1.72, 2.23] | D_f0.3 2.35 [2.19, 2.58]
    learning curve D / D_f0.3: 0.827 [0.754, 0.924]
  first | kind: relative  n 460 (460 resets)
    position cm, median: direct 4.43 [4.20, 4.82] | D 0.82 [0.78, 0.91] | D_f0.3 0.93 [0.88, 0.98]
    position cm, p90:    direct 10.62 [9.40, 11.59] | D 2.25 [1.86, 2.50] | D_f0.3 2.63 [2.24, 3.12]
    attitude deg, median: direct 14.67 [12.55, 15.92] | D 2.00 [1.85, 2.19] | D_f0.3 2.18 [2.02, 2.35]
    learning curve D / D_f0.3: 0.882 [0.841, 0.961]
  chained | all: all  n 3273 (2437 resets)
    position cm, median: direct 6.72 [6.52, 6.99] | D 1.87 [1.81, 1.94] | D_f0.3 2.12 [2.03, 2.20]
    position cm, p90:    direct 16.21 [15.19, 16.90] | D 5.59 [5.32, 6.01] | D_f0.3 6.38 [5.99, 6.72]
    attitude deg, median: direct 22.62 [21.67, 23.80] | D 4.25 [4.11, 4.43] | D_f0.3 4.88 [4.72, 5.08]
    learning curve D / D_f0.3: 0.883 [0.862, 0.910]
  chained | kind: entry  n 1002 (992 resets)
    position cm, median: direct 7.53 [7.12, 7.97] | D 1.63 [1.52, 1.73] | D_f0.3 1.82 [1.68, 1.98]
    position cm, p90:    direct 18.53 [17.24, 19.58] | D 5.28 [4.57, 5.76] | D_f0.3 6.04 [5.66, 6.72]
    attitude deg, median: direct 26.39 [24.76, 27.92] | D 3.85 [3.68, 4.04] | D_f0.3 4.54 [4.26, 4.88]
    learning curve D / D_f0.3: 0.897 [0.839, 0.942]
  chained | kind: pre-grasp  n 707 (707 resets)
    position cm, median: direct 7.67 [7.12, 8.11] | D 2.16 [1.99, 2.36] | D_f0.3 2.40 [2.22, 2.63]
    position cm, p90:    direct 19.32 [17.22, 20.68] | D 7.70 [6.92, 9.18] | D_f0.3 8.73 [7.75, 9.78]
    attitude deg, median: direct 27.87 [26.39, 30.89] | D 4.87 [4.62, 5.24] | D_f0.3 5.65 [5.29, 6.14]
    learning curve D / D_f0.3: 0.898 [0.836, 0.956]
  chained | kind: relative  n 1564 (1504 resets)
    position cm, median: direct 6.11 [5.93, 6.33] | D 1.93 [1.85, 2.00] | D_f0.3 2.17 [2.08, 2.25]
    position cm, p90:    direct 13.29 [12.87, 14.25] | D 5.08 [4.68, 5.37] | D_f0.3 5.48 [5.11, 5.97]
    attitude deg, median: direct 18.56 [17.63, 19.74] | D 4.24 [4.10, 4.46] | D_f0.3 4.81 [4.61, 5.02]
    learning curve D / D_f0.3: 0.887 [0.857, 0.918]

== data3b edge: 2089 kept segments from 1576 resets
  all | all: all  n 2089 (1576 resets)
    position cm, median: direct 7.75 [7.50, 8.02] | D 2.04 [1.97, 2.11] | D_f0.3 2.36 [2.28, 2.46]
    position cm, p90:    direct 14.44 [13.81, 14.81] | D 4.71 [4.51, 5.00] | D_f0.3 5.36 [5.08, 5.66]
    attitude deg, median: direct 30.82 [29.42, 31.93] | D 5.05 [4.85, 5.27] | D_f0.3 6.17 [5.97, 6.45]
    learning curve D / D_f0.3: 0.864 [0.836, 0.889]
  all | kind: entry  n 310 (309 resets)
    position cm, median: direct 8.15 [7.63, 8.85] | D 1.93 [1.75, 2.13] | D_f0.3 2.26 [2.06, 2.49]
    position cm, p90:    direct 16.18 [15.33, 18.56] | D 5.03 [4.21, 6.41] | D_f0.3 5.57 [4.70, 6.95]
    attitude deg, median: direct 29.68 [27.73, 33.33] | D 5.90 [5.29, 6.35] | D_f0.3 6.65 [6.13, 7.26]
    learning curve D / D_f0.3: 0.852 [0.785, 0.926]
  all | kind: pre-grasp  n 442 (441 resets)
    position cm, median: direct 9.04 [8.67, 9.53] | D 2.07 [1.95, 2.25] | D_f0.3 2.38 [2.18, 2.59]
    position cm, p90:    direct 15.50 [14.50, 16.47] | D 5.29 [4.75, 6.27] | D_f0.3 6.01 [5.12, 6.74]
    attitude deg, median: direct 40.22 [37.19, 43.59] | D 5.32 [4.95, 5.74] | D_f0.3 6.36 [5.99, 7.09]
    learning curve D / D_f0.3: 0.871 [0.813, 0.963]
  all | kind: relative  n 1337 (1148 resets)
    position cm, median: direct 7.21 [7.00, 7.50] | D 2.04 [1.94, 2.13] | D_f0.3 2.38 [2.28, 2.49]
    position cm, p90:    direct 13.35 [12.81, 13.99] | D 4.52 [4.22, 4.75] | D_f0.3 5.13 [4.86, 5.41]
    attitude deg, median: direct 28.39 [27.24, 29.55] | D 4.77 [4.60, 5.02] | D_f0.3 5.92 [5.63, 6.26]
    learning curve D / D_f0.3: 0.858 [0.820, 0.889]
  first | all: all  n 368 (368 resets)
    position cm, median: direct 7.97 [7.38, 8.47] | D 1.31 [1.20, 1.53] | D_f0.3 1.41 [1.27, 1.59]
    position cm, p90:    direct 14.31 [12.90, 14.98] | D 2.86 [2.65, 3.25] | D_f0.3 3.59 [3.22, 4.04]
    attitude deg, median: direct 28.87 [26.27, 30.86] | D 3.48 [3.12, 3.74] | D_f0.3 4.18 [3.84, 4.61]
    learning curve D / D_f0.3: 0.929 [0.849, 1.032]
  first | kind: entry: no segments
  first | kind: pre-grasp  n 145 (145 resets)
    position cm, median: direct 8.96 [8.24, 9.63] | D 1.63 [1.28, 1.78] | D_f0.3 1.64 [1.37, 1.92]
    position cm, p90:    direct 15.62 [14.20, 17.56] | D 3.39 [3.00, 4.68] | D_f0.3 4.12 [3.65, 5.77]
    attitude deg, median: direct 33.91 [30.36, 37.62] | D 3.76 [3.32, 4.35] | D_f0.3 4.94 [4.46, 5.53]
    learning curve D / D_f0.3: 0.994 [0.827, 1.123]
  first | kind: relative  n 223 (223 resets)
    position cm, median: direct 7.06 [6.65, 7.71] | D 1.19 [1.05, 1.36] | D_f0.3 1.32 [1.19, 1.44]
    position cm, p90:    direct 13.06 [11.69, 14.29] | D 2.46 [2.27, 2.73] | D_f0.3 3.05 [2.82, 3.48]
    attitude deg, median: direct 25.32 [22.05, 27.71] | D 3.21 [2.91, 3.55] | D_f0.3 3.81 [3.49, 4.18]
    learning curve D / D_f0.3: 0.904 [0.808, 1.033]
  chained | all: all  n 1721 (1354 resets)
    position cm, median: direct 7.73 [7.47, 8.03] | D 2.22 [2.14, 2.29] | D_f0.3 2.57 [2.46, 2.68]
    position cm, p90:    direct 14.48 [13.76, 14.93] | D 4.98 [4.69, 5.19] | D_f0.3 5.62 [5.34, 5.94]
    attitude deg, median: direct 31.44 [29.94, 32.84] | D 5.55 [5.31, 5.75] | D_f0.3 6.66 [6.43, 6.91]
    learning curve D / D_f0.3: 0.864 [0.834, 0.896]
  chained | kind: entry  n 310 (309 resets)
    position cm, median: direct 8.15 [7.54, 8.80] | D 1.93 [1.75, 2.13] | D_f0.3 2.26 [2.06, 2.50]
    position cm, p90:    direct 16.18 [15.33, 18.55] | D 5.03 [4.09, 6.41] | D_f0.3 5.57 [4.72, 6.95]
    attitude deg, median: direct 29.68 [27.72, 33.33] | D 5.90 [5.39, 6.36] | D_f0.3 6.65 [6.13, 7.27]
    learning curve D / D_f0.3: 0.852 [0.783, 0.935]
  chained | kind: pre-grasp  n 297 (297 resets)
    position cm, median: direct 9.04 [8.68, 9.73] | D 2.41 [2.25, 2.61] | D_f0.3 2.72 [2.49, 2.96]
    position cm, p90:    direct 15.10 [13.91, 16.30] | D 5.86 [5.17, 7.03] | D_f0.3 6.47 [5.84, 7.81]
    attitude deg, median: direct 43.95 [40.05, 46.75] | D 6.06 [5.69, 6.84] | D_f0.3 7.64 [6.81, 8.34]
    learning curve D / D_f0.3: 0.886 [0.818, 0.954]
  chained | kind: relative  n 1114 (981 resets)
    position cm, median: direct 7.26 [6.98, 7.55] | D 2.21 [2.14, 2.31] | D_f0.3 2.60 [2.46, 2.75]
    position cm, p90:    direct 13.36 [12.85, 13.90] | D 4.71 [4.50, 4.99] | D_f0.3 5.41 [5.09, 5.70]
    attitude deg, median: direct 29.17 [27.84, 30.49] | D 5.23 [4.97, 5.57] | D_f0.3 6.53 [6.19, 6.81]
    learning curve D / D_f0.3: 0.850 [0.821, 0.891]

SIMPLE val (data3 val, all, kept): D 1.621 cm [1.552, 1.711] (n 3195, 2347 resets); learning curve D / D_f0.3 0.832 (0.8031572653706968, 0.8654706641397665); test_iid: D 1.3286677598953247, curve 0.8583789516163813
```

## 意外

- 按伸手种类：预测"先走后伸、连续伸手降得比原地第一下多"，不符。上一批 val 上 D2 / D：原地第一下 0.802，先走后伸 0.876，连续伸手 0.843；这一批：0.803、0.826、0.877。原地第一下降得最多。
- 训练段第一次因 FDVEL 开关顺序停下（见运行）。

- data3b 的"参考结束 3 s 后仍没停稳"：预抓取 2.2 %、绕行 2.0 %，高于采集预测的 1.0–1.5 %（独立复核指出；data3 的跳过比例 1.3 % 在范围内）。

## 结论与下一步

- 判据：上一批 data3 val（全部伸手）D2 1.592 cm [1.505, 1.678]，D 1.847；D2 / D = 0.862 [0.828, 0.900] ≤ 0.92 且区间上限 < 1 → **多数据有用，以后用 D2**。预测 1.40–1.70 cm、0.76–0.92，符合；学习曲线外推 1.54 cm，实际 1.59 cm，收益略少于外推。
- 这一批 val：D 1.95 cm（预测 1.7–2.0），D2 1.62，D2 / D 0.832 [0.803, 0.865]。data3b val：0.911（上一批）、0.874（这一批）。test_iid：0.831、0.858。
- 误差最大的仍是连续伸手（D2 在 val 上 2.6–2.7 cm）和先走后伸（1.6–1.7 cm）；这两类加数据降得没有原地第一下多。下一步：自建基准和新的 SIMPLE 对比用 D2；要再降，针对这两类（例如只加采连续伸手、或给模型更多起始状态信息），而不是整体再翻倍。

## 独立复核

- 2026-11-28 独立复核（子代理，只读，`outputs/selfmodel_simpledata2_vastgpu_20261128/review.md`）：判据第一行成立（0.862 [0.828, 0.900]）。登记的为什么 / 做法 / 预测 / 判据和 d97bf6eb 相同，采集在提交之后开始。新旧两批的重置编号（从 all.npz 读）没有重叠；分桶 crc32("reach"+id) % 10，训练 < 8；D 只训了上一批，D2 训了两批的训练桶，四个中间点文件的最大桶号是 7，划分检查通过——两个模型都没见过任何一批的 val 和 test_iid。比较目录的链接正确（f1 = D2，f0.3 = D）。FDVEL：第一次在训练前就停了，没有混合状态；训练前才开，和 D 的脚本一样，评估打印 FDVEL True（train.json 不记这个开关）。预测没猜中：按伸手种类那条；data3b 没停稳比例高于预测。两个模型都按 val 选最好的检查点，但都落在平坦的尾部最后一步，test_iid 的比值一致。没有使结果作废的问题。
