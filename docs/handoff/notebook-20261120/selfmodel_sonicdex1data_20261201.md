# selfmodel_sonicdex1data_20261201：用 Dex1 手按 D_S 的配方给 SONIC 重采数据、重训（D_Sx），看定靶场景的成功数

> 预注册（2026-12-01 写，正式采集之前）。

- 日期：2026-12-01
- 机器 / GPU：vastgpu。采集 12 个进程（CPU，单线程），训练和离线评估用 GPU 1，定靶测试 6 个仿真进程。
- 代码版本：
  - 采集和训练：直接用 ScaleBFM 那次重采的冻结副本 `outputs/selfmodel_dex1data_20261201/asrun`（CODE_MD5 31376d6c）。
    - 它就是 D_S 当初用的 11-27 冻结副本，只多两样：`sx_collect.py` 的 `SX_SCENE` 开关（默认还是 Dex3 空地），以及 Dex1 空地场景。
  - 定靶测试：冻结在 `outputs/selfmodel_sonicdex1data_20261201/asrun_tg`（1728 个文件，CODE_MD5 的 md5 de01bb6a）。
    - 和 ScaleBFM 那次的定靶副本相比，只改了两个文件，另加本条的两个脚本：
      - `tg_one.sh`（cb9880ab）：RDTX 组支持 SONIC，用 D_Sx，arm id 7；
      - `scmp_correct.py`（3b8ce6e4）：MODEL_FDVEL 加本实验。
  - 驱动 `scripts/experiments/selfmodel_sonicdex1data_20261201/sdx_run.sh`（af40a00d），评估 `sdx_eval.py`（8c366fae）。
- 关联：
  - selfmodel_dex1data_20261201（ScaleBFM 的同类重采，正在跑）；
  - selfmodel_simplesonicdata_vastgpu_20261128（D_S 的配方）；
  - targeted_stancepick_sonic_20261130（SONIC 定靶站位和旧结果）；
  - selfmodel_sonic_noisefloor_20261130（SONIC 落点受看不见的内部状态影响）。
- 用户 12-01："不用做 sonic 的配重诊断了，前面排队的进程结束之后直接重采 sonic 的 dex1 训练数据重新训练就好了"。

## 为什么做

- ScaleBFM 上已经确认：D2 在 Dex3 手上训练，实际用的 Dex1 手轻 150 g，指尖落点系统偏高 1–1.6 cm（dex1_mass_20261201）。
- SONIC 的 D_S 也是在 Dex3 空地上采的，存在同样的手不匹配。正当的做法是在实际用的手上采数据。

## 登记前已做的检查（都已看到结果）

- **已有定靶记录里 D_S 的偏差**（targeted_stancepick_sonic_20261130 测试局，各 60 局，RDT 组）：
  - 第一下（悬空）指尖 z 偏差中位数：钢琴 0.14、按钮 0.38、书架 0.11 cm，都很小。
  - 入键 z 偏差：钢琴 1.27、按钮 −0.44、书架 0.97 cm。
  - 悬空三维误差：1.29 / 2.01 / 2.57 cm。
  - 所以 SONIC 没有 ScaleBFM 那种悬空偏高 0.8–1.6 cm 的现象：手轻 150 g 对 SONIC 落点的系统影响可能小得多。
- **冒烟**（D_S 的种子，第 0 片 data3 8 局、data3b 4 局，两种手；`smoke_cmp.py`，输出 `smoke/`）：
  - 开关关（Dex3）时采到的段和 D_S 原始数据逐段相同：data3、data3b 各 9 个共同段，落点差 0、命令差 0。
  - Dex1 和 Dex3 逐段比：data3 9 段，命令相同，落点差的中位数 x −2.10、y +0.31、z +0.59 cm，5/9 段偏高，距离中位数 6.06 cm。data3b 7 段，命令最多差 0.205（data3b 的命令依赖当时的状态），x +2.08、y −3.51、z −1.06 cm，2/7 段偏高，距离中位数 5.44 cm。
  - 解读：逐段差很大但方向不一致。这和 ScaleBFM 不同：ScaleBFM 是 26/26 段都偏高约 1.2 cm。
    - 更像是 SONIC 对小扰动敏感（规划器有内部状态，见 noisefloor 那条），换手后轨迹散开，而不是稳定的系统偏差。
    - 样本太少，分不清。
  - 两种手都没摔倒。丢失：Dex1 2/8 和 1/4，Dex3 3/8 和 1/4（D_S 里丢失约 10–12.5%）。耗时相近：data3 99 s 对 90 s，data3b 72 s 对 76 s。
- **定靶重跑可复现**：rotcorr 那次用同一个 `tg_one.sh` 重跑 SONIC 书架 A、RDT 各 60 局，和旧记录逐局相同（成功和各阶段误差都无差异）。

## 做法

1. **等待：** ScaleBFM 那次重采的日志出现 DONE 后再开始（用户要求排在后面）。
2. **采集：** Dex1 空地场景，D_S 的规则（原地、停稳 5 cm/s、最多等 6 s、参考保持 7.5 s），种子和重置编号和 D_S 完全相同。
   - data3：3 万次（142000000 / 140000000）；data3b：1.5 万次（143000000 / 141000000）。
   - 12 片，预计 24–28 小时（D_S 当初 25.5 小时）。
3. **合并和检查：** 两项检查都要过。
4. **训练 D_Sx：** 照 D_S 的 ssv_train 流程（t3b_mid、sd_mid，`--backend sonic`；mid 检查、划分检查；t3b_train E3_ensemble，seed 0，frac 1）。
5. **离线评估（sd_eval，D_Sx 记作 f1、D_S 记作 f0.3）：** Dex1 新数据，以及 D_S 的 Dex3 数据。
6. **定靶测试：** SONIC，测试局 0–59，三个场景。
   - 站位和起点偏移照 targeted_stancepick_sonic：钢琴 0.28 / −0.11，按钮 0.42 / −0.26，书架 0.42 / −0.20，起点 ±6 cm / ±8°。
   - RDT（D_S，重跑）和 RDTX（D_Sx）；A（直接发命令）用旧记录。
   - SONIC 的数据只有原地，所以只测原地这一种设置。
   - 逐局配对，精确 McNemar 检验。

## 假设

在实际用的 Dex1 手上采数据训出的 D_Sx，至少不比 D_S 差。

但登记前的检查显示，SONIC 没有明显的悬空偏高，冒烟里换手的影响也没有稳定方向。所以这次预计收益小：SONIC 的主要误差来源是看不见的内部状态，不是手重。

## 预测（启动前写，首次启动后锁定）

- **采集：**
  - data3 摔倒加丢失 8–13%，data3b 10–15%（D_S：10.2%、12.8%）；
  - 检查全部通过；
  - 耗时 24–28 小时。
- **离线（sd_eval 的 "SIMPLE val (data3 val, all, kept)"，中位数）：**
  - Dex1 数据：D_Sx 3.3–3.8 cm；D_S 3.4–4.2 cm；D_Sx / D_S 在 0.85–1.00。
  - Dex3 数据：D_S 3.487（已知）；D_Sx 3.5–4.2 cm，比值 1.00–1.20。
- **定靶，D_Sx 第一下指尖 z 偏差中位数：** 三个场景都在 −0.5 到 +0.5 cm（D_S 已经在这个范围）。
- **定靶，入键 z 偏差：** 钢琴 0.6–1.4、按钮 −0.8 到 +0.4、书架 0.4–1.2 cm。
- **定靶成功（各 60 局）：**

  | 场景 | 直接发命令（已知） | D_S（已知） | D_Sx 预测 |
  |---|---|---|---|
  | 钢琴 | 14 | 57 | 50–60 |
  | 按钮 | 5 | 23 | 18–32 |
  | 书架 | 40 | 39 | 33–46 |

  - 三场景合并：D_Sx − D_S 在 −8 到 +10 之间，点估计 +1。
- **复现：** D_S 重跑和旧记录逐局相同。

## 判据（什么结果会让我放弃或修改假设）

- **关卡 1（数据）：** 检查不过，或任一部分摔倒加丢失 > 20% → 停下查原因，不训练。
- **关卡 2（离线）：** D_Sx 在 Dex1 验证集 > 4.5 cm（D_S 当初的验收线）→ 模型没学好，先查，定靶结果只作参考。
- **主决定：**
  - 三场景合并 D_Sx − D_S ≥ 0，且没有任何场景 D_S 显著更好（p < 0.05）→ 定靶报告里 SONIC 的"自身模型"换成 D_Sx（实际用的手上训练的模型）。合并 p < 0.05 时写"显著更好"，否则写"不差"。
  - 合并 < 0，或任何场景 D_S 显著更好 → 不换，先查原因。
- **解读：**
  - 合并差的绝对值 ≤ 5 局，且 Dex1 数据上 D_Sx / D_S ≥ 0.95 → 记为"SONIC 对手重不敏感，D_S 的误差主要不在手"，写进研究判断。
  - Dex1 数据上 D_Sx / D_S < 0.90，或合并 ≥ +8 → 手的不匹配对 SONIC 也有实质影响，回头看 SONIC 修姿态那次（rotcorr 书架 +6）要不要用 D_Sx 重测。

## 预测修订

- **2026-12-01 14:10 UTC：采集和训练改到另一台机器做。预测区间和判据不改。**
  - **原因**：用户要求把 SONIC 的采集和训练交给另一台核数多的机器，由另一个 agent 立刻开跑。vastgpu 只有 15 核，12 个进程要 15–25 小时，还排在 ScaleBFM 后面。vastgpu 连不上那几台机器（四个端口都超时），所以经 GitHub 交接。
  - **改了什么**：
    - 采集、合并检查、训练 D_Sx、D_Sx 在自己数据上的 sd_eval，在一台挂 vePFS 的机器（4090 / 4090b / H20 / H20b 之一）上做。脚本在 `scripts/experiments/selfmodel_sonicdex1data_20261201/remote/`（sdr_setup.sh、sdr_run.sh、sdr_check.py），交接文档 `docs/handoff/selfmodel-sonicdex1-remote-20261201.md`。启动方式照 11-26 在 H20b 上采同类数据的 ssd_collect.sh / ssd_train.sh。
    - 片数不再是 12，按机器核数定，data3 和 data3b 同时采。每次重置的命令由"种子 + 重置序号"决定，和片数无关；配方、种子、编号、重置次数都不变。
    - D_S 对 D_Sx 的离线对比和定靶测试仍在 vastgpu 上做：数据和模型回传后续跑 sdx_run.sh。
  - **不再适用的预测**：采集耗时 24–28 小时（那是 vastgpu 12 个进程的估计）。参考：H20b 11-26 采同规模数据，90 个进程用了 11.3 小时。
  - **新增的限制（写结论时要带上）**：
    - 训练数据在另一台机器上采，库版本可能和 vastgpu 不同（远端的 env 检查会逐项报出）；SONIC 的落点在不同机器上不保证逐位相同。
    - 所以"D_Sx 对 D_S"的差里混有"换机器"这个因素。D_S 的两次同配方采集（H20b 11-26、vastgpu 11-28）整体统计接近（跟丢 10.1 % / 12.7 % 对 10.0 % / 12.5 %），但没做过逐段对比。
    - vastgpu 本机排队的那份采集先留着：它采出一部分后，可以检验远端训练的 D_Sx 在 vastgpu 采的 Dex1 段上的误差，是否和在远端验证集上一样。
  - **推送前在本机做的核对**（13:55–14:20 UTC，输出在 `outputs/selfmodel_sonicdex1data_20261201/remote_test/`）：
    - 用暂存区的代码（就是要推送的内容），按远端同样的步骤建冻结代码树（sdr_setup.sh，vastgpu 配置），env 检查全部 OK。
    - 冒烟 8 + 4 次重置，和登记时的冒烟（冻结副本 31376d6c）逐段相同：data3 12 段、data3b 8 段，命令差 0，落点逐位相同（`remote_test/smoke/smoke.txt`）。说明推送的代码和登记的冻结副本在采集上等价。
    - 整条流程小样走通（`remote_test/logs/run.log`，14:07:59–14:16:44 UTC）：两片各 3 次重置 → 等待 → 合并、检查、摘要 → 中间文件和三项检查（MID CHECKS PASS、MID FDVEL CHECK PASS、SPLIT CHECK PASS）→ 训练 → sd_eval → 回传清单 → DONE。训练这一段用的是 D_S 现成的 Dex3 数据、只训 300 步（验证 6.27 cm），只为确认命令能跑通，**不是结果**。
    - 没法在本机核对的：远端的启动器（`python3.10 -S py4090b.py`）、链接和 vePFS 路径。这部分照抄 11-26 在 H20b 上跑通的脚本，由远端的 env 和 smoke 两步把关。
- **2026-12-01 14:45 UTC：远端第一次建代码树失败，改了 setup，配方和预测不变。**
  - 现象：另一个 agent 在 4090 上跑 `sdr_setup.sh`，报 `FAIL: no G1 meshes at .../gear_sonic/data/robot_model/model_data/g1/meshes`。它只读核查的结果：那个目录只有 31 个 STL（含 Dex1 的 5 个），标准 G1 和 Dex3 手的 50 个在 `SIMPLE/data/robots/g1_sonic/meshes`。
  - 原因：Dex1 空地场景只有一个网格目录，vastgpu 上 55 个文件都在那里，vePFS 上分在两处。我写脚本时没法登录远端核对，假设了目录内容和 vastgpu 一样。
  - 改法：`remote/MESHES.md5` 记下 vastgpu 上 55 个文件的 md5；setup 在候选目录里按 md5 找齐，复制进冻结代码树自己的 `outputs/scene/simple_g1_dex1/meshes/`，场景文件的网格目录指向它。md5 对不上就停下，列出文件名。
  - 本机核对：vastgpu 上这 50 个标准文件在两个目录里逐字节相同；把文件拆成"只有 Dex1 的 5 个"和"SIMPLE 的目录"两处重建代码树，env 检查里编译出的 Dex1 场景（质量、惯量、关节动力学、碰撞几何、网格顶点）和 vastgpu 参考逐项相同。
- **2026-12-01 15:10 UTC：远端冒烟被我定错的门槛拦下，改了检查脚本的门槛。预测和判据不变。这是看到远端结果之后改的，照实记在这里。**
  - 远端原始输出（4090，另一个 agent 贴回）：
    ```
    WARN python 3.10.12 (vastgpu 3.10.20)
    WARN numpy 2.2.6 (vastgpu 1.26.4)
    WARN torch 2.6.0+cu124 (vastgpu 2.14.1+cu130)
    （mujoco 3.11.0、onnxruntime 1.23.2、scipy 1.15.3、SONIC 五个模型文件的 md5、Dex1 场景都 OK）ENV OK
    data3: sc sonic shard 0: 8/8 resets, 16 segments, walked 0, falls 0, lost 2, unsettled 1/15, 165 s (20.7 s/reset)
    data3b: scb sonic shard 0: 4/4 resets, 11 segments, walked 0, falls 0, lost 1, unsettled 2/12, 112 s (28.0 s/reset)
    OK data3: clean stance z 0.786935218 m, vastgpu 0.786935218 (differs 0.0e+00 m)
    FAIL data3: 12 segments here, 12 on vastgpu, 12 common; max |command diff| 5.96e-08
    WARN data3: landed points differ from vastgpu's by median 0.00 cm, max 9.73 cm
    OK data3b: 7 segments here, 8 on vastgpu, 7 common; max |command diff| 1.98e-02 (data3b's commands depend on the state)
    WARN data3b: landed points differ from vastgpu's by median 0.07 cm, max 7.37 cm
    SMOKE FAIL
    ```
  - 判断：命令按 float32 存（本机核对：`u` 的 dtype 是 float32，绝对值最大 1.30），float32 在 0.5–1 之间的最小间隔正好是 5.96e-08。所以远端和本机的命令只差最后一位舍入。我定的门槛 1e-9 比这个分辨率还细，只有逐位相同才能过，是门槛定错了。
  - 改法：data3 命令的门槛改为 1e-6，同时打印有多少个数不同。本机核对：真参考 0 / 144 个数不同，通过；参考值人为改一个最小间隔，通过；改 1e-3，报 FAIL。
  - 其他可能的解释（没排除）：最后一位的差也可能来自 CPU 指令集不同，而不是 numpy 版本。两者对结论的影响相同。
  - **这说明了什么、没说明什么**：
    - 说明：远端的种子、到达表、运动学模型、SONIC 模型文件、MuJoCo 版本、Dex1 场景都和本机一致；站稳高度逐位相同。
    - 落点：data3 中位差 0.00 cm、最大 9.73 cm，即多数段和本机几乎相同，少数段完全走散。这和 SONIC 对微小扰动敏感一致（noisefloor 那条），但 12 段太少，**不能排除远端和本机之间有小的系统差**。
    - 所以结论里要带上的限制不变：D_Sx 对 D_S 的差里混有"换机器、换 numpy 版本"。检验办法也不变：用本机备份采集采到的 Dex1 段，看远端训练的 D_Sx 在本机数据上的误差是否和在远端验证集上一样。
  - 远端每次重置 20.7 s（data3）、28.0 s（data3b），是本机单进程（11.7 s、17.2 s）的约 1.7 倍，而且这是只有 2 个进程时的数；满载时还会更慢。

## 结果（贴原始输出，不转述）

## 意外

## 结论与下一步

## 独立复核
