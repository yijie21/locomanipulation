# STATE — 2026-12-01（分支 `selfwm`，工作区 `/workspace/code/locomanipulation-selfwm`，机器 vastgpu；自身模型线）

## 进行中（12-01 14:10 UTC 更新；这一节比下面各节新）

- **用户 12-01 的决定**：定靶场景用的是 Dex1 手（比 Dex3 轻 150 g），两个控制器的自身模型都在 Dex1 手上重采数据、重训。起因是 `dex1_mass_20261201`：把 Dex1 手配重到 Dex3 后，ScaleBFM 指尖悬空偏高 1–1.6 cm 基本消失（已确认，有复核）。
- **ScaleBFM**（`selfmodel_dex1data_20261201`，vastgpu，驱动 `dx_run.sh`，可续跑）：06:23 UTC 启动，14:06 UTC 采到 58 725 / 90 000，预计 18:00 UTC 采完，之后自动训练 D2x、离线对比、定靶测试，20:00 UTC 前后出结果。日志 `outputs/selfmodel_dex1data_20261201/logs/run.log`，结尾写 `DONE`。
- **SONIC**（`selfmodel_sonicdex1data_20261201`）：
  - **采集和训练交给另一台机器、另一个 agent 做**（用户 12-01）。照 `docs/handoff/selfmodel-sonicdex1-remote-20261201.md` 一步步做，脚本在 `scripts/experiments/selfmodel_sonicdex1data_20261201/remote/`。
  - vastgpu 上还有一份排在 ScaleBFM 后面的同样采集（`sdx_run.sh`，09:29 UTC 挂上，12 个进程要 15–25 小时），当备份。
  - 远端的数据和模型回到 `outputs/selfmodel_sonicdex1data_20261201/incoming/` 后：核对 md5 → 停掉本机备份采集，把它采的部分挪到 `local_partial/` → 把 `incoming/` 的 `data3/`、`data3b/`、`train/` 放到登记的位置，`touch logs/finished` → 续跑 `sdx_run.sh`（离线对比和定靶测试）。
  - 登记前的证据：SONIC 的 D_S 在定靶里悬空 z 偏差只有 0.11–0.38 cm，冒烟里换手的逐段差 5–6 cm 但方向不一致。**预计 D_Sx 的收益小**（待验证，不是结论）。
- 两条预注册的副本：`docs/handoff/notebook-20261120/selfmodel_dex1data_20261201.md`、`selfmodel_sonicdex1data_20261201.md`。结果出来后都要贴原始输出、开独立复核。
- **提交和推送**：12-01 用户要求把进度和代码推到 GitHub（分支 `selfwm`）。这个分支的提交钩子过不了（已提交的文件里有 217 个不符合 ruff 格式），所以提交一直用 `git commit --no-verify`。以后仍然只在用户要求时提交和推送。

## 接手先读（按顺序）

1. 本文件。
2. `DECISIONS.md` 最后一节（2026-12-01）：做了什么决定、为什么，**哪些方案已否决、不要再提**。
3. `TODO.md` 第 39 节：本线的全部待办，`[ ]` 是没做的。
4. 实验细节：`~/research-notebook/experiments/<id>.md`（每条有预注册、原始输出、意外、结论、独立复核原文），id 见 TODO 第 39 节。
5. 用户偏好和机器事实在自动记忆里：**新会话要从 `/workspace/code/locomanipulation` 启动**（记忆目录按这个路径存），但**所有读写都在 `locomanipulation-selfwm`**，不要写共享树 `/workspace/code/locomanipulation`。

## 当前进度（已确认：有笔记条目、原始输出和独立复核）

- **SIMPLE，ScaleBFM，主表（W12 节奏，两组同节奏）**，官方时限内抓起 / 30：
  - XMovePick 28 → 30，XMoveBendPick 24 → 30，BendPick（8 s）10 → 30，TabletopGrasp 18 → 30；合计 **80 → 120**，多 40 少 0，p 1.5e-05（`selfmodel_unified_w12_test_20261130`）。
  - 已确认的限制（报告里都写了）：W12 是看过前几轮测试局后在开发局选的；同一批测试局看了四次；登记的 C3 没过（直接发命令 XMoveBendPick 27 → 24），照报 120 是用户 11-30 的决定。
  - TabletopGrasp 的局数提升来自 cuRobo 避障路线（光走路线就 30 / 30）；自身模型在这里把落点误差减半（2.2 → 1.1 cm）（已确认，`selfmodel_unified_20261127` 的 JL / U 行）。
- **SIMPLE 新任务 BendPickTeleop**：30 对 22（p 0.008，`simple_newtasks_20261129`）。
- **SIMPLE，SONIC**：45 s 内 41 对 30（p 0.12），**没证明**（`selfmodel_unified_sonic_20261128`）。
- **三个针对性场景**（Dex1 合爪，自身模型修指尖 / 夹爪中心，60 局，直接发命令 / 自身模型）：
  - ScaleBFM 走过去（主结果，`targeted_dex1_20261130`）：钢琴 0 / 42，按钮 0 / 27，书架 21 / 48。
  - ScaleBFM 原地、选过站位（`targeted_stancepick_20261130`）：5 / 31，6 / 25，31 / 46。
  - SONIC 原地、选过站位（`targeted_stancepick_sonic_20261130`）：14 / 57，5 / 23，40 / 39（书架不成立）。
  - Dex3 按按钮：33 对 7（`targeted_button_20261130`）。
- **SONIC 自身模型 D_S 为什么不准**（`selfmodel_sonic_*_20261130`、`_regdata_20261201`）：验证误差 3.38 cm（ScaleBFM 的 D 1.84）；第一次伸手覆盖缺口已找到（走完身体还在动、手臂垂着）；加大模型、加正则、加历史都没用；"轨迹中段起点"数据留 25 % 即饱和。
- **汇总报告**：https://claude.ai/artifact/V1UveLrq3wwBotnbhCJGtb （第 7 版，私有，用户自己在 Share 菜单里分享）；源文件 `outputs/report_20261201/index.html`（+ videos/、posters/）。表格只有"直接发命令 / 自身模型"两列（用户 12-01）。
- **12-01 02:00 UTC 时没有在跑的进程；之后启动的见最上面"进行中"一节**（接手时用 `ps -eo cmd | grep -c "[s]imple_bench\|[t]3b_train"` 再查一次）。

## 假设 / 待验证（不要当结论继承）

- 假设：ScaleBFM 原地按钢琴比走过去少 11 局，是因为走过去后腰多扭约 17°、左膝更弯，伸手落到另一族姿势、指尖能压下去（只做了诊断，没有实验验证）。
- 假设：原地站位的最优点在扫描网格外（ScaleBFM 三个、SONIC 两个选点都在网格边上）。
- 待验证：XMoveBendPick 上 W12 让直接发命令丢 3 局，弱倾向是快抬起甩掉碰过桌的物体，快合手没排除（该任务没有开发局）。
- 外推：SONIC 再采一倍新重置（约 25 h）误差约 3.1–3.25 cm（三点学习曲线在变平，没有区间）。
- 待验证：针对性场景 SONIC 钢琴的选点让直接发命令偏弱（开发局 10 / 30，邻点 18 / 30），自身模型的优势 +43 可能被抬高（粗估换邻点约 +25，没跑）。

## 下一步（编号见 TODO 第 39 节；都要先问用户）

1. **39.9.7**：问用户 SONIC 要不要再采一倍同类数据（我的建议：不补；没试过的方向见 39.9.9）。
2. **39.6.5 / 39.6.6**：问用户要不要解决原地钢琴差距（站位网格外扩，或原地伸手从走过之后的姿势出发）。
3. **39.10**：用户说提交时，提交本线的代码改动和笔记结果（只提交本线文件，见下面"不要提交"）。

## 卡点 / 规矩

- 任何实验先得用户点头；先写笔记条目（假设、预测、判据），条目和脚本**单独提交**（`git commit --no-verify`）再运行；跑实验的 Bash 第一行写 `# notebook: <id>`；结果出来后贴原始输出，开独立子代理复核，复核原文贴进条目，按复核改写结论。
- 回复用户一律用中文；报告和表格只放"直接发命令 / 自身模型"，用真名（ScaleBFM、SONIC），不造合成名。
- 只用 GPU 1；整机进程 ≤ 15；`NUMPY_MADVISE_HUGEPAGE=0`；不碰别的会话的进程（4090 上的 SAM 3、GPU 0 上的任务、`simple_art_r5` 长任务）。
- **会话结束会把后台训练一起杀掉**（12-01 发生过）：长任务用 `setsid nohup ... &` 脱离会话，再用后台 `until grep -q DONE <run.log>; do sleep 30; done` 等结果。
- D_S 训练一次载入约 20 GB 数据：同时最多跑 2 个（4 个会被内存杀掉，exit 137）。
- 不要提交：outputs/、third_party/、数据、密钥；`src/locomani/tasks/scene/perceive.py`、`selfcal.py` 属另一个会话。不要 `git add -A`。不要推送。

## 关键路径与命令

```bash
W=/workspace/code/locomanipulation-selfwm; cd $W
# SIMPLE 主表（W12）测试局的冻结副本、运行和评估
ls outputs/selfmodel_unified_w12_test_20261130/{asrun,run}
python3 scripts/experiments/selfmodel_unified_f3_20261130/w12_test_eval.py outputs/selfmodel_unified_w12_test_20261130/run outputs/selfmodel_unified_20261127/run
# 针对性场景选站位（ScaleBFM / SONIC）：扫描 → 选 → 开发复核 → 冻结副本测试 → 评估
bash scripts/experiments/targeted_stancepick_20261130/sp_drive.sh        # 输出 outputs/targeted_stancepick_20261130/
bash scripts/experiments/targeted_stancepick_20261130/sp_drive_sonic.sh  # 输出 outputs/targeted_stancepick_sonic_20261130/
python3 scripts/experiments/targeted_stancepick_20261130/sp_eval.py outputs/targeted_stancepick_sonic_20261130 sonic
# SONIC D_S 离线训练变体（weight decay / dropout / 中段起点比例），两个一组
bash scripts/experiments/selfmodel_sonic_offline_20261130/reg_run.sh     # 包装器 t3b_train_reg.py；大小变体 t3b_train_size.py
# SIMPLE 视频：重跑测试局（--film）→ Isaac 渲染 → 2x2 合成
ls outputs/report_videos_w12_20261130/{rerun.sh,render.sh,compose.py,run_all.sh}
# 更新报告：编辑 outputs/report_20261201/index.html，用 Artifact 工具 publish（url 填上面的报告链接，先 read 再改）
```

- SIMPLE 的 W12 开关：`--settle-v 0.02 --close-s 0.3 --close-hold-s 0.2 --lift-speed 0.2 --pre-s 0 --settle-win-steps 12`（`simple_bench.py`，默认全关）。
- 自身模型：ScaleBFM 的 D `outputs/selfmodel_simpledata_vastgpu_20261127/train/models_D_s0/E3_ensemble_f1`；Dex1 场景用 D2 `outputs/selfmodel_simpledata2_vastgpu_20261128/train/models_D2_s0/E3_ensemble_f1`；SONIC 的 D_S `outputs/selfmodel_simplesonicdata_vastgpu_20261128/train/models_D_s0/E3_ensemble_f1`（推理时 `REACHWM_WALKED0=1`）。

## 已完成的改动（交给 git）

- 已提交的只有预注册：`git log --oneline 50629337^..HEAD`（11-28 到 12-01 每个实验一条）。
- 没提交的代码改动：`git status --short scripts src`。结果和复核在 `~/research-notebook/experiments/` 里（那是另一个目录，不在这个仓库）。
