# Humanoid VLA Agent-Guided Manifold RSI — 完整工作记录、五代迭代日志与核心教训交接文档

> **文档用途**：本文档汇总了本项目从最初构思到全量 LocoMan 36 任务 3 轮闭环实验的全部技术演进、定量实验结果、底层架构细节、踩坑教训以及当前瓶颈的量化诊断，供后续协作 Agent 或研究者直接接手分析与设计下一轮方案。
>
> **关联本地数据文件**：
> - 36 任务 3 轮完整结构化结果 JSON：`/Users/zed/code/rsi/locoman_36tasks_3round_summary.json`
> - 36 任务 3 轮分任务明细报告：`/Users/zed/code/rsi/locoman_36tasks_3round_report.md`
> - 6 大类公平对照与消融结果 JSON：`/Users/zed/code/rsi/locoman_6cat_fair_showcase/summary_6cat_table.json` 与 `/Users/zed/code/rsi/locoman_6cat_fair_showcase/summary_r3_agent_vs_baselines.json`

---

## 1. 核心研究主线与当前系统形态（Research Thesis & Architecture）

### 1.1 问题背景与核心矛盾
双足人形机器人全身移动操作（Whole-Body Loco-Manipulation，如 Unitree G1 43-DoF + SONIC 50 Hz 全身底层控制器 + GR00T-N1.7-3B VLA 策略）在长程与精细接触任务中面临典型的**“最后几厘米边界失稳与死锁”**问题：
- 预训练/模仿学习得到的端到端 VLA 具备高频平滑的全身协调运动先验，但在初始站位扰动（OOD）、走近到操作交接（loco-to-manip handoff）、深蹲够取或双臂对齐时，极易卡死在目标外几厘米处（stance deadlock）、抓空或倾覆失稳；
- 多模态视觉大模型/智能体（`SAM 3` + `Cosmos-Reason2-2B` VLM）具备强大的开放词表视觉定位与语义级故障归因能力，但没有 50 Hz 全身动力学控制精度，且无法在测试部署期实时高频介入。

### 1.2 当前方法闭环（Agent-Guided Continuous On-Manifold RSI）
我们将“智能体语义纠偏”与“连续流形可行性评价器（Viability Critic $V_\phi$）”结合在**离线/训练期自进化采集闭环**中，并在每轮将救活的跨边界轨迹反向蒸馏回端到端 VLA：
1. **底层流形分解（SONIC 16-D Manipulation-Null Tangent Subspace $\mathcal{T}_\perp$）**：
   - 对 SONIC v1.1 的 64 维连续运动潜空间（FSQ 量化前）做雅可比零空间正交分解，提取出不破坏双臂末端操作协调关系的 **16 维全身站姿/步态调整切子空间 $\mathcal{T}_\perp$**（涵盖前后微步 `dx`、侧移 `dy`、朝向对齐 `dyaw`、下蹲高度 `dz` 及骨盆平衡补偿）。
2. **训练期多模态 Agent 反事实边界救活（`mode="agent_harvest"`，仅在严格零重叠 `train_raw` 场景运行）**：
   - 先由当前轮次 VLA 自主执行；当发生超时（`timeout`）、原地死锁（`stance_deadlock`）或倾覆（`fall_down`）时，**不丢弃失败回合**，而是由 `EpisodeVisualRescueAgent` 定位因果失误锚点 $t_{\text{anc}}$（综合手部闭合历史、深蹲工作区进入状态、躯干位移停滞拐点）；
   - 在锚点处调用 **`SAM 3`** 提取目标/次级容器 2D 掩码质心与面积占比，并将锚点帧与失败帧输入 **`Cosmos-Reason2-2B` VLM** 诊断语义纠偏方向（`step_closer` / `step_back` / `turn_align` / `fine_manifold` 及 `dx_cm, dy_cm, dyaw_deg`）；
   - 将语义纠偏方向投影为 $\mathcal{T}_\perp$ 内的种子向量 $\alpha_{\text{seed}}$，并以当前可微流形评价器 $V_\phi = (V_{\text{dyn}}, V_{\text{prog}})$ 在 $\mathcal{T}_\perp$ 内做带黎曼梯度的投影上升优化，**100% 在流形内叠加到 VLA 自身流匹配动作块上**执行约 `0.8 s`（40 ticks），随后交还 VLA 继续执行直至任务成功；
   - 对救活轨迹执行死锁静止帧裁剪（`trim_dead_stalls`）后落盘为干净 50 Hz LeRobot 演示，同时自动收集同一锚点下“失败动作块 vs 救活动作块”的 **Bradley-Terry 反事实连续偏好对**。
3. **轮次级 VLM 反思与协同后训练（Round-Level Reflection + Critic & WiSE-FT VLA Update）**：
   - 每轮采集结束后，由轮次级 VLM 反思器分析各任务纯成功率、救活率与尝试次数，输出下一轮各任务的 `replay_boost`、`manifold_gain` 与分支预算 JSON；
   - 用累积采集轨迹与反事实偏好对更新 154 维零特权机载可微评价器 $V_\phi^{(k)}$；
   - 将救活轨迹按优先级混入基础演示集，对 VLA 做短步数微调（600～850 步），并与锚点模型做 **WiSE-FT 近端测地线权重融合**（$\theta_{\text{prox}} = (1-\alpha)\theta_0 + \alpha\theta_{\text{tuned}}$）防止灾难性遗忘。
4. **测试期零泄漏纯机载闭环评测（`mode="online_manifold_vphi"`，在官方 `eval_official` 场景运行）**：
   - **严格禁止调用任何 Agent、SAM 3、VLM、外部规划器或仿真回退**；仅靠进化后的端到端 VLA 结合机载 50 Hz $V_\phi$（多粒子流引导筛选 + 卡死时 $\mathcal{T}_\perp$ 切向梯度微调 + IMU 临崖时 50 Hz Latent CBF 安全投影）单向闭环运行。

---

## 2. 集群环境、硬件红线与代码仓库地图（Infrastructure & Codebase Map）

### 2.1 远程服务器与严格硬件红线
两台服务器挂载同一高速并行文件系统 `/wuji-vefps-D`（余量 >1 TB）及共享存储 `/ml-platform-auto-created-required-2111674479-cn-shanghai`：
- **Host A**：`ssh 4090a`（4× RTX 4090 D，单卡 23,028 MiB）
  - **硬件铁律**：**绝对禁止在 `4090a` 的 `GPU 0` 上运行训练或仿真任务**（`GPU 0` 有其他同事长期运行的 `curobo/plan_server.py` 以及共享的 `sam3_server.py` 端口 `18832`）。必须显式设置 `CUDA_DEVICE_ORDER=PCI_BUS_ID` 并仅使用 **`CUDA_VISIBLE_DEVICES=1,2,3`**。
- **Host B**：`ssh 4090b`（2× RTX 4090 D）
  - `GPU 0, 1` 均可自由使用（`4090b` 的 `GPU 0` 上额外部署了本地 `sam3_server.py --port 18832` 约占 4.7 GiB）。
- **注意**：不要杀两台机器上的 `keepalive` tmux 进程（占卡保活脚本在检测到显存占用时会自动退让）。
- **核心 Python 环境**：`/wuji-vefps-D/wuji-il/yijie/code/HUMANO/.venv/bin/python`（含 PyTorch, DeepSpeed ZeRO-2, MuJoCo 3.2 EGL, ONNXRuntime, GR00T-N1.7）。

### 2.2 远程核心目录演进结构（`/wuji-vefps-D/wuji-il/yijie/locoman_mvp/`）
- `LocoMan_fast/`：从慢速 FSX 存储完整预热至高速 `vePFS` 的 LocoMan 全部网格（35,151 个文件）、SONIC v1.1 ONNX 编解码器、全部 36 任务官方评测 XML、原始轨迹 XML，以及 **`mjb_cache_36tasks/`（72 个预编译二进制 `.mjb` 物理模型缓存）**。
- `code/`：第 1 代基础环境接口（`locoman_sonic_env.py`）、GR00T 微调入口（`run_locoman_finetune.py`）与最初 7 原语脚本验证代码。
- `code_v2/`：第 2 代 2 任务无脚本连续流形协同进化代码（SONIC 16 维切空间基分解 `sonic_manifold_basis.npz`、流引导器 `gr00t_flow_steerer.py`、双头评价器）。
- `code_v3/`：第 3 代扩展至 LocoMan 六大能力类别代表任务（6-Cat）的无脚本流形协同进化代码与公平基线（`Extra-Step SFT`、`Naive RFT`）。
- `code_v4/`：第 4 代 6-Cat **多模态视觉 Agent 引导流形 RSI** 代码（`semantic_stance_actuator.py`、严格 On-Manifold $\mathcal{T}_\perp$ 救活、WiSE-FT 近端融合，盲测达 `44.17%`）。
- `code_v5_36tasks/`：**第 5 代（最新）全量 36 任务统一通才框架**：
  - `locoman_36tasks_env.py`：全 36 任务 50 Hz MuJoCo + SONIC v1.1 闭环环境（支持 `.mjb` + 进程内模型/渲染器单例缓存、154 维零特权本体向量、全 36 任务局部坐标系/AABB 物理成功判定、双端 `train_raw` / `eval_official` 严格物理隔离）。
  - `train_disjoint_scenes_36tasks.json`：经全 20 个官方评测场景自由关节 `qpos0` 三维世界坐标严格核验（距离 `>= 8 mm`）的 1,401 个零泄漏 `train_raw` 场景清单。
  - `task_index_map_36tasks.json`：36 任务语言指令、原生 LeRobot `task_index`（`0..34`）与相机俯仰角（`pitch_deg`）映射表。
  - `viability_critic_36tasks.py`：154 维输入双头可微评价器 `DifferentiableViabilityCritic36`（支持 `seed_alphas` Agent 种子黎曼梯度上升与 50 Hz `project_50hz_latent_cbf`）。
  - `episode_rescue_agent_36tasks.py` + `cosmos_vlm_server.py`：全 36 任务 `SAM 3` + `Cosmos-Reason2-2B`（支持本地 `127.0.0.1:18833` 常驻 HTTP 服务共享显存）+ $\mathcal{T}_\perp$ 在流形救活智能体。
  - `round_reflect_agent_36tasks.py`：轮次级 VLM 反思规划器。
  - `agent_guided_36tasks_runner.py`：支持蛇形时长均衡分片的统一采集/盲测执行器。
  - `merge_and_train_36tasks.py`：零复制软链接 LeRobot v2.1 增强数据集构建器、评价器训练器与 WiSE-FT 权重融合器。

---

## 3. 五代完整迭代编年史与定量实验记录（Chronological Iteration History）

### Stage 0：早期探索 — 从“改 Markdown 脚本的 RSI”到 `box-b` 双臂抱箱 VLA 闭环
1. **否定纯文本/改启发式脚本的假 RSI**：项目最初检视了仅靠 LLM 修改 Markdown 规则或控制器超参的传统脚本式 RSI，确认其无法沉淀为可泛化的神经网络策略，因此确立了**“在仿真闭环中采集跨边界恢复轨迹 → 微调提升端到端 VLA”**的路线。
2. **物流间 `box-b` 双臂抱箱最小闭环（仓库 `/wuji-vefps-D/wuji-il/yijie/ws/code/loco-robot-dev-rsi`）**：
   - **发现 1（跨底层控制器具身鸿沟）**：将 ScaleBFM Teacher 轨迹直接编码进 SONIC v1.1 实测 `0/30` 成功，原因是 SONIC 蹲姿骨盆比 ScaleBFM 高 `+7.2 cm`（`68.3` vs `61.1 cm`）；改为直接在原生 `SonicMotor(g1_full, use_servo=True)` 上采原生 64 维 FSQ token 后，开环重放即达 `67%` 且 `0%` 摔倒。
   - **发现 2（GR00T 空具身槽位梯度消失鞍点）**：新注册的空具身槽位 `slot 11`（随机小权重 `0.02*randn`, `bias=0`）导致穿过 32 层预训练 DiT 的 `state_encoder` 梯度萎缩 **`1,642 倍`**（训练 3,300 步 `loss` 卡死在 `1.05`，成功率 `0/30`）；从预训练 Unitree-G1 `slot 25` 热启动初始化 `slot 11` 后，第 1 步即打破鞍点，`loss` 降至 `0.048`。
   - **发现 3（马尔可夫动作块策略的“静止吸收不动点”）**：演示数据中超过 VLA 40 帧（`0.8 s`）视野的静止等待段（如 `SETTLE_S` 83 帧、`hug_crouch` 40 帧）会导致马尔可夫 VLA 推理时陷入“看到自己静止 → 继续输出静止”的死循环；裁剪/压缩预抬升静止帧（`--compress-pauses`）后首次打通端到端自主走近→下蹲→双臂抱起 `+44 cm`→保持（接近率从 `6.7%` 升至 `86.7%`，全程 `0%` 摔倒）。

### Stage 1：基准选型 — 放弃 `LocoManiLab`，确立 **LocoMan** 全量基准
- 实测 `HUMANO` 任务偏短程单一，而 `LocoManiLab` 物体建模与渲染材质粗糙（例如面包渲染得像石头、刷子无纹理，导致 `SAM 3` 和 VLM 均无法识别目标），不适合多模态视觉 Agent 介入。
- 最终选定并完整下载了 **LocoMan**（`Zhutengjie/LocoMan`）：包含 **6 大能力类别 × 6 子任务 = 36 个全身移动操作任务**（`Upper-Body-Manipulation`, `Lower-Body-Control`, `Whole-Body-Coordination`, `Bimanual-Coordination`, `Postural-Adaptation`, `Long-Horizon-Execution`），共 `4,549` 条 50 Hz 演示（`2,574,111` 帧）及每任务 20 个官方评测场景（共 `720` 个官方盲测场景），且同构使用 Unitree G1 + SONIC v1.1 64-D token + 头部 ZED 左目 `376×672` RGB。
- **防刷榜（Anti-Leakage）严格协议建立**：确认官方演示集 `raw_trajectories` 与官方评测集 `eval_tasks_six_categories` 存在部分初始位姿接近的场景；因此专门构建三维物理坐标去重器，剔除所有与任意 20 个官方评测场景距离 `< 8 mm` 的训练场景，确保**所有交互式救活采集只在无重叠 `train_raw` 上进行，测试期在 `eval_official` 上零交互盲测**。

### Stage 2 & 3（`code_v2` → `code_v3`）：LocoMan 六大类代表任务（6-Cat）公平基线与无脚本流形协同进化
在每个大类选取 1 个代表任务（`Upper-Body/task6`, `Lower-Body/task6`, `Whole-Body/task2`, `Bimanual/task6`, `Postural/task6`, `Long-Horizon/task6`），在 `240` 个官方盲测回合（120 Nominal ID + 120 Perturbed OOD）上完成严格同预算基线对比：

| 方法（6-Cat 统一模型，240 回合官方盲测） | 总体成功率 | Nominal ID | Perturbed OOD | 摔倒率 | 核心结论 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Base VLA (Offline IL)** | `31.67%` | `35.00%` | `28.33%` | `0.00%` | 离线模仿学习基线 |
| **Naive RFT（同仿真步数自采样成功轨迹微调）** | **`23.75%`** | `21.67%` | `25.83%` | `0.42%` | **比基座倒退 `-7.92 pp`！** 仅收集自身已会做的容易场景导致严重模式坍缩 |
| **Extra-Step SFT（继续离线训练同步数）** | `36.25%` | `42.50%` | `30.00%` | `1.67%` | ID 有提升但 OOD 改善有限，且倾覆摔倒率上升 |
| **Base VLA + Online $V_\phi$（仅测试期流形引导）** | `37.92%` | `37.50%` | `38.33%` | `0.00%` | 证明 16 维 $\mathcal{T}_\perp$ 流形评价器在 OOD 纠偏与防摔上的直接增益 |
| **Pure Manifold Critic Co-Evolution (v3 R2)** | `40.83%` | `49.17%` | `32.50%` | `0.83%` | 无语义 Agent 时靠 $V_\phi$ 反事实分支救活微调可达 `40.83%`，但盲搜效率偏低 |

### Stage 4（`code_v4`）：引入多模态视觉 Agent 引导 + 攻克“离流形速度场冲突” → 6-Cat 突破至 **`44.17%`**
为了解决无智能体盲目采样在语义级失误（走偏、站太远、未对准抽屉/箱子）上搜索慢的问题，引入 `SAM 3 + Cosmos-Reason2-2B` Agent 介入反事实救活：
- **关键负结果与核心突破（Off-Manifold Multimodal Flow Conflict）**：
  - *第一版失败尝试*：当机器人站得太远时，让 Agent 调用外部 SONIC 步态规划器（`planner_sonic`，冻结上肢仅走步）生成走近桥接段再交给 VLA。虽然采集期能救活大量轨迹，但**微调后 VLA 盲测成功率反而大幅下跌**！
  - *根因诊断*：`planner_sonic` 产出的“死板冻结双臂步态 token”与 VLA 演示库中“边走边抬手预备抓取的全身自然协同 token”在同一视觉观测下指向截然不同的动作模式，导致 **Flow-Matching DiT 学到两条相撞的速度场并取了残废的平均速度向量**，同时过多步数的微调破坏了预训练特征。
  - *根治方案*：**100% 砍掉外部离线规划器桥接**，强制 Agent 的一切语义姿态调整指令通过 `SemanticManifoldProjector` 严格投影到 SONIC 16 维零空间 $\mathcal{T}_\perp$ 内并叠加在 VLA 自身预测的 base flow 上（**Strictly On-Manifold $\mathcal{T}_\perp$**），配合 **WiSE-FT 近端权重融合（`alpha=0.50`）** 与静止帧裁剪。
- **修复后 6-Cat 定量结果（240 回合官方盲测）**：
  - **总体盲测成功率跃升至 `44.17%`（`106/240`，较基座 `+12.50 pp`）**，其中 **Nominal ID 达 `50.00%`**、**Perturbed OOD 达 `38.33%`**、**摔倒率 `0.00%`**（各分项：`Lower-Body/task6` **`82.5%`**、`Whole-Body/task2` **`60.0%`**、`Bimanual/task6` **`45.0%`**、`Long-Horizon/task6` **`42.5%`**、`Upper-Body/task6` **`32.5%`**）。
  - **搜索效率飞跃**：每次成功救活所需的平均反事实分支尝试次数从盲目流形搜索的 **`6.08` 次**、纯 Critic 的 **`4.50` 次**大幅压缩至 **`2.82` 次**（2 次以内直接救活命中率从 `23.1%` 提升至 **`58.2%`**）。

### Stage 5（`code_v5_36tasks`）：8 小时预算下扩展至 LocoMan 全量 **36 任务单一通才模型** 3 轮进化
在约 8 小时总墙钟预算内，训练 **1 个统一处理全部 36 任务的 `GR00T-N1.7-3B` 通才模型 + 1 个统一的 154 维 `DifferentiableViabilityCritic36`**，完成 Round 0 → Round 1 → Round 2 → Round 3 全流程（共 **2,880 个官方盲测回合** + **504 个严格无重叠 `train_raw` 采集回合**）：

1. **官方零泄漏盲测演进（每轮 720 回合：360 ID + 360 OOD）**：
   - **Round 0（Base 36-Task VLA，6,400 步）**：总体 **`18.33%`**（`132/720`）| ID `18.61%` | OOD `18.06%` | 摔倒率 `0.28%`
   - **Round 1（Agent-RSI，600 步 + WiSE `0.45`）**：总体 **`19.72%`**（`142/720`）| ID `19.72%` | OOD `19.72%` | 摔倒率 **`0.00%`**
   - **Round 2（Agent-RSI，750 步 + WiSE `0.52`）**：总体 **`20.69%`**（`149/720`）| ID `23.89%` | OOD `17.50%` | 摔倒率 **`0.00%`**
   - **Round 3（Agent-RSI，850 步 + WiSE `0.47`）**：总体 **`24.03%`**（`173/720`，**`+5.70 pp` / 相对提升 `+31.1%`**）| **ID `28.06%`（`+9.45 pp` / 相对提升 `+50.8%`）** | **OOD `20.00%`** | 摔倒率 **`0.00%`（R1–R3 连续 2,160 回合零摔倒）**
   - **六大类 R0 → R3 盲测变化**：
     - `Bimanual-Coordination`：`5.83% → 15.83%`（**`+10.00 pp`, 2.72×**；ID `8.3% → 23.3%`）
     - `Lower-Body-Control`：`48.33% → 57.50%`（**`+9.17 pp`**，R2 峰值达 `64.17%`）
     - `Upper-Body-Manipulation`：`23.33% → 31.67%`（**`+8.34 pp`**，ID `25.0% → 41.7%`）
     - `Postural-Adaptation`：`6.67% → 11.67%`（**`+5.00 pp`, 1.75×**）
     - `Whole-Body-Coordination`：`22.50% → 25.00%`（**`+2.50 pp`**）
     - `Long-Horizon-Execution`：`3.33% → 2.50%`（R2 峰值 `5.83%`，ID 从 `1.7%` 升至 `5.0%～6.7%`）
   - **显著涨分单任务示例**：`Bimanual/task4` `10% → 60%`（`+50 pp`）、`Upper-Body/task3` `20% → 50%`（`+30 pp`）、`Lower-Body/task1` `25% → 55%`（R2 达 `90%`）、`Postural/task3` `0% → 20%`、`Upper-Body/task1` `0% → 20%`、`Bimanual/task6` `5% → 25%`、`Lower-Body/task5` `80% → 95%`、`Whole-Body/task6` `90% → 100%`。

2. **无重叠 `train_raw` 采集演进与评价器质量**：
   - **R1（场景 `0,1,2`，216 回合）**：纯 VLA `16.67%` → Agent 救活 **`+49` 条**（平均尝试 `2.71` 次）→ 采集总成功率 `39.35%`（覆盖 `23/36` 任务）；
   - **R2（新场景 `3,4`，144 回合）**：纯 VLA `18.75%` → Agent+$V_\phi^{(1)}$ 救活 **`+28` 条**（平均尝试 `2.75` 次）→ 采集总成功率 `38.19%`（累计 `77` 条，覆盖 `28/36` 任务）；
   - **R3（新场景 `5,6`，144 回合）**：纯 VLA **`20.83%`** → Agent+$V_\phi^{(2)}$ 救活 **`+26` 条**（平均尝试降至 **`2.38` 次**）→ 采集总成功率 `38.89%`（累计 **`103` 条**，覆盖 **`30/36` 任务**）；
   - **可微流形评价器 $V_\phi^{(3)}$**：累积 `55,306` 个样本 + `191` 组反事实连续偏好对，动力学安全验证准确率 `99.89%`、任务进度验证准确率 `98.31%`、反事实偏好对排序准确率 **`100.0%`**。

---

## 4. 十大核心科研与工程踩坑教训（10 Hard-Won Lessons Learned）

1. **教训 1（Naive RFT 自采样必然导致模式坍缩）**：在人形移动操作上，只拿当前 VLA 侥幸成功的 rollout 回流微调（Naive RFT），会让策略过度拟合容易的初始位姿而丢失边界恢复能力（6-Cat 实测从 `31.67%` 暴跌至 `23.75%`）。**真正高信息增益的数据只存在于“原本失败、经最小流形干预跨过决策边界被救活”的反事实恢复轨迹中**。
2. **教训 2（严禁将“离流形外部控制器动作”与 VLA 流匹配数据直接混训）**：Flow-Matching DiT 对同一观测下的双模态动作极其敏感。外部步态规划器（冻结上肢）与 VLA 原生全身协同动作混训会产生相撞的速度场均值；**一切智能体纠偏必须投影在底层控制器的零空间切流形 $\mathcal{T}_\perp$ 内并叠加在 VLA 自身 base flow 上（Strictly On-Manifold）**。
3. **教训 3（马尔可夫动作块 VLA 必须清洗/裁剪静止死锁段）**：无论是 Teacher 状态机停顿还是救活前的原地卡死段，只要静止帧长度接近或超过 VLA 动作预测窗口（`40 ticks = 0.8 s`），微调后都会变成推理期的吸收不动点；入库前执行 `trim_dead_stalls` 是刚需。
4. **教训 4（MuJoCo 自由关节 `qpos0` 防泄漏陷阱）**：在 MuJoCo 中，带 `<freejoint/>` 的桌面/地面物体在官方评测 XML 里的 `<body pos="..." quat="..."/>` 是在编译期烘焙进 `model.qpos0` 的；若复用内存中的 `MjModel` 时只改 `model.body_pos` 而不改对应自由关节的 `model.qpos0[qadr:qadr+7]`，`mj_resetData` 会把物体重置回 `scene_00` 的旧位置！我们在第 5 代中同时精确更新 `body_pos`、`body_quat` 与自由关节 `qpos0`，经实测与 `from_xml_path` 达到 `1e-16` 浮点位级一致，并据此额外筛除了 `277` 个与官方 `scene_01..19` 潜在重叠的训练场景。
5. **教训 5（高模 ASCII `.obj` 重复凸包编译是隐藏吞吐杀手，`.mjb` 二进制缓存可提速 500 倍）**：`Postural-Adaptation/task4`（购物篮 `shopping_basket007`，单个 `.obj` 达 37 MB，含 80 个网格）每次 `MjModel.from_xml_path` 耗时 `45～150 s`；将全部 36 任务预编译为二进制 `.mjb` 并在进程内按任务缓存 `(MjModel, Renderer)` 后，回合重置耗时从 `4～150 s` 骤降至 **`0.29 s`**。
6. **教训 6（仿真时间瓶颈不在 EGL 渲染，而在 CPU 物理与多粒子模型推理）**：在 `4090b` 实测毫秒级拆解：MuJoCo EGL 渲染 `376×672` 仅需 **`0.72 ms/帧`（占比 `< 8%`）**，真正耗时大头是 **CPU 端 MuJoCo 接触物理 + ONNX SONIC 解码器（`8.19 ms/step`，占 `~60%`）** 以及 **3B VLA DiT 推理（占 `~30%`）**。因此换新渲染器（如 SpatialRT）收益不足 5%；真正的提速杠杆是**多进程高并发吃满多核 CPU**。
7. **教训 7（将 VLM 拆为本地常驻 HTTP 服务可把单卡并发度翻倍）**：原本每个采集进程各自加载 `GR00T-3B`（6.5 GiB）+ `Cosmos-Reason2-2B`（4.4 GiB）占 12 GiB，单张 23 GiB 4090 只能跑 1 个 worker（GPU 利用率仅 15%）；把 `Cosmos-Reason2-2B` 拆为每台机器 1 个线程安全本地 HTTP 服务（端口 `18833`，同 `sam3_server` `18832`）后，单卡可稳跑 2～3 个 worker（5 卡开 **12 并发**），配合**蛇形时长均衡分片（Zig-Zag Duration Balancing）**与**锚点后反事实分支步数上限截断**，将单轮采集时间从 >2 小时压缩至 **`26 分钟`**（注：进入 3 卡 DeepSpeed ZeRO-2 微调前需临时停掉同卡上的 VLM 服务释放 4.4 GiB 以防训练峰值 OOM）。
8. **教训 8（测试期初始扰动窗口的 In-ODE Tweedie $V_\phi$ 引导对 OOD 自纠偏至关重要）**：在 R2 盲测中曾为了提速在非失稳常态关闭了 `t = 0..150` 步的 In-ODE Tweedie $V_\phi$ 流速度引导，结果导致 `Upper-Body` OOD 从 `18.3%` 跌至 `5.0%`；在 R3 恢复初始 `t <= 150` 步（前 3 秒站姿调整窗口）及失稳窗口的流引导后，`Upper-Body` OOD 立刻恢复至 `21.7%`（ID 冲上 `41.7%`）。
9. **教训 9（GR00T 新具身槽位必须热启动，且 24 GB 4090 上应冻结 ViT 仅训 Projector + DiT）**：空具身槽位必须从已有 G1 槽位拷贝初始化以防梯度消失；在 24 GB 4090 上开启 `--tune-visual` 即使 `batch=3` 也会在 22+ GiB OOM，而冻结视觉骨干、用 DeepSpeed ZeRO-2 训练 Projector + 1.1B DiT（`global_batch_size=48`, `bf16`）可稳定在 **`1.47 steps/sec`**（600 步仅需 7 分钟）。
10. **教训 10（SSH 远程自动化脚本红线）**：切勿在同一条单引号 SSH 命令里既写 `pkill -f pattern` 又包含匹配该 `pattern` 的文本（会误杀 SSH 自身返回 `exit 255`）；远程生成 Python 脚本后务必先跑 `py_compile.compile(..., doraise=True)` 再启动长任务。

---

## 5. 为什么 36 任务 3 轮后仍只有 `24.03%`？—— 四大核心瓶颈量化诊断

对比同一方法在 **6-Cat 模型上的 `44.17%`（ID `50.0%`）** 与 **36 任务单模型上的 `24.03%`（ID `28.06%`）**，当前卡住上限的四大根因非常清晰且均已被数据证实：

### 瓶颈 A：8 小时限时导致**基座仅训了 `0.119` Epoch + 救活轨迹在微调中被稀释至单任务 `67 帧`**
- **基座欠训练**：`locoman_36tasks_base` 共 `2,574,111` 帧，Round-0 基座训练 `6,400 步 × bs=48 = 307,200` 帧 = **仅 `0.119` 个 Epoch**（平均每任务仅 ~178 步梯度更新，仅为 6-Cat 模型单任务训练量的 1/4）。
- **救活样本稀释**：`merge_and_train_36tasks.py` 中对单条救活轨迹设了 `n_copies <= 4` 上限，导致 `locoman_36tasks_r3` 中 103 条救活轨迹（402 份拷贝，`162,303` 帧）占总帧数 `2,736,414` 的比例**仅为 `5.93%`**！在 R3 微调的 `850 步 × 48 = 40,800` 个采样帧中，**平均每个任务只见到了 `67.2` 帧救活数据（不足 1.5 个 mini-batch）**，再经 WiSE-FT `alpha=0.47` 折半后更新量极小。
- *铁证*：`Lower-Body/task6` 在采集期被 Agent 救活了 **`10/14` 条（71.4%）**，但在 36 任务微调后盲测仅 `25.0%`（而在未受 36 任务稀释的 6-Cat 模型中同一任务高达 **`82.5%`**）；`Upper-Body/task4` 救活 `7/13` 条、盲测仍停在 `15%`。

### 瓶颈 B：36 任务共享单一流匹配动作头的**跨轮次“跷跷板遗忘”**
- 有 **7 个任务在 R1 或 R2 已经冲上高位，却在 R3 被其他任务梯度冲淡回落**：
  - `Lower-Body/task1`：R0 `25%` → **R2 `90%`** → R3 `55%`
  - `Lower-Body/task6`：R0 `15%` → **R2 `45%`** → R3 `25%`
  - `Long-Horizon/task3`：R0 `5%` → **R2 `20%`** → R3 `5%`
  - `Bimanual/task3`：R0 `0%` → **R2 `15%`** → R3 `0%`
  - `Long-Horizon/task6`：R0 `15%` → **R1 `20%`** → R3 `5%`
  - `Bimanual/task5`：R0 `10%` → **R1 `20%`** → R3 `5%`
  - `Whole-Body/task2`：R0 `30%` → **R1 `35%`** → R3 `20%`
- **根因**：36 种全身姿态（深蹲摸地 vs 站立开高柜）共享全部 DiT 参数，且每轮退回 R0 重新随机短步采样微调并用单一标量 `alpha` 全局线性插值，缺乏按能力类别/任务解耦的适配器（如 Category-LoRA 或 MoE Action Head）。

### 瓶颈 C：Agent 动作空间仅限 `16-D` 下肢/站姿切空间 $\mathcal{T}_\perp$ + 长程多阶段无“分段锁存”
- 全场有 **6 个任务四轮盲测全为 `0%` 且采集救活 `HarvResc = 0/14`**：`Long-Horizon/task1, 2, 4, 5`、`Whole-Body/task5`（蹲捡地面细酸奶瓶）、`Postural/task6`（拎地面浇水壶上桌）。
- 日志证实这 6 个任务的 **`SAM 3` 目标可见率达 `87%～100%`**（并非感知失败），真正死因有二：
  1. **缺上肢腕部/手指闭合相位纠偏**：$\mathcal{T}_\perp$ 只管站位/下蹲，双臂轨迹与灵巧手闭合时机 100% 依赖原 VLA；当欠训练 VLA 连细小提手/瓶身的抓握闭合动作都没学会时，站位再准依然抓空；
  2. **缺多阶段里程碑锁存（Sub-stage Milestone Ratcheting）**：如 `Long-Horizon/task2`（开抽屉→取瓶→入盒→搬盒上桌，48 秒 3～4 个串联阶段），当前要求从单锚点一镜到底跑完全程才保存，串联成功概率 $p_1 p_2 p_3 \approx 0$，导致 `0` 救活 → `0` 正样本回流 → 永远 `0%` 的死锁。

### 瓶颈 D：单任务采集预算过薄（三轮共 14 次 rollout）与个别低纹理细小物体单目遮挡
- 每任务三轮仅探索 14 个回合，多数任务仅获 1～4 条救活轨迹；
- 少数低纹理/细小目标在手臂伸出遮挡单目头部相机后丢失分割（如 `Postural/task5` 刷子任务 `SAM 3` 可见率仅 **`8.0%`**，`Bimanual/task2` 凳子可见率 `27.3%`）。

---

## 6. 建议与协作 Agent 重点讨论的四大破局方向（Actionable Next Steps）

1. **方向 1（零新采集成本、立竿见影的训练侧验证）—— 充足基座训练 + 50/50 双池平衡采样 + Category-LoRA / MoE 解耦**：
   - 先把 36 任务基座从 `6,400` 步补训至 `25,000～32,000` 步（约 `0.5～0.6` Epoch）；
   - 直接复用已落盘在 `/wuji-vefps-D/wuji-il/yijie/locoman_mvp/rsi_36tasks_r1..r3/rescued_*` 中的 **103 条高质量救活轨迹**，修改 `DataLoader` 为 **50% 采样救活池 + 50% 采样基座池**（消除 `5.93%` 稀释），并引入按 6 大类（或 36 任务）路由的 **LoRA / Task Conditioned Adapter** 训练 `2,500+` 步，测试仅靠现有 103 条救活数据能从 `24.0%` 提到多少（预期可消除跷跷板遗忘并大幅释放 `Lower-Body/task6`、`Upper-Body/task4` 等已高救活率任务的潜力）。
2. **方向 2（攻克 `Long-Horizon` `0%` 死锁）—— 子阶段里程碑锁存树（Milestone Ratcheting Tree Search）**：
   - 在 `agent_guided_36tasks_runner.py` 中利用 VLM + 本体/接触特征检测子阶段里程碑（如抽屉位移/手部持物离桌面），**一旦阶段 1 达成即锁存 `Snapshot` 作为新起点**，后续分支仅搜阶段 2 → 锁存 → 阶段 3，最后将各阶段成功片段无缝拼接为完整长程成功轨迹入库。
3. **方向 3（攻克细小物体“站得对抓不住”）—— $\mathcal{T}_\perp$ 站姿流形 + 轻量腕部/夹爪相位微扰（Wrist/Hand Phase Perturbation）**：
   - 当同一锚点下肢站位已进入甜点区但连续抓空时，在保持 On-Manifold 连续性的前提下，开放双腕局部偏置与 `lhc / rhc` 夹爪提前/延后闭合时机的联合微搜。
4. **方向 4（论文架构与叙事权衡）—— 单一 36 任务巨型通才 vs 共享骨干 + 6 大类专家动作头（Shared Backbone + Category-MoE DiT）**：
   - 评估在论文主实验表中采用 **Shared VLM/Projector + 6 Category-Expert Flow Heads**（或 6 个大类通才模型）是否既能保持 36 全任务统一评测的宏大叙事，又能把整体成功率从 `24%` 稳健推上 `45%～55%+` 区间。
