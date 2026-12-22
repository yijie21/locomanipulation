# LocoMan 上的 RSI Teacher：决策与实现规格（2026-12-15）

分支 `locoman-henry`（从 main c89dea30 切出）。原 CoEvoDAgger 复现在孤儿分支 `locoman`（88029603），本页是 2026-12-15 和用户逐条问答（grilling，Q1–Q23）定下的方案。
用户 12-15 定的范围：**先只实现代码、做 smoke test，不跑整个流水线**（不下载 35 GB 数据、不训练、不跑真实内外循环）。

## 目标

让 Teacher 学会在学生 VLA（GR00T-N1.7，LocoMan checkpoint-70000）失败的地方生成正确的数据，并且这些数据能让学生变好。
Teacher 不再是原来的确定性技能库，而是 main 上的 RSI 循环：Claude 各角色改 Teacher 代码，门槛和封存集验收。

## 决策

| # | 决定 |
|---|---|
| 动作接口 | SONIC v1.1 planner + encoder，上半身用 IK（参考 main）。复用 main 运动层的九个原语接口（walk_to、turn、sidestep、posture、reach、grip、release、squeeze、hold），外加旧 Teacher 的四个原语（重采样、残差、切向引导、手部时机）作积木 |
| Q1 C | 数据分两档：先最小纠正并交还学生；做不到时在比例上限内整段接管。分开标记、分开加权 |
| Q2 A | 接管点用固定的 `select_takeover_root`，修掉“接管点落在回合末尾”的 bug |
| Q3 A | Teacher 读仿真真值，不用 SAM3 和 VLM |
| Q4 B | 试点任务 Bimanual-Coordination task1 / task2 / task6（70k：11/30、0/30、23/30） |
| Q5、Q15 A | 新分支从 main 切出；LocoMan 代码作为子包搬进来，在 main 的 bench 框架里加 locoman 适配器 |
| Q6 A、Q16 C | 学生配方用 P1-LoRA：LoRA r16 + action head，全量 base，λ 0.25，1200 步，WiSE 0.85 / 0.55 / 0.35 |
| Q7 C | 运动学计划只作意图；token 取自学生采样里最接近意图的动作块；直接编码的 token 只作兜底，单独标记并扣分。动手前先做离线可学性检查 |
| Q8 A | `humano` 用基于官方 LocoMan `SonicController` 的 shim 替代 |
| Q9 A | 本机重测 70k 作为唯一基准，结论看本机配对差值 |
| Q10 C | 两级筛选：第一级物理监测 + 进度分；第二级用共享的批处理 GR00T 服务（学生采样和风险分） |
| Q11 A | 单卡训练：ZeRO-2 + 优化器放 CPU，micro-batch 16 × 梯度累积 3 |
| Q12 | 先跑 1 个外轮试点，每轮 LLM 上限 100 USD，学生没过就停下复盘 |
| Q13 A | BC2 单独一层：放宽兜底比例上限、允许整段接管、单独报告 |
| Q14 C | 每轮只评 3 个目标任务 |
| Q17 B | 门槛：配对救回率为主；整段接管不超过救回数 30 %；兜底 token 不超过 Teacher tick 20 %（BC2 豁免）；可学性不能明显变差 |
| Q18 A | Claude 角色只看文字卡片 |
| Q19 C | 不设对照组 |
| Q20 | 每个场景 2 个种子（每任务 60 集）。学生过：BC1 + BC6 合并配对 bootstrap 95 % 区间下限 > 0，BC2 至少 6 次成功；Teacher 过：封存集救回率 BC1 + BC6 ≥ 40 %、BC2 ≥ 20 % |
| Q21 A | 最终学生和本机 70k 各跑一次保留集（BC3、BC4、BC5、LB1、PA4、UB3 各 30 集），只出报告，Retention OOD 降 10 pp 以上标警告 |
| Q22 A | 风险预测器在本机用 BC1/2/6 重新收集、重训 |
| Q23 A | RSI 从空种子开始 |

**2026-12-16 改了任务**：用户把共进化的三个任务换成 Bimanual-Coordination task1、task3、task6（bc1、bc3、bc6）。70k 在这三个任务上是 11/30、20/30、23/30，其中 BC3 的数字来自孤儿分支 `locoman` 的集群报告。上表跟着变的几条：
- Q4：BC2 换成 BC3。
- Q13：BC2 那一层没有了，兜底上限对每个任务都算（`exempt_tasks` 为空）。
- Q20：学生过线改成 BC1 + BC3 + BC6 合并的配对 bootstrap 95 % 区间下界 > 0，去掉“BC2 至少 6 次”；Teacher 过线改成封存集上三个任务合起来救回率 ≥ 40 %。
- Q21：BC3 移出保留集，保留集剩 BC4、BC5、LB1、PA4、UB3。
- Q22：风险模型的默认任务跟着 `manifest.PILOT_TASKS` 变成 BC1、BC3、BC6。

**2026-12-21 改了 Q17 B 和接管预算**：用户取消了整段接管和兜底的两个上限，并要求加大 Teacher 的预算。
- Q17 B：整段接管（B 类）占救回数的比例、兜底 token 占 Teacher tick 的比例只记数，不再设上限。配对救回率和“可学性不能明显变差”不变。`TeacherConfig` 里对应的三个字段（两个上限和豁免任务）删掉了。
- 接管预算 `max_teacher_ticks` 从 600 tick 改成 2000 tick（40 s），比三个任务的一局（1000、1950、850 tick）都长。2000 是实现时选的数，用户没有指定。
- 原因：严格判定（2026-12-20）下，手写的 BC1 流程救回 12 局，其中 11 局是 B 类，Teacher 段 603–806 tick，兜底都占 100 %；按原来的门槛这 12 局全都不算数。

**2026-12-21 加了第十个原语 `arms_home`**：上面“动作接口”一行和“代码位置”里说的九个原语，现在是十个。
- `arms_home()` 把腰和双臂按关节轨迹放回站立姿势并张开手，不做 IK。它是给学生留下的抬着的手臂用的：带手掌朝向的 `reach` 从折起的手臂出发会靠上身前倾去够。
- BC1 的 20 个严格接管点上，手写流程从救回 12 个变成 15 个；双臂前伸的 11 个点从 3 个变成 6 个，双臂下垂的 9 个点不变。
- 限制和逐局结果在 `docs/locoman.md` 3.5 节“第十个原子技能”。

**2026-12-21 接着做了两件事**（都在 `docs/locoman.md` 3.5 节）：
- 带手掌朝向的 `reach` 从折肘姿势起步时，IK 锚定在站立手臂上。离线看，解和从下垂双臂出发的几乎一样；真实场景里上身前倾中位从 25° 降到 14°，伸手误差从 6.6 cm 降到 5.2 cm，救回数没有变多（3/11，原来 4/11）。`arms_home` 仍是首选。
- 省时钟：`reach` 的稳定时间默认从 1.2 s 改成 0.5 s（三次伸手各少 35 tick），`reach` 加了 `settle` 参数；放下时设 0 再少约 30 tick，9 个点全部救回。抬起时设 0 会让抱着箱子走卡住，两个走路的小改动只省约 2 %，都没有采用。走路慢受规划器限制，没有找到有效的改法。

**2026-12-21 走路的侧向余差**（用户选的做法：不加新的原语；`docs/locoman.md` 3.5 节“走路的余差”）：
- 量过：136 次录下的走路里，侧向余差超过 8 cm 的有 33 次；抱着箱子走的 18 次里有 17 次箱子仍然放好。规划器里没有侧向小步：慢速规划和指定目标输入，跟踪器都不执行。
- 改了：`walk_to` 的结果分开报 `ahead_err_m` 和 `side_err_m`；原地踏步 2 s 的走路提前结束，结果里标 `stalled`；规则说明写明 12 cm 以内的侧向余差不要重走。
- 结果：BC1 的 20 个点上规则一次都没触发，救回 14 个（改前 15 个，差的那个点是重跑的波动）。典型的来回挪没有变快。迈步的原语没有做。

**2026-12-22 内环的速度和时钟上限**（`docs/locoman.md` 3.1 节和 3.10 第 3 步）：
- 起因：2026-12-21 严格判定下的内环一轮用了 7 小时 40 分，撞上 6 小时的时钟上限停下，没有包被接受。仿真一次只跑一个回合；Teacher 每次决策要的 8 个样本，服务把整个模型跑了 8 遍。
- 改了（用户选的做法）：同一份观测只跑一遍骨干，动作头按噪声各跑一遍。样本逐位相同；一次决策从 0.56 秒降到 0.24 秒，一局 BC3 整段接管从 145 秒降到 78 秒。
- 改了：`scripts/locoman/3_loop.sh` 把时钟上限传进单元，默认 48 小时（用户定的数）；新建的沙盒里等锁上限是 6 小时。
- 改了（用户随后要求）：Q7 C 每次决策的样本数从 8 改成 4。一次决策 0.24 秒降到 0.13 秒，那一局 BC3 降到 56 秒。这 4 个样本是原来 8 个里的前 4 个；候选少了一半，采样被采用的机会变小（目前真实回合里一次都没被采用过）。
- 没做：动作头按批算（更快，但样本会有小的数值差）、用手写的 BC1 流程当起点（改 Q23，用户还没定）。

默认做法（用户可改）：encoder 用 LocoMan 的 `Sonic11PlannerEncoder`；planner 每 25 tick 重规划，上下文用最近 4 帧真实状态（旧做法每 10 tick 从静止上下文起步，替身上 5 s 只走 0.08 m）；交接处 token 平滑过渡；数据权重纠正 2.0、交还 1.5、学生 1.0、整段接管 1.0、兜底 token 0.5；失败池只从 `train_raw` 场景抽，评测只用 `eval_official`；env 保留旧版 Dex3 闭合姿态（和 70k 的评测一致，官方 eval 的闭合角不同）。

## 本机事实

- 一张 RTX 5090 32 GB，243 GB 空闲磁盘。SONIC 的 encoder、decoder、planner、`policy_parameters.hpp` 都在 `third_party/GR00T-WholeBodyControl/gear_sonic_deploy/`（哈希和 LocoMan HF 一致）。
- 官方 LocoMan 仓库（1ccfdde，无 LICENSE 文件）放在 `third_party/LocoMan`，只在运行时导入，不拷进本仓库。
- 冒烟解释器：`third_party/SIMPLE/.venv`（py3.10、mujoco 3.3.6 与集群一致、onnxruntime、torch 2.7）。`make test` 用的 `.venv_sim` 没有 onnxruntime，依赖 ONNX 的测试在那里跳过。
- 没有 LocoMan 场景和 checkpoint 时，用 `g1_29dof_with_hand.xml`（43 自由度，Dex3）搭的替身场景跑通链路。

## 代码布局与接口

运行时 `src/locomani/locoman/`：

| 模块 | 内容 |
|---|---|
| `config.py` | `LocomanConfig`（冻结 dataclass，`config_base` 读写）：`data_root`、`official_root`、`sonic_dir`、`parameters_hpp`、`planner_onnx`、`checkpoint`、`mjb_cache`、`onnx_threads`、`egl_device`；相对路径相对仓库根 |
| `g1.py` | G1 关节索引、Dex3 闭合、相机常量、四元数工具；SONIC 参数由官方 `load_parameters` 读 hpp |
| `sonic.py` | `humano` shim：`RobotState`、`MotorCommand`、`SonicController`（`reset`、`log_state_only`、`step`、`get_state` / `set_state`） |
| `planner.py` | `PlannedMotion`（含 `from_mujoco`）、`PlannerEncoder`（`plan_locomotion`、`make_static_stand_plan`、`set_plan`、`encode_step`、纯函数 `encode_window`）；默认行为和旧版逐位一致 |
| `env.py`、`stub_scene.py` | `LocomanEnv`：旧 `LocoMan36TasksEnv` 的接口加 `truth()`；`split="stub"` 用替身场景 |
| `judge.py` | `OfficialJudge`（官方 eval 包，懒导入）、`StubJudge` |
| `snapshot.py`、`monitor.py` | 旧 `det_snapshot`、`physical_monitor` |
| `policy.py` | `Policy` 协议（`chunk`、`chunk_batch`、`features`）、`FakePolicy`、`Gr00tPolicy`、批处理 `PolicyServer` / `PolicyClient` |
| `rollout.py`、`manifest.py` | 学生回合 `run_student`；任务表、试点和保留集、场景与种子 |
| 学生侧 | `risk.py`、`collect.py`、`train_risk.py`、`dataset.py`、`lora.py`、`train.py`、`evaluate.py`、`learnability.py` |

Teacher `src/locomani/locoman/teacher/`：`motor.py`（九个原语跑在 SONIC 上）、`intent.py`（Q7 C 的选块和兜底账）、`blocks.py`（四个旧原语）、`handback.py`（接管、交还、分档、行记录）、`screen.py`（两级筛选）、`gate.py`（Q17 B）。

RSI 适配器 `src/locomani/bench/locoman/`（照 humanoidarena 的结构）：id 是 `<task>/<P|A|S>/<n>`，映射到 `train_raw` 场景和策略种子，`eval_official` 在每一层都拒绝；空种子包立刻交还；`scripts/rsi/backend_bench.py` 的 `ADAPTERS` 加 `locoman`。

## 冒烟测试范围

替身场景上：SONIC shim 站稳、学生假策略回合、快照恢复后状态哈希一致、planner 走路、IK 伸手、意图选块和兜底账、一次接管加交还的行记录、适配器 `run` 跑两个 id。不碰真实 LocoMan 场景、GR00T 权重和训练。

## 状态

2026-12-15：代码写完，按用户要求只做了冒烟，没跑整条流水线。命令和已知问题见 [runbook](../locoman.md)。

验证过的：
- 全部 `tests/test_locoman_*.py` 都通过：`.venv_sim` 和 SIMPLE 环境各跑一遍，`.venv_sim` 里跳过依赖 ONNX 的测试。改到的循环测试（verdict、no_regress、backend_bench、bench_options、family_keep）也通过。prompts 和 gate_seed 里失败的几项，都是因为别的族固定的 worktree `/workspace/code/locomanipulation-bench-loop2` 在这台机器上不存在；`locoman_bc` 的每一项都过了。
- 替身场景冒烟：运行时四项全过（约 13 s），Teacher 四项全过（约 78 s）。
- 适配器的 `pools`、`run`、`harvest` 三个命令都跑通了。用空种子包时，每局都是 no_rescue。换一份手写的抬盒子包，P/0 被整段接管救回（tier B，第 612 tick 成功），`harvest` 重放出 612 帧的视频和 pkl，`dataset.py` 能读。
- `serve` 用 fake 策略起服务，客户端拿到的 `identity` 和 chunk 都对。
- 训练只跑过 `--dry-run`，批大小算出来是 16 × 3 × 1 = 48。

没跑过的：真实 LocoMan 场景、GR00T 推理、官方判分器、`loop.py` 在 `locoman_bc` 上的任何一次迭代（`--stub` 也没有）、训练、评测。

下一步要用户定：
- 下载数据和 checkpoint，建 GR00T 环境（runbook 1.3、1.5）；
- 跑一轮试点（runbook 第 3 节，LLM 花费上限 100 USD）；
- 风险模型要不要接进适配器（现在失败池和采数都传 `risk=None`）；
- 救回判定的漏洞要不要先补：技能包随便动一下就交还，学生碰巧成功也算救回。
