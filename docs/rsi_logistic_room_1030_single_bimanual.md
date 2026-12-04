# 场景 RSI 在物流间 1030：人工挑选的单手 / 双手测试场景

[物流间 1030](rsi_logistic_room_1030.md)那条线的两个固定场景。物体不随机抽，而是由用户在网页上挑选；挑好之后固定不变，专门用来测 RSI。

| 场景 | 平台上的物体 | 任务族 | 目标 |
|---|---|---|---|
| `logistics_room_gso_single` | 20 件单手物体，没有纸箱 | `gso_single_grasp`，每件一个 `pick_<键>` | `held(X)` + `lifted(X, 0.20, 60)` |
| `logistics_room_gso_bimanual` | 7 件双手物体加纸箱（纸箱 0.3 kg） | `gso_bimanual_lift`，每件一个 `lift_<键>`，纸箱也有一个 | 同上，用双手 |

- **判定**：两个场景一样，都在每局最后 5 秒内每 0.1 s 检查一次，每次都要成立（`hold_s` 2 / `judge_s` 5）。单手也按这个判，比 `gso_grasp_s<seed>` 只在结束时看一次抬高 10 cm 更严。
- **起点技能**：主技能库（`sandbox.seed` null）。
- **每局的起点**：平台上所有物体都重新随机摆放（`shuffle_others`），目标物体中心离最近的台边不超过 0.35 m。机器人出生在能走到物体旁边的位置，离目标 0.5–4 m，朝向是正对目标再加一个 −80° 到 80° 之间均匀随机的偏角（任务族的 `"spawn": {"distance_m": [0.5, 4.0], "face_target_deg": [-80, 80]}`，用户 11-17）。同一个种子摆出来的起点总是一样，所以池里新旧技能比的是同一批起点。
- **方案文件**：`scripts/rsi/plans/gso_single_grasp.md` 和 `gso_bimanual_lift.md`，只写和 `gso_grasp.md` / `gso_bimanual.md` 不同的地方。

用户 2026-11-17 的决定：
- 旧的 `logistics_room_1030_s0..s9` 不删也不动。
- 两个新场景都建 MuJoCo 和 Unreal 版。
- 只做抓起和抱起，不做装箱；都抬高 20 cm、保持 5 秒（11-18 从 30 cm 降到 20 cm；第 9 节）。
- 只用训练划分里的物体，不要求放得进纸箱。
- 双手场景选 5–9 件，尽量多。
- 单手场景不放纸箱，所以能放 20 件。
- 我们做到冒烟为止；什么时候跑 RSI 内环由用户决定。
- 用户 11-18：内环有三种模式，单手单独跑、双手单独跑、两个任务族交替并共享知识和代码（第 7 节）。
- 用户 12-02：加模式 4 作基线，开跑前先选一件物体，只学、只测这一件，技能包从空的种子 `seeds/atomic` 开始（7.7，TODO 57）。
- 用户 12-02：再加模式 5 作基线，28 件物体（单手 20 件、双手 8 件）一起学、一起测，用一个技能包，从空的种子 `seeds/atomic` 开始，不带知识（7.8，TODO 58）。
- 用户 12-03：模式 3 的代码同步改成开关，默认关，两族只共享知识库；`alternate.py init` 加 `--sync` 才同步代码（7.3，TODO 60）。
- 用户 12-03：改进共享知识库的建库：只翻一局的机制以 `thin` 进库，从空包搭起来的包写成设计说明进库；修法写明阶段和原子调用，条件优先用两族都有的列；对方条目的条件在自己至少 2 局失败的诊断局上成立时，内环在 Prober 之前把它移植进自己的包试一次，记能不能迁移（第 7 节，TODO 61）。

决策记录在 TODO 40.22；11-27 从 main 分支移进内环的四条机制（哨兵漂移作废验收门调用、提示词里的池大小按真实池数、Reviewer / Manager / Composer 越界先重跑一次、停止时自动跑封存集）在 TODO 55，同日下午再移的四条（一个判定函数 + 按任务 Holm 回归只报告、程序三方合并草稿、连续无进展就停、各角色命中率漏斗）在 TODO 56；代码在分支 `henry-dev`。

**现状（2026-11-17）**

两个场景都已建好：lint 都是 0 错误、0 警告，落地测试里所有物体都放稳了（20 / 20、8 / 8）；MuJoCo 和 Unreal 的预览图各两张，两个 Unreal 关卡已建。

起点检查（第 4 节）：单手 20 个任务每个都是 20 / 20，双手 8 个任务每个 6–13 / 20。用户原本选了 8 件双手物体，结果 9 个任务里有 7 个一个起点都抽不到；按用户同意的“可以减少几个”，去掉了占地最大的布艺收纳方块（32 × 28 cm）。

可行性探针：单手场景有两件报 `beyond the hand's reach from the edge`，是塑料花盆 `gso_0233` 和木头字母积木车 `gso_0323`。这只是提示，不挡流程。

冒烟各一局（第 6 节），整条链都能跑通，目标都不成立（当时目标是 30 cm，现在是 20 cm）：单手的锤子 `pick_gso_0154` 在伸进去时被碰偏了 5 cm，马克杯 `pick_gso_0016` 抓住并抬离台面约 5 cm；双手的纸箱 `lift_nor_cal_box` 两手夹住后抬起约 14 cm，仍然不够。

这是预期的：主库单手抓取只抬 0.10 m（`pick.LIFT_M`），双手抱起只抬 0.15 m（`bimanual.LIFT_DZ_M`），都不读目标里的高度；抬到 20 cm 要靠内环来学。

耗时是 2026-11-17 在 SRA0889（一张 RTX 5090）上的实测：

| 步骤 | 耗时 |
|---|---|
| 一个场景：建场景 + 沉降 + 落地测试 + lint + 任务族 + MuJoCo 预览图 | 9–10 s |
| 起点检查（20 个 seed × 全部任务） | 几秒 |
| 一个 Unreal 关卡加一张 Unreal 预览图 | 约 1 分钟（预览图 12–16 s） |
| 冒烟一局（仿真 28–60 s） | 4–7 s |

**模式 3 冒烟（2026-11-18）**：用第 7.3 节的冒烟命令（`--stub` 角色、`--stub-knowledge`，不调用模型）连跑 3 个迭代，驱动实际运行约 22 分钟；为了测合并和冲突，先在两边现任里放了假改动。两边的内环、真实的不变差同步验收（双手 32 局、单手 80 局）、知识装入和 `KNOWLEDGE.md`、`pause` 后续跑、冲突、`status` / `publish` 都走通，修了四处 bug。做法、修复，以及一个发现但没改的建库问题（按物体特征写的条件在证据表里没有对照），见 [TODO 40.26](../TODO.md)。

## 0. 每个新终端先执行

```bash
export LOCOMANI_WORKSPACE=$HOME/workspace   # 只在没有 /workspace 的机器上（如 SRA0889）
. scripts/paths.sh
export TMPDIR=$LOCOMANI_TMP NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=2
export RSI_GPUS=0 RSI_PROCS=6 RSI_SIM_SLOTS=6
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0
PY=$VENV_SIM_PY
```

和 [1030 runbook](rsi_logistic_room_1030.md) 第 0 节一样；前提也一样（物体网格已装好，`assets/scene/logistics_room_box_v1/` 已用 `git lfs pull` 取到）。

## 1. 先重建目录

```bash
$PY scripts/gso_catalog.py
```

做什么：按人工选择 `assets/mujoco_scanned_objects/hand_choices.json` 重建 `catalog.json`。人工选择在 1030 runbook 第 1 节的 `gso_gallery.py --serve` 页上点。挑选页和建场景都只读重建后的目录。

得到什么：`counts` 是 `single 283, bimanual 108`，`by_hand` 是排除 156、放回 1、改 shape 的单手 57 / 双手 49 / none 7。仓库里的 `catalog.json` 就是这一份。

## 2. 挑物体

```bash
$PY scripts/gso_gallery.py --pick --serve      # 打开 http://127.0.0.1:8765/pick.html
```

做什么：在图库网页旁边多写一个 `pick.html`，两个标签页：
- **单手**：正好 20 件，没有纸箱。
- **双手**：5–9 件，纸箱自动加上。

每个标签页只列目录里这一种类、训练划分的物体，卡片上有图、尺寸、质量、占地和“fits carton”标签，可以搜索、按类别筛、按占地或质量排序，点卡片就选上或取消。

每点一下：
- 立即存进 `assets/mujoco_scanned_objects/scene_picks.json`（进仓库），格式是 `{"scenes": {"single" | "bimanual": {"seed", "objects": [模型名]}}}`。
- 服务端按建场景的规则试摆一次，右侧画出平台俯视图：绿色是离台沿 0.35 m 的可达带，棕色是纸箱，物体画成包围盒并标序号。摆不下就写出是哪几件没位置。

页头的 seed 是摆放用的种子。图库页 `index.html` 照常可用。改了代码要重启服务（Ctrl-C 再起）。

试摆只看能不能放下；抱取要的两手通道和每局重摆其余物体，要等第 4 节的起点检查。

## 3. 建场景、出预览图

```bash
$PY scripts/gso_preview.py --picks single bimanual
```

做什么：对两个场景各走一遍 `prepare_logistics_scene.py <目录> --robot mars --rsi --picks single|bimanual`，然后沉降、落地测试、lint（必须 0 错误）、`gso_family.py` 写任务族，最后渲染一张 MuJoCo 预览图（左边俯视，右边房间视角，下方列出物体）。

摆放规则：
- 按文件里的 seed 摆放（`--place-seed N` 可以换），每件物体都在可达带上。
- 双手场景的纸箱在抱取带上：离台沿 0.18–0.31 m，长边沿台沿。单手场景把纸箱刚体删掉（场景文件 `gso.carton` 为 false）。
- 一种摆法放不下就依次试 `[seed, 1]`、`[seed, 2]` …，最多 20 次，用到第几次记在 `gso.place_attempt`。都不行就报出物体名退出，回第 2 节换掉物体。

已经存在的场景目录原样复用，要重建就先删掉它。`index.json` 会保留 1030 各实例的条目。

得到什么：
- 场景目录 `outputs/scene_discovery/logistics_room_gso_single/` 和 `logistics_room_gso_bimanual/`。
- 预览图 `outputs/gso_preview/logistics_room_gso_*.png`。
- 任务族文件 `scripts/rsi/families/gso_single_grasp.json` + `gso_single_grasp_tasks.jsonl`，`gso_bimanual_lift.json` + `gso_bimanual_lift_tasks.jsonl`。
- 两个场景都注册在 `configs/scenes.yaml`，所以 `bash scripts/build_scene.sh logistics_room_gso_single` 跑的也是同一条 build 命令。

## 4. 起点检查与可行性探针

```bash
PYTHONPATH=src $PY scripts/gso_start_check.py scripts/rsi/families/gso_bimanual_lift.json --out outputs/gso_preview/starts_gso_bimanual_lift.json
PYTHONPATH=src $PY scripts/gso_start_check.py scripts/rsi/families/gso_single_grasp.json --out outputs/gso_preview/starts_gso_single_grasp.json
$PY scripts/scene_feasibility.py --scene outputs/scene_discovery/logistics_room_gso_single/scene_meta.json --tasks scripts/rsi/families/gso_single_grasp_tasks.jsonl --out outputs/gso_preview/feasibility_single.json
```

做什么：
- **起点检查**：每个任务用 20 个 seed 按池的方式抽起点，条件是目标在可达带上、被抱的物体两侧和前面各留 0.18 m、其余物体重新随机摆放。每个任务打印抽到几个起点；有任务一个都抽不到，就退出码 1 并写出原因。只用 CPU。
- **可行性探针**：和 1030 runbook 第 4 节一样，只作参考，不挡流程。

一个起点都抽不到的任务，回第 2 节去掉占地大的物体，再删掉场景目录重建。11-17 的双手场景就是这样从 8 件减到 7 件的。

得到什么：终端最后一行 `{"family": ..., "stuck": []}`，以及 `--out` 的 JSON。

## 5. 检查代码

```bash
make test TESTS="tests/test_gso_scene_pick.py tests/test_gso_family.py tests/test_gso_catalog.py tests/test_gso_gallery.py tests/test_gso_preview.py tests/test_rsi_knowledge.py tests/test_rsi_knowledge_transfer.py tests/test_rsi_alternate.py tests/test_rsi_verdict.py tests/test_rsi_merge.py tests/test_rsi_compose_program.py tests/test_rsi_no_progress.py tests/test_rsi_hit_rate.py tests/test_gso_one.py tests/test_rsi_joint.py"; echo "exit $?"
```

做什么：
- 挑选文件的校验：种类、训练划分、数量是 20 / 5–9、不能重复。
- 试摆：固定 seed 结果一样；放不下时写出物体名；单手场景不放纸箱也能摆下 20 件。
- 挑选页的数据和保存。
- 任务族：默认抬 0.20 m、`--lift` 改高度、最后 5 s 判、主库起点、方案文件在沙盒的保留列表里。
- 知识库：共享文件的读写、按来源任务族替换、`tag`、`KNOWLEDGE.md` 的全文和标注、重建时沿用未变的机制。
- 跨族知识（TODO 61）：只翻一局的 `thin` 条目、修法的阶段和原子调用的检查与清理、两族共有的列、设计说明从哪次验收门来和怎样渲染、`not_transferable` 只对接收方、迁移测试的挑选 / 判决 / 账本行和它给条目记的有用。
- 交替驱动：三方合并和冲突、参数覆盖值写进常数、轮流和续跑、一方停下、异常阻塞、同步被拒、结束后的封存集阶段和补跑；`gate.py` 的不变差规则；`loop.py sync` 的账本行。11-27 的四条（TODO 56）：`verdict.py` 的四种判决和按任务 Holm 报告、`merge.py` 的三方合并和四种冲突、`compose: program` 的采用 / 合并 / 冲突 / 没有正草稿、连续无进展停的计数和设置来源、命中率漏斗的计数和两处 status 行。
- 联合任务族（模式 5，7.8）：两个部分的任务和池、每部分用自己的种子抽池、补抽在各自的种子区间里接着抽、批次按部分先后跑、每个场景建一个世界、沙盒链接两个场景并藏起两部分的种子、报告的小计行。
- 目录、图库和预览的原有测试。

约 1 分钟。

得到什么：退出码 0。

## 6. 冒烟一局（不是 RSI）

```bash
$PY scripts/gso_pack_check.py --family gso_single_grasp --task pick_gso_0016
$PY scripts/gso_pack_check.py --family gso_bimanual_lift      # 第一个任务：纸箱
```

做什么：和 1030 runbook 第 5a 节一样：按任务族建世界，按池的方式抽一个起点（抽不到的 seed 跳过，最多 `--tries` 个），跑 `src/` 里主库 `plan_for(task)` 的计划，按最后 5 s 判定。不进沙盒、不建池、不过 gate。

得到什么：`outputs/gso_pack_check/<族>/<任务>_s<seed>.json` 和 `.npz`。11-17 的结果见本页开头：链能跑通，抬高不够。

## 7. 跑内环：五种模式

用户 11-18 定的三种模式，加 12-02 的两种基线（模式 4、5）：

| 模式 | 做什么 | 知识 | 代码 |
|---|---|---|---|
| 1 | 单手 `gso_single_grasp` 单独跑 | 开跑前不带任何知识；跑完建库 | 各自的沙盒 |
| 2 | 双手 `gso_bimanual_lift` 单独跑 | 同上 | 同上 |
| 3 | 两个任务族交替，一个迭代 = 单手一轮加双手一轮 | 一个共享文件，两边都写、都整个读 | 各自的沙盒（12-03 起默认）；`init --sync` 时一个技能包，每半轮合并给对方 |
| 4 | 先选一件物体，只有这一个任务的任务族 `gso_one_<键>` 单独跑（7.7） | 开跑前不带任何知识；跑完不建库 | 自己的沙盒，技能包从空的 `seeds/atomic` 开始 |
| 5 | 28 件一起跑：任务族 `gso_joint` 由单手、双手两部分组成，每批先跑单手 20 件、再跑双手 8 件，合成一份诊断（7.8） | 同模式 4 | 一个沙盒、一个技能包，从空的 `seeds/atomic` 开始 |

知识库（规则 39）的条目都在一个文件 `knowledge.jsonl` 里，每条带 `tag`：`single`（单手抓起）或 `bimanual`（双手抱起）。内环每一轮在 Reviewer 之前把整个库写成 `KNOWLEDGE.md`，每条下面标出它的条件在现任的哪些诊断局上成立（只标注，不过滤），Reviewer 和 Engineer 整个读。技能代码不能读知识库。

条目有状态（用户 11-18）：Reviewer 的假设每在 `knowledge_refs` 里引用一条条目，就记一次使用，连同这个假设的结局记进 `usage.jsonl`。结局分三种：有用（Prober 判为有效，或它的代码过了验收门；Composer 合并的候选被接受时，记给它在 `merged` 里列出的那几个草稿的假设，标为合并；没有这份名单的旧账本，记给这一轮所有草稿）、无效（Prober 判为无效）、不确定（其余）。至少有用 1 次、且有用不少于无效的是 `tested`；无效至少 2 次、且多于有用的是 `doubtful`；其余是 `candidate`。条件只在本方现任已经做成的局上成立的，对本方是 `resolved`。`KNOWLEDGE.md` 每节先列 `tested`、再列 `candidate`（全文），`doubtful` 和 `resolved` 每条一行。建库（`knowledge.py build`）时顺便重算引用记录，只想更新引用记录用 `knowledge.py usage <沙盒> <任务族>`；都不调用模型。

12-03 起（用户 /grill-me Q1–Q23，规则 42，TODO 61）建库和用库多了四样：
- **thin 条目**：一个机制只翻了一局、而且是修好的，以前不进库，现在以 `generality: thin` 进库：条件只要在这一局上成立，不做分离检验。`KNOWLEDGE.md` 标 `thin: 1 flipped round`，排在同一状态的其他条目之后。
- **阶段和原子调用**：修法写明改哪个阶段（`stance`、`walk`、`pregrasp`、`entry`、`grip`、`lift`、`hold_still`、`recover`，第一个是改动所在）和哪些原子调用（`walk_to`、`turn`、`sidestep`、`posture`、`reach`、`grip`、`release`、`squeeze`、`hold`），正文不写文件名和函数名，因为对方的包是另一套代码。写错了重试一次，第二次仍错就清理后保留，建库日志记警告。模式 3 里条件优先用两族的诊断局都有的列（对方的局上至少 10 % 有值）：建库上下文的 `columns.txt` 给每列标 `both` 或 `own`，只本方有的子句放进 `condition.own_only` 并说明理由，缺理由只警告。
- **设计说明**：现任在验收池上一局都没赢、而自己的验收门接受了一个候选时，建库为这次接受多写一条 `kind: design` 的说明（`<任务族>/design_iNN`，提示词 `prompts/designer.md`）：包怎样把任务变成动作，有哪些路线，每条路线按什么选、经过哪些阶段和调用、做哪些检查、在验收池上的结果。它没有条件，不标命中，不判 `resolved`，不做迁移测试；`KNOWLEDGE.md` 每节最先列出。
- **迁移测试**：模式 3 里每一轮在 Prober 之前，内环最多挑一条对方的条目来试：不是设计说明，状态是 `candidate` 或 `tested`，条件在本方现任至少 2 局失败的诊断局上成立，这一轮没有假设引用它，而且这段文字（指纹）在本方还没试过；挑失败局最多的。Porter（`prompts/porter.md`）只凭条目的文字，把这一个修法写进现任技能包的副本，审计同 Engineer；副本先跑包内测试，再在条件成立的局上跑（失败局在前，最多 40 局）。修好的多于弄坏的判 `transfers`，给条目记一次有用；Engineer 从现任起步（Manager 没指定起点）时，它还作为一份额外的草稿交给合成。否则判 `not_transferable`：只对本方、只对这段文字，`KNOWLEDGE.md` 里每条一行。写不出、载不进或测试不过记 `port_failed`，不算证据。记录在账本的 `port` / `port_draft` 行和 `loop/<NN>/port.json`。

条目格式改了（`knowledge.py` 的格式号进了证据键），所以 12-03 之后第一次建库会把每个机制重写一遍，不沿用旧结果。

沙盒只导出已提交的代码，开跑前先确认要用的东西都已提交：

```bash
git status --short scripts/rsi/   # 应为空
```

**7.1 模式 1：单手单独跑**

```bash
S1=$LOCOMANI_WORKSPACE/code/rsi-scene/gso-single-a
python3 scripts/rsi/sandbox.py $S1 gso_single_grasp --fresh
cd $S1 && CUDA_VISIBLE_DEVICES=0 nohup setsid $PY scripts/rsi/loop.py run gso_single_grasp > loop.log 2>&1 &
cd -
cd $S1 && $PY scripts/rsi/loop.py status gso_single_grasp; cd -      # 看进度
```

做什么：和 1030 runbook 第 5 节一样：建沙盒、抽池，然后在后台跑内环，直到满足终止条件。`--fresh` 让沙盒既不带知识库也不带经验库，这次运行不继承任何以前的知识。
- **池**：按任务数分配（用户 11-18），默认每个任务诊断 3 局、验收 10 局、封存 10 局（用户 11-24；之前是 3 / 4 / 5）：单手 20 个任务是 60 / 200 / 200 局，双手 8 个任务是 24 / 80 / 80 局。诊断池只喂 Reviewer 看失败局，补抽会把失败局补到 15 局，所以保持小；验收池决定验收门的判决，32 局的池里两三局接触随机翻转就能左右结果，放大到 200 / 80 局；封存集只在结束后跑一次，决定报告区间的宽度。验收池至少比验收门第一阶段（`gate.py` 的 `STAGE1`，30 局）多 1 局。局数记在任务族文件的 `pool_per_task` 和各池的 `n` 里，建沙盒、内环和封存集都从这里读（角色提示词里的池大小和每任务局数则从沙盒里实际抽到的池数出来，11-27 起；以前读这里的 `n`）；要改就用 `PYTHONPATH=src $PY scripts/rsi/gso_family.py outputs/scene_discovery/logistics_room_gso_single --per-task diag=3 accept=10 sealed=10` 重写任务族（可以只给其中几项），提交后再建沙盒。池种子：单手 9000000 / 9100000 / 9200000，双手 9500000 / 9600000 / 9700000。
- **终止条件**（模式 1 / 2 的内环）：验收池上赢到 95 %、跑满 20 小时、做满 5 轮或验收门调用满 12 次，先满足哪条就停，正常停下后自动跑封存集（7.4）；连续 2 轮没有候选过验收门第一阶段也正常停（族文件 `stop_no_progress: 2`，命令行 `--stop-no-progress` 优先，0 关；作废的轮不计，11-27）；连续两次验收门调用因哨兵局对不上现任记录而作废时异常停（退出码 3，第 10 节）；模式 3 由 `alternate.py` 的 `--max-hours`（默认 20 小时）统一计时，见 7.3（用户 11-24；之前是 80 % 和 5 小时。同一天物流间的其他任务族也改成了同样的池局数和终止条件，见 `docs/rsi_logistic_room_1030.md` 第 4 节）。只想先试一轮，加 `--max-iters 1`。
- **合成候选（11-27 起）**：两族文件写了 `compose: program`：三份草稿里多赢多于少赢的（诊断池上修好的起点多于弄坏的）先由程序三方合并进现任（`merge.py`，`git merge-file`，参数覆盖按键合并），只有一份就直接采用，合并干净就直接送验收门、不调 Composer（账本 `compose` 行 `by: program`、`mode: adopt | merge`，`composer.json` 记 `by: program`，费用 0）；同一处都改、同一参数两个值、都新增同一文件、一方删一方改这些冲突，或没有正草稿时，才调 Composer（上下文带 `compose_mode` 和冲突位置，工作副本是现任代码）。`--compose llm` 回到每轮都调 Composer（其他任务族的默认）。gso-alt-seed 的 9 轮按记录重放：5 轮不必调 Composer（省约 10 USD、23 分钟），4 轮冲突；程序合并出的包和 Composer 的不同，过不过验收门要真跑才知道（TODO 56.2）。
- **起点（11-24 起）**：主库的技能包就是 gso-alt-a 写回的最终现任（7.5），验收池上单手 70/80、双手 28/32（87.5 %），这也是把停止线从 80 % 提到 95 % 的原因：新的验收池是 200 / 80 局，95 % 就是单手赢 190 局、双手赢 76 局，第一次验收门不会直接停下。模式 2 同样。
- 11-24 从 fdf6d850 各建一个 `--fresh` 沙盒跑过一轮桩迭代（`--stub --max-iters 1`，角色不调用模型，池和验收门真实）：两边都走完 diag_pool → review → probe → manager → engineer → compose → gate → pause，诊断池单手 45/60、双手 19/24；沙盒内的技能包测试通过。11-24 晚（3390cc92，池 3 / 10 / 10、停止线 95 %）再冒烟：模式 3 一个桩迭代（7.3 的命令），单手诊断池 60 局全跑（现任 45/60，补抽后摘要 45/60），双手 24 局全跑（补抽把 8 局通过的换成 8 局失败的新起点，摘要 13/24，原池 21/24），验收池抽到 200 / 80 局，两次同步都是 `the merge changes nothing`，日志无报错；同一沙盒里把双手现任在同一诊断池上再跑一遍，24 局逐局结果一致。模式 1 用 `gso_all_s0` 跑一个桩迭代，63 局全跑（现任 22/63），链路走完。注意第 0 节的 `RSI_GPUS=0` 不设时，内环默认把仿真分片轮流派到 GPU 0 和 1，本机设备 1 是核显，派过去的分片找不到 CUDA，直接退出，诊断池只跑了一部分（单手 33/60、双手 8/24、gso_all 37/63 局），账本里没有任何报错；摘要里的 `N/24` 是补抽之后的数，不是成功率。
- 场景目录必须在本机 `outputs/scene_discovery/` 下（第 3 节）。规则第 30 条照旧：技能代码里不能出现物体名字。

得到什么：账本 `$S1/outputs/scene_rsi_20261016/gso_single_grasp/loop/ledger.jsonl`，`stop` 行写着停下的原因；正常停下时它后面还有一行 `sealed`（封存集的退出码、最终版本 `final`、`ok` / `n`、`missing`），输出在 `loop/sealed.log`。`gate` 行的 `result.per_task`（第一阶段在 `stage1.per_task`）是按任务的回归检验：每件物体上候选赢 / 输的局数、候选更差的单侧符号检验 p、跨任务 Holm 校正后的 `p_holm`，`regress` 为真表示显著更差——只报告，不是拒绝理由（11-27；每任务 10 局时要一个任务 9 输 0 赢才会被标）。`loop/hit_rate.json` 每轮更新各角色的命中率漏斗（Reviewer 假设探后多修 / 多坏、Engineer 草稿筛后多修、Composer 决定由程序还是模型做、验收门过第一阶段 / 接受的次数），`status` 最后一行是同样内容。

跑完记录知识；封存集在内环正常停下时已自动跑过（上一段的 `sealed` 行，11-27 起），第三条只在没有这一行（异常停、pause 后续跑）或 `missing` 非空时补跑：

```bash
PYTHONPATH=src $PY scripts/rsi/knowledge.py build $S1 gso_single_grasp
git -C scripts/rsi add knowledge && git commit -m "knowledge: gso_single_grasp entries"
cd $S1 && $PY scripts/rsi/sealed.py gso_single_grasp; cd -
```

做什么：
- `build` 从账本和场景图记录（`.past.jsonl`）里抽出机制，每个机制用一次模型调用写条件、失败特征和修法，再按每件物体上的证据定 `generality`：`multi_object`（多个物体上成立、没弄坏任何物体）、`single_object`（只有一个物体的证据）、`contested`（有物体净负）或 `thin`（只翻一局，修好的）。条目写进主仓库 `scripts/rsi/` 下 `knowledge/knowledge.jsonl`，替换这个任务族以前的条目，别的任务族的条目保留；`tag` 按任务的物体自动判成 `single`。
- 同一个机制的证据没变时，重建直接沿用上次的结果，不再调用模型。约每个机制 1 USD，共 10–15 分钟。建库日志在 `knowledge/build/gso_single_grasp.md`。
- 第二条把条目提交，以后的沙盒才能导出它们。
- 第三条在封存集（单手 200 局）上跑种子和最终现任（加 `--all` 补中间每一版，已写的局会跳过；自动跑的那次就是 `--all`）。后台跑法、每一轮的版本和视频见第 7.4 节。

**7.2 模式 2：双手单独跑**

把 7.1 里的 `gso_single_grasp` 都换成 `gso_bimanual_lift`，沙盒目录换成 `gso-bimanual-a`。`tag` 自动判成 `bimanual`。

**7.3 模式 3：单手和双手交替**

先冒烟一个迭代（可选，不调用模型，但要占一张 GPU）：

```bash
R0=$LOCOMANI_WORKSPACE/code/rsi-scene/gso-alt-smoke
python3 scripts/rsi/alternate.py init $R0 gso_single_grasp gso_bimanual_lift
CUDA_VISIBLE_DEVICES=0 $PY scripts/rsi/alternate.py run $R0 --iters 1 --loop-args "--stub" --stub-knowledge > $R0/run.log 2>&1
$PY scripts/rsi/alternate.py status $R0      # blocked: no；最后一条事件 "why": "1 iterations done"
rm -rf $R0
```

做什么：用桩跑一个完整的迭代，角色和建库都不调用模型；诊断池和 Prober 仍是真实仿真，约 5–10 分钟，只查整条链走不走得通。上面的 `init` 没加 `--sync`，没有同步这一步（12-03 起的默认）；要冒烟同步，`init` 加 `--sync`：同步验收也是真实仿真，桩的候选不过验收门，两边现任不变，所以两次同步都是 `the merge changes nothing`。冒烟目录用完就删。桩的验收门行是 `void`，不算进展，所以 `--iters` 给 2 以上时两族都会在第 3 个迭代开头以 `no progress: iterations 0, 1 had no candidate past stage 1 (2 in a row)` 停下（7.1 的 `stop_no_progress`），运行随之结束，封存集按 `--stub` 跳过（`alternate.json` 事件 `sealed` `skipped: stub`，`end` 的 `why` 是 `both families have stopped: …`）。11-27 从 e98dd148 这样跑过（`--iters 3`，那时还没有开关，都同步）：13 分钟，两个迭代走完、第 3 个迭代两族各一行 `stop`，5 次同步都是 `the merge changes nothing`；桩草稿没有正翻转，`compose` 行都是 `mode: none_positive` 交给（桩）Composer；`status` 每族一行 `hit rate:`（Reviewer 2 探过、Engineer 6 份、Composer adopt 2、验收门 0/0）；日志无报错。

冒烟迁移测试（TODO 61）：新运行的共享库是空的，没有对方的条目，就没有 `port` 这一步。要冒烟它，在 `init` 之后、`run` 之前把一份旧运行的库复制进来，例如 `cp $LOCOMANI_WORKSPACE/code/rsi-scene/gso-alt-atomic-20261202/knowledge/knowledge.jsonl $R0/knowledge/`。桩 Porter 只在现任代码末尾加一行注释，所以结论总是 `not_transferable`（修好 0、弄坏 0）。桩建库得到 0 条，会替换掉这一族复制进来的条目，所以只有单手（先跑的一方）有迁移测试：双手开跑时库里已经没有单手的条目了。12-03 从工作区的改动（临时提交对象，`init --ref`）这样跑过一个迭代：约 10 分钟；单手移植了双手的 `i02_i02_pregrasp_clips_rim`，它的条件在 15 局失败的诊断局上成立，15 局重跑都没变，判 `not_transferable`。账本有 `port` 行，`loop/iter_00/` 下有 `port.json`、`code_port.patch`、`porter_prompt.md`，`usage.jsonl` 有一行 `kind: port`；Manager 的上下文里有 `port`；两份报告分别有 Table 6 的一行和 Table 3 的 Porter 一行（0.7 分钟）；沙盒的技能包测试后恢复成现任；日志无报错。

正式运行：

```bash
R=$LOCOMANI_WORKSPACE/code/rsi-scene/gso-alt-a
python3 scripts/rsi/alternate.py init $R gso_single_grasp gso_bimanual_lift
CUDA_VISIBLE_DEVICES=0 nohup setsid $PY scripts/rsi/alternate.py run $R --iters 5 --max-hours 20 > $R/run.log 2>&1 &
$PY scripts/rsi/alternate.py status $R                                  # 看进度
```

代码同步（用户 12-03，TODO 60）：默认不同步，两族只共享知识库，两个技能包各写各的；要同步就在 `init` 加 `--sync`（下面第 3 步）。选择记在 `alternate.json` 的 `sync`，之后的 `run` 续跑不用再给，`status` 第一行写 `code sync on` 或 `off`。12-03 以前建的运行没有这一项，照旧同步。为什么默认关：gso-alt-seed 和 gso-alt-atomic-20261202 两次运行共 20 次同步，只接受 2 次，都没有改变任何一局（0 → 0 / 80、164 → 164 / 200），每次同步验收约 6–7 分钟；跨族的收益都来自知识条目（gso-alt-seed 双手 74 → 78 引用了单手的条目）；gso-alt-atomic-20261202 里两边各写了一份同样的截面几何，第 3–5 轮的 6 次同步都在 `grasp_common.py` 冲突（DECISIONS 2026-12-03）。

从种子重新开始（用户 11-24，“从零开始重新跑 RSI，不用之前 RSI 学到的技能”）：`init` 加 `--seed scripts/rsi/seeds/gso_picked_start`，其余命令不变。这个目录就是 gso-alt-a 开跑时的技能包（11-19 的主库，提交 04f5b4c6，写回之前；封存集上种子 0/200 的前身 0/100、双手 0/40），两个沙盒的技能包都换成它，沙盒里任务族文件的 `sandbox.seed` 记下来源，`alternate.json` 的 `seed` 也记着；共享知识库本来就是空的。种子包里没有 `grasp_common.py`，提示词里关于它的那句会自动省去（`loop.py` 的 `shared_skills_note`）。模式 1 / 2 对应的是 `sandbox.py $S <任务族> --fresh --seed scripts/rsi/seeds/gso_picked_start`。不加 `--seed` 就从主库现状开始（下一条）。11-24 晚从种子冒烟一个桩迭代（1d0a65a5）：两个沙盒和合并底本都等于种子目录，种子包自己的 29 个测试在沙盒里通过，诊断池单手 60 局、双手 24 局全跑，种子全失败（0/60、0/24，和 gso-alt-a 封存集上的种子 0/100、0/40 一致），链路走完，提示词里没有 grasp_common。

```bash
R=$LOCOMANI_WORKSPACE/code/rsi-scene/gso-alt-seed
python3 scripts/rsi/alternate.py init $R gso_single_grasp gso_bimanual_lift --seed scripts/rsi/seeds/gso_picked_start
CUDA_VISIBLE_DEVICES=0 nohup setsid $PY scripts/rsi/alternate.py run $R --iters 5 --max-hours 20 > $R/run.log 2>&1 &
```

做什么：
- **先看停止线**：11-24 起主库的技能包就是上次的最终现任（7.5），两边在验收池上都赢 87.5 %，所以默认 `--stop-rate` 从 0.8 提到 0.95（用户 11-24）；还用 0.8 的话第一次验收门之后两边都会停，一个迭代就结束。
- `init` 建两个 `--fresh` 沙盒 `$R/a`（单手）和 `$R/b`（双手）和一个空的共享知识目录 `$R/knowledge`。加 `--sync` 时还建合并用的共同祖先 `$R/sync/base`，并在两个沙盒的任务族文件里写上 `shares_skills_with`，Reviewer 和 Engineer 的提示会说明技能包和另一个任务族共用：`pick.py` 归单手，`bimanual.py` 归双手，共用的模块改了会影响对方。不加时两样都没有，提示词不说技能包共用。
- `run` 先单手、后双手，轮流各做半轮，两个半轮算一个迭代。每个半轮：
  1. 把共享知识复制进这一方的沙盒并提交，跑一轮内环（`loop.py run --max-iters 1`）。
  2. 用这一方到目前为止的整本账本重建它的条目。12-03 起带上对方的沙盒（`build --other`），条件优先用两族都有的列；这一方有从一局没赢到被接受的包时多写一条设计说明（第 7 节，TODO 61）。
  3. 只在 `init --sync` 的运行里：把这一方的现任技能包（参数覆盖值写进常数）三方合并进另一方的现任。两边改了同一处时这次同步失败（规则第 28 版，11-23）：什么都不合并，共同祖先不动，冲突的文件和位置写进 `sync.jsonl`，两边的 `KNOWLEDGE.md` 都能看到，下个半轮再试；11-23 以前是静默保留接收方的版本，发送方在那一处的工作就丢了。合并结果和接收方现有代码完全一样时，按“合并没有改动”跳过，不调用验收门。合并出候选后先在接收方沙盒里跑合并后技能包自己的测试（`skills/test_*.py`，约 4 秒），失败也算同步失败，记进 `sync.jsonl`，不调用验收门；包里还没有测试时算通过（从 `seeds/atomic` 起跑、Engineer 还没写测试时，pytest 什么都没收集到，退出码 5；12-02 修，TODO 59.3）。测试时合并包临时装进接收方沙盒的技能包目录，测完放回原样，所以测试里用绝对导入（`locomani.tasks.scene.skills`）读到的也是合并后的代码（12-02 修，TODO 59；之前是从候选目录跑，绝对导入读到的是接收方自己的代码，gso-alt-seed 的 8 次同步失败就是这样来的）。然后合并结果在另一方的验收池上过“不变差”验收门（`loop.py sync`，`gate.py --non-inferior`）：少赢不超过多赢就成为另一方的新现任，否则作废。这次验收在另一方的账本里记一行 `gate`，计入它的验收门调用次数；结果也写进共享的 `sync.jsonl`，两边的 `KNOWLEDGE.md` 末尾都能看到。
- 终止条件（用户 11-18），满足任一条就停：
  1. 跑完 `--iters` 个迭代（5：单手 5 轮、双手 5 轮）。
  2. 整个运行跑满 `--max-hours` 小时（默认 20，用户 11-24 晚；之前是 15，再之前 10），算两边合计的时间：驱动实际在跑的时间累加，驱动停着的时间不算。每个阶段开始前检查，正在跑的阶段会跑完。
  3. 两边都在各自的验收池上赢到 `--stop-rate`（默认 0.95：单手 200 局赢 190 局，双手 80 局赢 76 局；11-24 前是 0.8）。只有一方赢到时，这一方停下：跳过它的半轮，也不再往它合并代码，它的条目继续给对方用；另一方接着跑。
- 两边的内环都带 `--alternating` 运行：每个任务族只按停止线或连续 2 轮无进展（`stop_no_progress`，7.1，11-27）停下，不再因为它自己的 5 小时、5 轮、12 次验收门或 Manager 决定停而停；Manager 决定停时只结束这一轮。
- 一方的内环出错（角色调用失败、审计连续两轮作废、连续两次哨兵漂移作废验收门调用、崩溃）或同步验收出错，不算跑完，整个运行停下，`run.log` 最后一行写着原因；查完再跑同一条 `run` 命令，从停下的那一步接着跑。建库得到 0 条或失败只记录，不停。
- 每个阶段做完都存一次状态（`$R/alternate.json`），中途停了再跑 `run` 会接着跑。同一个运行目录同时只能有一个驱动。跑完 `--iters` 个迭代后想多跑几个，就用更大的 `--iters` 再跑同一条 `run` 命令，从下一个迭代接着跑。要给每一次 `loop.py run` 加参数，用 `--loop-args`，例如 `--loop-args "--candidates 3"`。

得到什么：`$R/knowledge/knowledge.jsonl`（两边的条目）、`sync.jsonl`（只在 `--sync` 的运行里有：每次合并的文件、冲突、多赢 / 少赢、接受与否）、`$R/logs/`（每个半轮的内环和同步验收日志，结束后两族的封存集日志 `sealed_<a|b>_<族>.log`）；结束后 `alternate.json` 的 `sealed` 记两族封存集的结果（7.4）；每个沙盒的 `loop/hit_rate.json` 和 `alternate.py status` 里每族一行 `hit rate:` 是各角色提案的命中率漏斗（7.1，11-27）。一个迭代约 2 小时：两轮内环各约 45 分钟，两次建库各 10–15 分钟，加 `--sync` 时两次同步验收各 10–20 分钟。

跑完把知识发布到主仓库；封存集已在结束时自动跑过，再按第 7.4 节出视频：

```bash
python3 scripts/rsi/alternate.py publish $R
git -C scripts/rsi add knowledge && git commit -m "knowledge: gso single / bimanual alternating run"
```

做什么：`publish` 把运行里的条目合进主仓库的 `knowledge.jsonl`，替换这两个任务族以前的条目，别的保留；提交由你来做。两边的最终代码要不要写回主技能库（`writeback.py`），由你决定。

**7.4 跑完之后：封存集和视频**

五种模式都一样。下面按模式 3 写：`$R/a` 是单手沙盒，`$R/b` 是双手沙盒；模式 1、2、4、5 换成各自的沙盒（如 `$S1`、`$S4`、`$S5`），只跑对应的一行（模式 4 的任务族是 `gso_one_<键>`，模式 5 是 `gso_joint`，它的封存集一次跑 280 局：单手 200 局、双手 80 局，种子同模式 1 / 2）。命令都在主仓库根目录下跑，先执行第 0 节。11-27 起封存集自动跑（TODO 55.4）：模式 3 的 `alternate.py run` 在运行结束（两边都停、迭代数或时间到；blocked 不算）后按 a、b 顺序各跑一次 `sealed.py <族> --all`，`alternate.json` 的 `sealed` 和事件记下 final、ok/n、rc、missing，`alternate.py status` 的 `sealed:` 行显示；模式 1 / 2 / 4 / 5 的 `loop.py run` 正常停下时也自动跑（账本 `sealed` 行，输出在 `loop/sealed.log`；异常停、pause、`--stub`、重放、`--alternating` 不跑）。下面的手工命令只在没有 `sealed` 记录或 `missing` 非空时补跑，已经跑完的版本会跳过。11-27 之前结束的运行（gso-alt-seed，封存集 11-25 已手工跑过）再执行一次同样的 `alternate.py run` 命令，会把结果记进 `alternate.json`（已写的局跳过），不会再跑迭代。

```bash
R=$LOCOMANI_WORKSPACE/code/rsi-scene/gso-alt-a
H=outputs/scene_rsi_20261016_hidden
(cd $R/a && nohup setsid $PY scripts/rsi/sealed.py gso_single_grasp --all > sealed.log 2>&1 &)
(cd $R/b && nohup setsid $PY scripts/rsi/sealed.py gso_bimanual_lift --all > sealed.log 2>&1 &)
tail -n 4 $R/a/sealed.log $R/b/sealed.log      # 末尾打印出 summary（最后一项 bucket1）就跑完了
```

做什么：
- 在封存集（单手 200 局、双手 80 局，池种子 9200000 和 9700000）上跑最终现任和种子（主库）。`--all` 再跑中间每一版被接受的现任，包括同步过来的版本，可以看出每一轮的代码在封存集上的成绩；不加 `--all` 只跑最终和种子两版。
- 括号让 `cd` 只在子 shell 里生效，当前目录不变；后台进程关了终端也不停。两条可以同时跑，它们共用第 0 节 `RSI_SIM_SLOTS` 的仿真槽，合计时间和先后跑差不多。
- 已经跑完的版本会跳过：中途停了，或以后想补 `--all`，再跑同一条命令只补没跑的版本。
- 第 0 节的 `RSI_GPUS=0` 要设好：不设时 `sealed.py` 用 GPU 0 和 1，而 SRA0889 上 EGL 设备 1 是核显。

得到什么：`$R/a/$H/gso_single_grasp/sealed/summary.json`（双手在 `$R/b/$H/gso_bimanual_lift/sealed/`）。`versions` 里每一版有成功局数 `ok`、总局数 `n`、置信区间和按任务（每件物体）的 `per_task`；`final` 是最终版本的目录名，`final_vs_seed` 是它和种子的配对比较（11-27 起含 `per_task`：按任务的回归检验，同 7.1 的 `gate` 行）。每局的 `.json` 和轨迹 `.npz` 在 `sealed/<版本>/` 下。2026-11-19 在 SRA0889 上：最终加种子，单手约 6 分钟、双手约 2 分钟；`--all` 再补 3 个中间版本，两条同时跑约 20 分钟。

MuJoCo 视频（等封存集跑完）：

```bash
VA=$(python3 -c "import json;print(json.load(open('$R/a/$H/gso_single_grasp/sealed/summary.json'))['final'])")
VB=$(python3 -c "import json;print(json.load(open('$R/b/$H/gso_bimanual_lift/sealed/summary.json'))['final'])")
$PY scripts/rsi/report/evolution_media.py --sandbox $R/a --family gso_single_grasp --out outputs/scene_rsi_20261016/gso_single_grasp_media --only task --versions final --rounds $R/a/$H/gso_single_grasp/sealed/$VA
$PY scripts/rsi/report/evolution_media.py --sandbox $R/b --family gso_bimanual_lift --out outputs/scene_rsi_20261016/gso_bimanual_lift_media --only task --versions final --rounds $R/b/$H/gso_bimanual_lift/sealed/$VB
```

做什么：每个任务一段视频，用最终版本在封存集上的局（`--rounds`；不加就用验收池的局）：有成功局取最短的一局，否则取最短的失败局，回放时摆回轨迹里的每个物体。每段第一帧就是场景（2026-11-25 起没有开头的黑底字幕卡），顶部字幕条标版本和成败；物体名和封存集成功数在 `tasks_final.json` 里。
得到什么：`--out` 下 `final_NN_<任务>.mp4`（单手 20 段、双手 8 段）、`tasks_final.json`（每段的任务、局名，最终版本成功时 `final_ok` 为 true）、`media.json` 和 `previews/` 下的压缩预览。各不到 1 分钟。

同一批视频的 Unreal 版（关卡要先按第 8 节建好；编辑器已开着就跳过第一行）：

```bash
systemd-run --user --scope -p MemoryMax=24G bash scripts/start_unreal.sh --gpu 0
PYTHONPATH=src "$BRIDGE_PY" scripts/rsi/report/report_unreal.py all --media outputs/scene_rsi_20261016/gso_single_grasp_media --out outputs/scene_rsi_20261016/gso_single_grasp_media_unreal
PYTHONPATH=src "$BRIDGE_PY" scripts/rsi/report/report_unreal.py all --media outputs/scene_rsi_20261016/gso_bimanual_lift_media --out outputs/scene_rsi_20261016/gso_bimanual_lift_media_unreal
bash scripts/stop_unreal.sh
```

做什么：读上一步目录里的 `tasks_final.json` 和 `media.json`（场景名从这里来），把每段的那一局回放进对应的关卡，沿 MuJoCo 版同一条机位轨迹拍，再用同样的顶部字幕条合成。关卡的 `source.json` 哈希和场景 XML 对不上时拒绝渲染，先跑第 8 节的命令重建关卡。渲染时不要同时跑封存集这类重任务：编辑器的守护脚本在 CPU 占满时会杀掉它。
得到什么：`--out` 下每段 `<名字>.mp4` 和海报 `.jpg`、`previews/`、逐帧 `<名字>/panel0/`，以及 `compare_*.jpg`（同一时刻 Unreal 和 MuJoCo 上下对照，先看它确认对齐）。2026-11-19：编辑器启动约 15 秒，单手 20 段 8.4 分钟，双手 8 段 3.7 分钟；逐帧 JPG 两边共约 2.3 GB。

可选：把成功的 Unreal 视频挑出来，每个任务族一个目录：

```bash
for F in gso_single_grasp gso_bimanual_lift; do
  M=outputs/scene_rsi_20261016/${F}_media; O=outputs/scene_rsi_20261016/${F}_unreal_success; mkdir -p $O
  for N in $(python3 -c "import json,os;[print(os.path.basename(r['video'])) for r in json.load(open('$M/tasks_final.json')) if r['final_ok']]"); do
    cp ${M}_unreal/$N $O/$N
  done
done
```

做什么：从 `tasks_final.json` 里挑出 `final_ok` 为 true 的段，复制进 `<任务族>_unreal_success/`。2026-11-25 之前渲染的片开头还有 6 秒字幕卡（25 fps 下前 150 帧），要把 `cp` 换成 `ffmpeg -v error -y -i ${M}_unreal/$N -vf "trim=start_frame=150,setpts=PTS-STARTPTS" -c:v libx264 -crf 18 -pix_fmt yuv420p -an $O/$N` 剪掉。
得到什么：每段第一帧就是场景。11-19 两边都是全部成功（20 段和 8 段），每段 2–3 MB。

这些挑出的片和 `--out` 里的原片都不是压缩预览。要发给别人、给播放链接或打包下载，先用 `src/locomani/pipeline/video_preview.py` 压成每个不超过 500,000 字节的预览，做法见[视频导出](rendering.md#video-export)。

场景图（PAST）页面，每局一页 HTML，给人看（`VA`、`VB` 同上面 MuJoCo 视频那一段）：

```bash
bash scripts/rsi/report/past_view_all.sh $R/a/$H/gso_single_grasp/sealed/$VA --scene outputs/scene_discovery/logistics_room_gso_single --out outputs/scene_rsi_20261016/past_view/gso_single_grasp_sealed_final
bash scripts/rsi/report/past_view_all.sh $R/b/$H/gso_bimanual_lift/sealed/$VB --scene outputs/scene_discovery/logistics_room_gso_bimanual --out outputs/scene_rsi_20261016/past_view/gso_bimanual_lift_sealed_final
xdg-open outputs/scene_rsi_20261016/past_view/gso_single_grasp_sealed_final/index.html
```

做什么：
- 把目录里每一局的场景图记录（`.past.jsonl`）画成一页自包含的 HTML，再写一个索引页，每局一行（成败、失败类型、步数）。每一步左边是俯视图，右边是按类分组的关系清单和期待，下面是这一步开始和结束的两帧 MuJoCo 画面；页面的读法见 [rsi.md](rsi.md) 第 5.4 节。
- `--scene` 必须给：不给就用默认的公寓场景 `adt_apartment_mars`。默认出英文页、带帧；`--lang zh` 出中文页，`--no-frames` 不画帧（不用 GPU，快很多）。
- 别的目录也能这样画，例如诊断池的 `diag/incumbent_<哈希>/`。验收池的 `gate/<版本>/candidate/` 和 Prober 的 `loop/iter_NN/probe/<假设>/` 没有 `.npz`，只能加 `--no-frames`。
- 单看一局，或者一局失败、一局成功按步骤对齐对比，用 `scripts/rsi/report/past_view_en.py`（rsi.md 第 5.4 节），同样要给 `--scene`。

得到什么：`--out` 下每局一个 `<局名>.en.html` 和 `index.html`，浏览器直接打开；索引页标题行的成功数和 `summary.json` 里最终版本的一致。2026-11-19 两条同时跑：单手 100 局 3.2 分钟、70 MB，双手 40 局 1.3 分钟、36 MB；带帧每页 0.3–1.5 MB，不带帧每页几十 KB。
**7.5 两个任务族共享的代码：`skills/grasp_common.py`（11-23）**

gso-alt-a（7.3 的第一次交替运行）跑完后看两边最终现任的代码：两个任务族各自写出了同样两条原则——按目标 `lifted(X, c, t)` 判抬升、不够就补抬（双手写的；单手只把抬升常数调高了）；从碰撞壳体的截面量抓取处的宽度（两边各写了一份，算的量不同）。决定（用户 11-23）把这两项计算抽到一个共享文件。目的不是去重，而是让代码同步通道有东西可测、让知识迁移有落点。

- **文件**：`src/locomani/tasks/scene/skills/grasp_common.py`，两节纯函数。第 1 节 `lift_goal / clearance_now / goal_check / top_up`（从 bimanual 原样抽出）；第 2 节 `pieces / prepare / cut / band / extent / section_extent / width / band_width / cuts_width`（建在 `graspability.body_parts` 上；bimanual 的 `grip_height` 扫描和 pick 的 `hull_span` / `band_width` 都改成调它）。不放策略常数：容差、扫描步长、补抬次数都留在 pick.py / grasp_program.py / bimanual.py 里传进去。规则第 41 条（第 28 版）：Engineer 可以改它、加纯函数，整个包的 `skills/test_*.py`（含另一方的）必须过；提示词点名它。测试 `skills/test_grasp_common.py` 从旁边导入，沙盒和同步候选里都能跑。
- **底本**：先把 gso-alt-a 两边的最终现任写回主库（`writeback.py`，`set` 覆盖值折进常数；b 的最终版和 a 的只差已折进的那几行，没有再写），提交 dfda8f21；再抽取（f236e20d）。
- **等价验证**（抽取前后的包在各自验收池上各跑一遍，参考版再跑一遍当噪声底；运行目录 `outputs/grasp_common_eq/`，不入库）：单手 80 起点逐局 (ok, failure_class, plan_ok) 全同，参考版两遍也全同。双手 32 起点 31 局全同，`lift_gso_0889_s9600026` 从成功变成 dropped_hold（28 → 27 局）；参考版两遍逐局逐值全同，说明仿真本身确定。离线在 32 个起点上比较新旧 `geometry`：所有手部目标、抓取高度、band 宽度差 ≤ 2.2e-16 m，`how` 一致——差别只是浮点运算次序（顶点按 body 位姿变换、先切平面再投影），接触仿真把它放大成一局翻转。按 11-23 定的标准接受（差别只在几何来源的浮点层面），这一局记在这里。
- **同步规则的变化**见 7.3 第 3 步（两边改同一处时同步失败；先跑包的测试再过验收门）。
- **第二步，单手改用按目标判的抬升**：`grasp_program.run` 的 recover 阶段和 `pick.pick_top` 的 hold 之后，物体在手里但最低角离支撑面顶不够 c + 余量时，按差额再抬一次、再 hold 一次（参数从双手抄：余量 0.03 m，侧抓夹爪最多比合拢处高 0.45 m，俯抓夹爪不超过 `TOP_JAW_MAX_M`，补抬 1 次；程序仍返回“拿住了”，目标由裁判判）。当作一个候选过单手的不变差验收门（`gate.py --non-inferior`，现任 = 抽取后的包 f236e20d，验收池同上）：**没过，没有提交**。80 起点配对：候选 68 胜、现任 70 胜，候选多赢 0 局、少赢 2 局（规则 sync 要求少赢 ≤ 多赢），没有摔倒增加。候选里 6 局触发了补抬（都在侧抓程序里，抬 1.6–5 cm），3 局成功、3 局失败；少赢的 2 局都是 `gso_0162`：hold 4 秒后物体在手里但离目标差 1.3–1.9 cm，补抬 1.6–1.8 cm 时垫片失去接触（failure_class slip），而现任同样的局没有再动手，裁判按 0.2 m 门槛（不含 0.03 m 余量）判成功——差额都在余量之内，这两次补抬本来就不需要。结论：单手的边缘抓取经不起 hold 之后再动一次；双手的补抬能过是因为两只手压着箱子。这一步的代码（`grasp_program.run` 的 `top_up` 阶段、`pick.pick_top` 的 `top_up` 步骤、各自的单元测试）留在 `outputs/grasp_common_eq/step2_single_lift_goal.patch`（不入库），验收门的账本在 `outputs/grasp_common_eq/step2_gate_ledger.jsonl`，等价运行的逐局比较汇总在同目录 `equivalence_summary.txt`（局记录本身已删）。要再试，先改成只在差额超过某个阈值时补抬，或补抬前再捏紧。

**7.6 跑完之后：HTML 报告（`report/run_report.py`、`report/knowledge_report.py`，11-25）**

五种模式都能用。RSI 结束后按下面的顺序做，命令都在主仓库根目录下跑。下面按模式 3 写；模式 1 / 2 / 4 / 5 只有一个沙盒 `$S1`（7.1；模式 4 是 `$S4`，7.7；模式 5 是 `$S5`，7.8）：把 `$R/a`、`$R/b` 和报告命令里的 `$R` 都换成这个沙盒，只跑对应任务族的那一行。

第 1 步，新终端先执行第 0 节，再指定运行目录：

```bash
R=$LOCOMANI_WORKSPACE/code/rsi-scene/gso-alt-seed     # 换成这次运行的目录
H=outputs/scene_rsi_20261016_hidden
```

第 2 步，确认 RSI 已经结束，也没有进程还在跑：

```bash
$PY scripts/rsi/alternate.py status $R                         # 模式 3：最后一条事件是 "step": "end"，blocked: no
(cd $S1 && $PY scripts/rsi/loop.py status gso_single_grasp)    # 模式 1 / 2：最后一行是 "step": "stop"
pgrep -af 'rsi/(alternate|loop|sealed)\.py'                    # 应当没有输出
```

封存集要等内环结束才抽，所以还在跑时不要做第 3 步。`blocked: yes`，或 `run.log` 最后一行是错误，说明运行中途停了：按 7.3 查完原因，再跑同一条 `run` 命令接着跑完。

第 3 步，封存集（7.4）。11-27 起运行结束时驱动已自动跑过（`--all`，Table 2 的每一列）：`alternate.py status $R` 的 `sealed:` 行有两族的结果就直接到第 4 步只确认 `missing` 为空。没有这一行（11-27 之前结束的运行）或 `missing` 非空时再手工补跑，两条可以同时跑：

```bash
(cd $R/a && nohup setsid $PY scripts/rsi/sealed.py gso_single_grasp --all > sealed.log 2>&1 &)
(cd $R/b && nohup setsid $PY scripts/rsi/sealed.py gso_bimanual_lift --all > sealed.log 2>&1 &)
```

第 4 步，等封存集跑完。`sealed.log` 末尾打出 summary（最后一项是 `bucket1`）就跑完了；再确认每一版都有局数，`missing` 为空：

```bash
tail -n 2 $R/a/sealed.log $R/b/sealed.log
python3 -c "import json;d=json.load(open('$R/a/$H/gso_single_grasp/sealed/summary.json'));print(d['final'],{k:'%d/%d'%(v['ok'],v['n']) for k,v in d['versions'].items()},'missing',d['missing'])"
python3 -c "import json;d=json.load(open('$R/b/$H/gso_bimanual_lift/sealed/summary.json'));print(d['final'],{k:'%d/%d'%(v['ok'],v['n']) for k,v in d['versions'].items()},'missing',d['missing'])"
```

gso-alt-seed 上两条同时跑约 40 分钟：单手 5 版各 200 局，双手 4 版各 80 局。单手的检查打出最终版 `04_3e4e900359bb`，以及 `seed`、`01_…` 到 `04_…` 每一版的成功局数和 `missing {}`。

第 5 步，出报告并打开：

```bash
python3 scripts/rsi/report/run_report.py $R
xdg-open $R/rsi_report.html
```

知识发布（7.3 的 `publish`）和视频（7.4）与报告无关，前后都可以做。没跑封存集也能出报告，只是 Table 2 的位置只写着要跑的命令；之后补跑第 3、4 步，再跑一次第 5 步，页面会被覆盖成完整的。

报告里有什么：
- 只读运行自己的记录：不跑仿真，不调用模型，几秒钟出页面，页面是英文。运行目录按 `alternate.json` 找单手的 `a/` 和双手的 `b/`；沙盒按 `outputs/scene_rsi_20261016/*/loop/ledger.jsonl` 找任务族。`--family F` 只出某个任务族（可重复），`--out FILE` 换输出位置。
- **Table 1.n**（每个任务族一张）：每一列是一轮结束时的现任在验收池上的成绩。每件物体一行，给成功局数 / 局数和成功率；最后一行 Total 是整个池。第一列 Seed 是起点技能。某一轮没接受任何候选，那一列标 kept，沿用上一轮的现任；模式 3 里从另一方同步过来的版本标 synced。同一轮里自己的候选和同步都通过时，按发生顺序标两个，列里是后一个版本：A 先跑自己的半轮、再收 B 的同步，标 accepted + synced；B 先收 A 的同步、再跑自己的半轮，标 synced + accepted。两次都是现任，后一次是在前一次的基础上合并、和它比较的，所以不用二选一。表下逐轮写验收门的结论：接受时成功局数的变化，在第一阶段（30 局）就被拒时第一阶段的局数，作废的轮，同步的结果，最后是停下的原因。
- **Table 2.n**：同样的表，换成封存集（第 3 步）。不加 `--all` 只有种子和最终版的局，其余列略去，表上方写明缺哪几列。
- **Table 3**：每一轮每一步的墙钟分钟数、模型调用次数、token（input、cache write、cache read、output、合计）和费用。步骤依次是 Diagnosis（诊断池、补抽、知识查找）、Reviewer、Porter（迁移测试，只在模式 3 有这一轮时，TODO 61）、Probe、Manager、Engineers（3 个并行，记最慢那个的时间）、Composer、Gate；模式 3 每半轮再加 Knowledge build 和 Sync gate。每轮一行小计，附这一轮现任的验收和封存成功率；最后一行 Run total 是整个运行的时间、调用次数、token 和费用，附最终成功率。
- **Table 4**：只取 Table 3 每轮的小计，每一轮一行，每个任务族一组 Time (min)、Total tokens、Cost (USD) 并排，模式 3 再加一组 All families（两族相加；半轮是先后跑的，所以就是墙钟时间）。某个任务族没跑这一轮记 —。最后一行 Run total 和 Table 3 的相同。
- **数据来源**：token 和费用取各角色的 `*_raw.json`（`modelUsage`）。账本里的 `usage` 有时少记，只在没有 raw 文件时才用。知识建库的 token 只记在 `~/.claude/projects/` 下的会话记录里；在别的机器上出报告，或这些记录已删，这一行只剩费用。

得到什么：`$R/rsi_report.html`（模式 1 / 2 / 4 是沙盒下的 `rsi_report.html`），自包含，浏览器直接打开。2026-11-25 对 gso-alt-seed（7.3 从种子起跑的那次）出的页面：

| 任务族 | 轮数 | 最终验收 | 最终封存 |
|---|---|---|---|
| `gso_single_grasp` | 5 | 164/200（82.0 %） | 157/200（78.5 %） |
| `gso_bimanual_lift` | 4（第 5 轮开始前就到 95 %，停） | 78/80（97.5 %） | 78/80（97.5 %） |

Table 3 的 Run total：538.5 分钟（8.97 h）、80 次模型调用、215.98 美元；Table 4 里单手 326.9 分钟、124.19 美元，双手 211.6 分钟、91.79 美元（第 5 轮没跑）。测试在 `tests/test_rsi_run_report.py`。

第 6 步（只有模式 3）：出知识共享页并打开，看两个任务族之间共享了什么、存在哪里、对彼此有没有帮助：

```bash
python3 scripts/rsi/report/knowledge_report.py $R
xdg-open $R/rsi_knowledge_sharing.html
```

页面是英文，和 `rsi_report.html` 同一个样式，也只读运行自己的记录（不跑仿真，不调用模型）；`--out FILE` 换输出位置。里面有：
- **Table 1**：两个任务族每一轮的现任，验收池和封存集的成绩并排；每一版标明来路：自己的验收门接受（accepted）、从另一方同步过来（synced）或沿用上一轮（kept），两个都通过时按顺序标两个（同 Table 1.n）。
- **Table 2**：两条共享渠道各存在哪里、怎样到达另一方。知识库是 `knowledge/knowledge.jsonl`、`INDEX.md` 和 `usage.jsonl`；代码同步是 `sync/`、`knowledge/sync.jsonl` 和 `logs/*_sync_tests.log`。
- **Table 3**：库里的每个条目，包括 Kind（`generality`；`thin` 只靠一局修好的局，`design` 是设计说明）、standing、引用次数（其中几次是另一方引用的）、迁移测试的结论（Table 6）、涉及的物体数、修法改的阶段和原子调用、带它的改动在自己任务族的验收门上过没过，以及 reads as 的前几句（12-03 起，TODO 61）。
- **Table 4 和 cases**：Table 4 列出另一方 Reviewer 的每一次跨族引用。之后每个引用了对方条目的假设各占一段，依次是：条目的机制和修复，假设的 claim 和提议，正文里点名这个条目的那句话，Prober 的结论，Manager 选了哪些假设，草稿和 Composer 的处理，最后是这一轮的验收门。
- **Table 5**：每一次代码同步合并和复制了哪些文件、结论是什么；测试失败时给出日志里的第一条错误。
- **Table 6**（TODO 61）：每一次迁移测试，包括哪一轮、哪个条目、从哪个任务族移植进哪个、跑了几局（其中几局失败）、修好和弄坏的局数、结论（`transfers`、`not_transferable`、`port_failed`）和理由，以及移植出的草稿后来怎样（进没进合成、过没过验收门，或为什么没有草稿）。Table 4 和摘要里的引用次数不含迁移测试。
- **Design notes**：每条设计说明，逐条路线写选它的依据、阶段、调用、检查和结果，附那次接受在验收池上的成绩。

不加 `--sync` 的运行（12-03 起的默认，TODO 60）没有代码同步：摘要里写 `Code sync: off in this run`，Table 2 代码同步一行写 Off，Table 5 只有一句 Off；`rsi_report.html` 表头的 Mode 是 `alternating (mode 3), code sync off`。

2026-11-25 对 gso-alt-seed 出的页面：库里 9 个条目，25 次引用中有 4 次跨族。按用户给的内容写的英文短版（一句话结论、结果表、9 个条目、同一任务类别内怎样共享）在 [knowledge-sharing-gso-alt-seed-20261125.html](handoff/knowledge-sharing-gso-alt-seed-20261125.html)。
- 单手 → 双手 3 次。第 4 轮双手的 H12 引用了单手的 `i01_walk_arm_sweep_tall_objects`，这个改动在单手自己的验收门上没过；它被合并进 c66b2a5bb0a4，验收 74 → 78/80。
- 双手 → 单手 1 次（第 5 轮），没有过验收门。
- 10 次代码同步：8 次因为合并包的测试失败而跳过，1 次被接受但没有改变任何一局（164 → 164），1 次没有可合并的内容。那 8 次失败的原因是同步测试读到了接收方自己的技能包（日志里是 `no attribute graspability` 这类错误），合并后的代码本身没有被测到（12-02 修，7.3，TODO 59）。

测试在 `tests/test_rsi_knowledge_report.py`。

**7.7 模式 4：只选一件物体的基线（`scripts/rsi/gso_one.py`，12-02，TODO 57）**

先选一件物体，再对它跑标准内环（诊断池、Reviewer、Prober、Manager、三个 Engineer、compose、验收门），只学这一件，也只测这一件。技能包从空的种子 `scripts/rsi/seeds/atomic` 开始，里面只有动作层的原子技能，没有单手抓取，也没有双手抱取；开跑前不带知识库和经验库，跑完不建库。它是基线：拿来和模式 1 / 2 里这件物体的成绩比。

物体只能从本页的两个场景里选（单手 20 件；双手 7 件加纸箱）。场景不变，其余物体照样留在平台上、每局重摆（`shuffle_others`），只当邻居和障碍。选的物体决定用单手还是双手：单手场景的物体按 `gso_single_grasp` 的判法，双手场景的物体和纸箱按 `gso_bimanual_lift` 的判法。为什么这样定，见 DECISIONS 2026-12-02。命令都在主仓库根目录下跑，新终端先执行第 0 节。

第 1 步，看候选：

```bash
python3 scripts/rsi/gso_one.py list
W=$LOCOMANI_WORKSPACE/code/rsi-scene H=outputs/scene_rsi_20261016_hidden
python3 scripts/rsi/gso_one.py list --sealed $W/gso-single-seed-20261130/$H/gso_single_grasp/sealed/summary.json $W/gso-bimanual-atomic-20261130/$H/gso_bimanual_lift/sealed/summary.json
```

做什么：每个候选一行，依次是物体键、任务族、任务、尺寸（cm，碰撞盒的全长）、质量（kg）和物体名。`--sealed` 每给一个 `sealed.py` 的 `summary.json` 就加一列，写那次运行最终版本在这件物体上的封存成绩，没有这件物体的写 `-`；表下写明每一列是哪个文件。

上面两个文件是 11-30 的两次运行。比较时注意：
- 单手那次从 `gso_picked_start` 起跑，起点里已经有单手抓取，最终 180/200，最弱的是 `gso_0016` 马克杯 6/10。
- 双手那次和模式 4 一样从空种子起跑，最终 67/80，最弱的是 `gso_0261` 午餐保温箱 5/10。
- 那两次每件物体只有 10 个封存起点，8/10 的 95 % 置信区间是 49–94 %。模式 4 的封存集是另外 100 个起点（种子不同、分布相同），所以只比成功率，不逐局比。

第 2 步，写这件物体的任务族并提交。`gso_0016` 马克杯（单手）和 `nor_cal_box` 纸箱（双手）已在仓库里，选这两件就跳过这一步。

```bash
K=gso_0016                                     # 换成第 1 步选的物体键
python3 scripts/rsi/gso_one.py make $K
git -C scripts/rsi/families add gso_one_$K.json gso_one_${K}_tasks.jsonl
git commit -m "rsi: one-object family gso_one_$K (mode 4)"
```

做什么：`make` 从父任务族（`gso_single_grasp` 或 `gso_bimanual_lift`）推出任务族 `gso_one_$K`，写进 `scripts/rsi/families/` 下的两个文件。同一件物体每次写出来都一样：
- 唯一的任务就是父任务族里这件物体的那一行，目标、摆放和判定时间（`hold_s` 2、`judge_s` 5）原样不变；场景、出生范围和 `compose: program` 也不变。
- 池：诊断 15 局、验收 80 局、封存 100 局，都是这件物体的起点。不能沿用 7.1 的每任务 3 / 10 / 10：只有一个任务时验收池只有 10 局，而验收门第一阶段要 30 局、池至少 31 局；诊断 3 局最多 2 局失败，Reviewer 没东西可看。只有一个任务时，诊断池补抽不受每任务 6 局的上限，最多留 14 局失败、1 局通过。
- 池种子：9800000、9900000、10000000 各加 1000 乘以候选序号（`list` 的行号，从 0 数），和别的任务族不重叠。`gso_0016` 是 9802000 / 9902000 / 10002000，`nor_cal_box` 是 9820000 / 9920000 / 10020000。
- 终止条件：验收池上赢到 95 %（76/80）、做满 5 轮、跑满 10 小时、验收门调用满 12 次，或连续 2 轮没有候选过验收门第一阶段，先满足哪条就停。都写在族文件里，不用加命令行参数，也不用设 `RSI_MAX_WALL_H`。
- 起点技能：`sandbox.seed` 是 `scripts/rsi/seeds/atomic`；`about` 和 `skills_note` 写明技能包是空的、要写的新技能是单手抓起或双手抱起（规则第 24 条）。11-30 的 gso-bimanual-atomic 那次是在沙盒里手改族文件补上的，这里不用。
- 方案文件：两种物体共用 `scripts/rsi/plans/gso_one_object.md`，只写和基础方案不同的地方；基础方案单手是 `scripts/rsi/plans/gso_grasp.md`，双手是 `scripts/rsi/plans/gso_bimanual.md`。沙盒只保留这两份，不带父任务族自己的方案（那份写的是 20 件物体、从主库起跑）。
- `one_object`：记下父任务族、任务、物体键、物体名和种类，报告读它。

沙盒只导出已提交的代码，所以要先提交再建沙盒。

第 3 步，建沙盒、跑内环：

```bash
S4=$LOCOMANI_WORKSPACE/code/rsi-scene/gso-one-$K
python3 scripts/rsi/sandbox.py $S4 gso_one_$K --fresh
cd $S4 && CUDA_VISIBLE_DEVICES=0 nohup setsid $PY scripts/rsi/loop.py run gso_one_$K > loop.log 2>&1 &
cd -
cd $S4 && $PY scripts/rsi/loop.py status gso_one_$K; cd -      # 看进度
```

做什么：和 7.1 一样，只是任务族换成 `gso_one_$K`。`--fresh` 让沙盒不带知识库和经验库。建沙盒时打印 `sandbox spec: seed scripts/rsi/seeds/atomic`，不用加 `--seed`。第 0 节的 `RSI_GPUS=0` 要设好，原因见 7.1。空种子在诊断池上全失败，失败局已经够多，开跑时不会补抽。只想先试一轮，加 `--max-iters 1`。

得到什么：账本 `$S4/outputs/scene_rsi_20261016/gso_one_$K/loop/ledger.jsonl`，各行的意思同 7.1，`stop` 行写着停下的原因；`loop/hit_rate.json` 和 `status` 最后一行是各角色的命中率漏斗。

第 4 步，跑完之后：
- 封存集：内环正常停下时自动跑（7.4），在 100 个封存起点上跑种子和每一版现任（`--all`）。结果在 `$S4/outputs/scene_rsi_20261016_hidden/gso_one_$K/sealed/summary.json`，账本最后一行 `sealed` 记着退出码和 `missing`。没有这一行或 `missing` 非空时补跑 `(cd $S4 && $PY scripts/rsi/sealed.py gso_one_$K --all)`。
- 不建库：不跑 7.1 的 `knowledge.py build`。
- 报告：按 7.6 的第 2–5 步做，沙盒换成 `$S4`：

```bash
python3 scripts/rsi/report/run_report.py $S4
xdg-open $S4/rsi_report.html
```

得到什么：`$S4/rsi_report.html`，和 7.6 的页面一样。表头的 Mode 是 `one object (mode 4)`，另有一行 `Object, gso_one_$K`，写物体、它是哪个父任务族的哪个任务、技能包从哪里来。Table 1 / 2 只有这件物体一行和 Total 一行。

12-02 从 b7b3096a 冒烟：两个例子各建一个 `--fresh` 沙盒，各跑一个桩迭代（第 3 步的命令加 `--stub --max-iters 1`，角色不调用模型），两个同时跑，各约 15 秒，退出码 0。结果：
- 沙盒里的技能包和 `seeds/atomic` 逐字相同，只有自己的两个族文件和两份方案，没有知识库。
- 诊断池 15 局、验收池 80 局。纸箱的起点常被挡住，为凑够局数跳过了 42 和 197 个种子；马克杯一个都没跳。
- 空种子在 15 局上都以 `no skill covers this goal` 失败，所以没有补抽。
- 账本依次是 knowledge、review、probe、manager、三个 engineer、compose、gate（桩的验收门只做静态检查，记 void）、pause。
- `meta.json` 记着 95 %、10 小时、5 轮、2 轮无进展和 `compose: program`。
- 报告的表头有 Mode 和 `Object, gso_one_…` 两行。

冒烟目录用完已删。空种子的局不进仿真就失败，所以冒烟没测到这件物体在仿真里的一局；同样的任务行在父任务族的冒烟和 11-30 的两次运行里跑过。

测试在 `tests/test_gso_one.py`（候选和 `make` 写出的内容；仓库里的两个例子要和 `make` 写出来的逐字相同；种子区间不和别的任务族重叠）、`tests/test_rsi_diag_pool.py`（一个任务时补抽不受上限）和 `tests/test_rsi_run_report.py`（表头那一行）。

**7.8 模式 5：28 件一起、一个技能包的基线（任务族 `gso_joint`，12-02，TODO 58）**

本页两个场景的 28 件物体（单手 20 件；双手 7 件加纸箱）放进一个任务族一起跑标准内环：诊断池、Reviewer、Prober、Manager、三个 Engineer、compose、验收门。技能包从空的种子 `scripts/rsi/seeds/atomic` 开始，开跑前不带知识库和经验库，跑完不建库。它是基线，和模式 3 不同的有三点：
- 不共享知识：没有知识库，单手和双手之间只通过同一份代码互相影响。
- 一个技能包：单手和双手的任务共用一套 Python 技能，不是两份代码每半轮合并一次。`plan_for` 按目标和场景文件的几何选流程，不能按物体名（规则第 30 条）。
- 每一批先跑单手的起点，再跑双手的起点，两部分的结果合成一份诊断给 Reviewer；验收门也在 28 件物体的全部起点上判。

为什么这样定，见 DECISIONS 2026-12-02（模式 5）。命令都在主仓库根目录下跑，新终端先执行第 0 节。

任务族文件 `scripts/rsi/families/gso_joint.json` 已在仓库里，不用另写：
- `parts` 是 `gso_single_grasp` 和 `gso_bimanual_lift`。文件只写这两个名字，不抄它们的任务表；每个任务的目标、摆放、出生范围和判定时间（`hold_s` 2、`judge_s` 5）都从自己的父任务族读，并且只在自己父任务族的场景上跑（单手 `logistics_room_gso_single`，双手 `logistics_room_gso_bimanual`）。
- 池：每个部分照用父任务族的池和种子，每任务 3 / 10 / 10 局，所以起点就是模式 1 / 2 的那些起点。合起来诊断 84 局（单手 60、双手 24）、验收 280 局（200、80）、封存 280 局（200、80）。诊断池补抽时，新起点按部分抽，每部分在自己的种子区间里接着往下抽，补到 15 局失败为止，不碰验收和封存的种子区间。
- 验收门：在整个验收池上数多赢的局，按任务的回归检验只报告（7.1）。第一阶段的 30 局按任务数分：每个任务 1 局，再多 2 局，单手 20 局、双手 10 局。
- 终止条件：验收池上赢到 95 %（266/280）、做满 5 轮、跑满 20 小时、验收门调用满 12 次，或连续 2 轮没有候选过验收门第一阶段，先满足哪条就停。都写在族文件里，不用加命令行参数。
- `compose: program`，同 7.1。
- 起点技能：`sandbox.seed` 是 `scripts/rsi/seeds/atomic`；`skills_note` 写明技能包是空的，单手抓起和双手抱起都要写（规则第 24 条）。
- 方案文件：`scripts/rsi/plans/gso_joint.md`，只写和基础方案不同的地方：基础方案单手是 `gso_grasp.md`，双手是 `gso_bimanual.md`。沙盒不带两个父任务族自己的方案（那两份写的是从主库起跑）。Manager 不必轮流照顾单手和双手。

第 1 步，建沙盒、跑内环：

```bash
S5=$LOCOMANI_WORKSPACE/code/rsi-scene/gso-joint-a
python3 scripts/rsi/sandbox.py $S5 gso_joint --fresh
cd $S5 && CUDA_VISIBLE_DEVICES=0 nohup setsid $PY scripts/rsi/loop.py run gso_joint > loop.log 2>&1 &
cd -
cd $S5 && $PY scripts/rsi/loop.py status gso_joint; cd -      # 看进度
```

做什么：和 7.1 一样，只是任务族换成 `gso_joint`。
- 建沙盒时打印 `sandbox spec: seed scripts/rsi/seeds/atomic`，不用加 `--seed`。`--fresh` 让沙盒不带知识库和经验库。
- 沙盒链接两个场景，各做一份物理副本。
- 两个父任务族的验收和封存种子在沙盒的族文件里被清空，存进 `outputs/scene_rsi_20261016_hidden/gso_joint/seeds.json`（按部分记）。角色运行时这个目录被锁上，角色看不到。
- 第 0 节的 `RSI_GPUS=0` 要设好，原因见 7.1。
- 空种子在诊断池上全失败，失败局已经够多，开跑时不会补抽。
- 只想先试一轮，加 `--max-iters 1`。

得到什么：账本 `$S5/outputs/scene_rsi_20261016/gso_joint/loop/ledger.jsonl`，各行的意思同 7.1，`stop` 行写着停下的原因。`gate` 行的 `result.per_task` 有全部 28 个任务。`loop/hit_rate.json` 和 `status` 最后一行是各角色的命中率漏斗。

第 2 步，跑完之后：
- 封存集：内环正常停下时自动跑（7.4），在 280 个封存起点上跑种子和每一版现任（`--all`），也是先单手、后双手。结果在 `$S5/outputs/scene_rsi_20261016_hidden/gso_joint/sealed/summary.json`，`per_task` 有 28 个任务；账本最后一行 `sealed` 记着退出码和 `missing`。没有这一行或 `missing` 非空时补跑 `(cd $S5 && $PY scripts/rsi/sealed.py gso_joint --all)`。
- 不建库：不跑 7.1 的 `knowledge.py build`。
- 报告：按 7.6 的第 2–5 步做，沙盒换成 `$S5`：

```bash
python3 scripts/rsi/report/run_report.py $S5
xdg-open $S5/rsi_report.html
```

得到什么：`$S5/rsi_report.html`，和 7.6 的页面一样。
- 表头的 Mode 是 `28 objects, one package (mode 5)`。
- 另有一行 `Parts, <族>`（族名是 `gso_joint`），内容是 `gso_single_grasp (20 objects) then gso_bimanual_lift (8 objects); one skills package from scripts/rsi/seeds/atomic`。
- Table 1 / 2 先列 20 件单手物体、再列 8 件双手物体，Total 行前面每个部分各有一行小计（验收单手 200 局、双手 80 局，封存同样）。
- 报告里不和别的模式比。

12-02 从 ad262219 冒烟：建一个 `--fresh` 沙盒，跑一个桩迭代（第 1 步的命令加 `--stub --max-iters 1`，角色不调用模型），约 18 秒，退出码 0。结果：
- 沙盒里的技能包是 `seeds/atomic`；两个场景和它们的物理副本都在；没有知识库。
- `seeds.json` 按部分记着验收和封存的种子（单手 9100000 / 9200000，双手 9600000 / 9700000），两个父任务族文件里的这几项是空的。
- 诊断池 84 局（单手 60、双手 24），起点和模式 1 / 2 的诊断池相同；验收池 280 局（200、80）。为凑够局数，诊断池跳过了 47 个种子，都是双手的（双手的起点常被挡住）；验收池跳过了 89 个。
- 现任先跑完 60 局单手、再跑 24 局双手，84 局都以 `no skill covers this goal` 失败，所以没有补抽。诊断摘要是一份，有 28 个任务（按任务名排，`lift_*` 在前）。Reviewer 的提示词里两个场景文件都列着，各写明是哪一部分的任务用。
- 账本依次是 knowledge、review、probe、manager、三个 engineer、compose、gate（桩的验收门只做静态检查，记 void）、pause。
- `meta.json` 记着 95 %、20 小时、5 轮、2 轮无进展和 `compose: program`。
- 在同一个沙盒里手动跑了一次 `$PY scripts/rsi/sealed.py gso_joint --all`（`--stub` 不跑封存集）：封存池 280 局（200、80），种子从 9200000 / 9700000 起，约 24 秒，summary 按 28 个任务计。
- 报告的表头有 Mode 和 Parts 两行，Table 1 / 2 各有两行小计（封存是 0/200、0/80）。

冒烟目录用完已删。空种子的局不进仿真就失败，所以冒烟没测到一局真正的仿真；同样的任务行在两个父任务族的冒烟和 11-30 的两次运行里跑过。

测试在 `tests/test_rsi_joint.py`（读族文件和部分、按部分抽池和补抽、批次按部分先后、每个场景一个世界、沙盒的场景和种子、各个读场景文件的地方、仓库里的 `gso_joint.json`）和 `tests/test_rsi_run_report.py`（Parts 那一行和小计行）。

## 8. Unreal 关卡与预览图

```bash
systemd-run --user --scope -p MemoryMax=24G bash scripts/start_unreal.sh --gpu 0   # 编辑器没开着时
PYTHONPATH=src "$BRIDGE_PY" scripts/gso_preview_unreal.py --picks single bimanual --build
bash scripts/stop_unreal.sh
```

做什么：
- `--build` 会先给缺关卡或关卡过期（场景 XML 的哈希对不上）的场景运行 `bash scripts/build_scene.sh <场景> --unreal`，关卡在 `/Game/Levels/logistics_room_gso_single` 和 `/Game/Levels/logistics_room_gso_bimanual`。
- 然后从和 MuJoCo 预览图同样的两个视角各拍一帧。
- 重建场景后再跑同一条命令，关卡会自动重建。

封存集和视频（MuJoCo 版和 Unreal 版）见第 7.4 节。

得到什么：`outputs/gso_preview/logistics_room_gso_*_unreal.png`（2560 宽，高度随物体列表变），以及合并进去的 `index_unreal.json`。

## 9. 改物体、改判据

- **换物体**：回第 2 节重选，删掉场景目录，再跑第 3、4、8 节。只换摆法就用 `prepare_logistics_scene.py ... --place-seed N`，或者改页头的 seed。
- **抬升高度**：默认 0.20 m（`gso_family.py` 的 `PICKED_LIFT_M`；用户 11-18 从 0.30 m 降下来）。要换高度就运行 `PYTHONPATH=src $PY scripts/rsi/gso_family.py outputs/scene_discovery/logistics_room_gso_single --lift 0.25` 重写任务族（双手同理），场景不用改；再把两份方案里的高度改掉。改完要提交，并在方案和账本里记一次人工干预。`--lift` 只对这两个人工挑选的场景有效。
- **数量规则**：`src/locomani/sim/gso_objects.py` 的 `PICK_SCENES`（单手 20 件、无纸箱；双手 5–9 件加纸箱）。
- **两手留空**：`scripts/rsi/gso_family.py` 的 `HANDS_CLEAR_M`（0.18 m）。

## 10. 常见错误

- `prepare_logistics_scene.py` 报 `no placement of the N objects in 20 tries; no spot left for ...`：放不下，按报出的物体回第 2 节换掉，或者换 `--place-seed`。
- 报 `objects picked, want 20`（或 `want 5-9`）：挑选文件的件数不对，回第 2 节补齐。
- 报 `not single training objects of the catalog`：目录重建后，这件物体的种类变了或被排除了，回第 2 节换掉。
- `gso_start_check.py` 报 `no spot on A for <键> clear of the task objects (shuffle_others)`：太挤，见第 4 节。
- 挑选页数量上限不对，或保存时报 400：服务还是改代码前起的，重启 `--pick --serve`。
- `alternate.py init` 报 `<目录> exists`：换一个运行目录。报 `its sandbox has no scripts/rsi/knowledge.py`：把 `knowledge.py` 提交，任务族文件的 `sandbox.keep` 里也要有它，再 `init`。
- `alternate.py run` 报 `another alternate.py (pid N) is running on this directory`：已经有一个驱动在跑，用 `status` 看进度。报 `no alternate.json in <目录>`：这个目录没 `init` 过。
- `run.log` 最后一行以 `blocked` 开头（退出码 3）：一方的内环或同步验收出错。看 `status` 和 `$R/logs/` 里最后一个日志，修好后再跑同一条 `run` 命令。原因是 `gate error: sentinel drift in 2 gate calls in a row` 时，是哨兵局（现任已经跑过的局）重跑结果变了，验收门把那两次调用作废（账本 `gate` 行 `void`、`reason` 以 `sentinel:` 开头，不计调用次数、不拉黑候选）：说明场景、资产或依赖在运行中变了，先查清再 `run`（11-27）。账本里的 `rerun` 行是 Reviewer / Manager / Composer 第一次越界后换新会话重跑了一次，提示词里点名了越界的路径（第一次的文件在隐藏树 `void/iter_NN/first/`）；重跑再越界才 `void_iter`，照旧计入连续作废。
- 账本 `stop` 行的 `reason` 以 `no progress:` 开头：连续 2 轮没有候选过验收门第一阶段（`stop_no_progress`，7.1），是正常停，封存集已自动跑；要接着跑，用更大的 `--stop-no-progress N`（0 关）再执行同一条 `run` 命令，计数从这个 `stop` 行之后重新开始。模式 3 里这是一族自己的停，另一族接着跑。
- 其余（GL、Unreal 编辑器、物理副本的路径）同 1030 runbook 第 10 节。
