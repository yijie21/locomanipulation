# 场景 RSI 在物流间 1030：多任务（单手 / 双手的抓取和放置）

[物流间 1030](rsi_logistic_room_1030.md)那条线的三个固定场景、四个任务族：单手抓、双手抬、单手放、双手放。物体由用户在网页上挑选，挑好后固定不变，专门用来测 RSI。两个抓取族可以各自单独跑或交替跑，四个族可以轮流跑、共享一个知识库（第 7 节的六种模式）。本页原名 `rsi_logistic_room_1030_single_bimanual.md`（2026-12-10 改名），最初只有两个抓取族。

| 任务族 | 场景 | 平台上的物体 | 任务 | 目标 | 池（诊断 / 验收 / 封存） |
|---|---|---|---|---|---|
| `gso_single_grasp` | `logistics_room_gso_single` | 20 件单手物体，没有纸箱 | 20 个 `pick_<键>` | `held(X)` + `lifted(X, 0.20, 60)`，用单手 | 60 / 200 / 200 局 |
| `gso_bimanual_lift` | `logistics_room_gso_bimanual` | 7 件双手物体加纸箱（纸箱 0.3 kg） | 8 个 `lift_<键>`，纸箱也算一个 | 同上，用双手 | 24 / 80 / 80 局 |
| `gso_single_place` | `logistics_room_gso_single_place` | 15–20 件单手物体加纸箱（现在 20 件） | 20 个 `place_<键>` | `in(X, nor_cal_box)` + `released(X)` + `on(nor_cal_box, A)`，用单手 | 60 / 200 / 200 局 |
| `gso_bimanual_place` | `logistics_room_gso_bimanual`（和双手抬同一个场景） | 同双手抬 | 7 个 `place_<键>`，纸箱没有 | 同上一行，用双手 | 21 / 70 / 70 局 |

下文把 `gso_single_grasp` 和 `gso_bimanual_lift` 叫**抓取族**，把 `gso_single_place` 和 `gso_bimanual_place` 叫 **place 族**。第 1–6 节和第 8 节建场景、做检查，第 7 节跑 RSI，第 9、10 节是改动和排错。

- **判定**：每局最后 5 秒内每 0.1 s 检查一次，每次都要成立（`hold_s` 2 / `judge_s` 5）。
- **每局的起点**：平台上所有物体重新随机摆放（`shuffle_others`），目标中心离最近台边不超过 0.35 m；机器人离目标 0.5–4 m，朝向是正对目标再加 −80° 到 80° 的随机偏角。同一个种子的起点总是一样。
- **place 的目标**：物体在纸箱里、没有手碰着它、纸箱还在平台上，三条在最后 5 秒都成立。怎么放进去不限，松手时物体离箱底的高度只记在局记录的 `release_height_m`：只记手带着物体移动了至少 5 cm 之后的那次松手，没拿起来的碰触、松手后手又蹭到物体都不改这个数。
- **place 的起点**：纸箱中心离最近台边 0.18–0.31 m、长边顺着台边，纸箱和这条台边之间不放别的物体（`front_clear`）；双手族另要求抱的两侧各空出 0.18 m。
- **池**：每个任务诊断 3 局、验收 10 局、封存 10 局，上表是各族的总数；角色只看得到诊断池。
- **起点技能**：两个抓取族的族文件写的是主技能库（`sandbox.seed` null），模式 1–3 不加 `--seed` 时从它起步；模式 4、5 用自己的族文件，从空的 `scripts/rsi/seeds/atomic` 起步；模式 6 给 `init` 加 `--seed`，四族都从空的技能包起步。两个 place 族的族文件直接写 `sandbox.seed` 为 `scripts/rsi/seeds/atomic`，从空的技能包开始。加 `--seed` 建沙盒时（`sandbox.py` 或 `alternate.py init`），沙盒里族文件的 `skills_note`、`about` 和方案第 2 节 **The seed** 一条会改成这个种子的说明，主仓库的文件不动（2026-12-10）。
- **方案文件**：`scripts/rsi/plans/gso_single_grasp.md` 和 `gso_bimanual_lift.md`，只写和 `gso_grasp.md` / `gso_bimanual.md` 不同的地方；place 是 `gso_single_place.md` 和 `gso_bimanual_place.md`。
- **现状（2026-12-10）**：两个 place 族做了场景、任务族、起点检查和冒烟（第 2–6、8 节）。四族轮流的驱动、知识库和两个报告页已写完，做过四族的桩冒烟（7.9，模式 6）；真实的四族 RSI 没有跑过。同一天对模式 6 的代码做了一次 bug 检查，改了 12 处，另改了 `try.py` 默认用的 GPU（TODO 62.9c，`scripts/rsi/rules.md` 第 37 版），本文按改后的行为写。第 7 节的模式 1–5 只用两个抓取族；两个 place 族只在模式 6 里跑。

## 0. 每个新终端先执行

```bash
export LOCOMANI_WORKSPACE=$HOME/workspace   # 只在没有 /workspace 的机器上（如 SRA0889）
. scripts/paths.sh
export TMPDIR=$LOCOMANI_TMP NUMPY_MADVISE_HUGEPAGE=0 OMP_NUM_THREADS=2
export RSI_GPUS=0 RSI_PROCS=6 RSI_SIM_SLOTS=6
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0
PY=$VENV_SIM_PY
```

前提同 [1030 runbook](rsi_logistic_room_1030.md) 第 0 节：物体网格已装好，`assets/scene/logistics_room_box_v1/` 已用 `git lfs pull` 取到。`RSI_GPUS=0` 必须设：不设时内环、验收门和封存集的仿真分片会派到 GPU 1，SRA0889 上那是核显，分片直接退出且账本里不报错。角色自查用的 `try.py` 不设时只用 GPU 0，设了就照 `RSI_GPUS`，也可以用 `--gpus` 另给。

## 1. 重建目录

```bash
$PY scripts/gso_catalog.py
```

做什么：按人工选择 `assets/mujoco_scanned_objects/hand_choices.json` 重建 `catalog.json`（人工选择在 1030 runbook 第 1 节的 `gso_gallery.py --serve` 页上点）。挑选页和建场景都只读这份目录。

得到什么：`counts` 是 `single 283, bimanual 108`，和仓库里的 `catalog.json` 一致。

## 2. 挑物体

```bash
$PY scripts/gso_gallery.py --pick --serve      # 打开 http://127.0.0.1:8765/pick.html
```

做什么：打开挑选页，三个标签页：**单手**正好 20 件、没有纸箱；**双手** 5–9 件，纸箱自动加上；**单手放置**（`single_place`）15–20 件单手物体，纸箱自动加上。只列这一种类、训练划分的物体，点卡片就选上或取消。

每点一下就存进 `assets/mujoco_scanned_objects/scene_picks.json`（进仓库），服务端按建场景的规则试摆一次，右侧画出平台俯视图；摆不下就写出是哪几件。页头的 seed 是摆放种子。改了代码要重启服务。

## 3. 建场景、出预览图

```bash
$PY scripts/gso_preview.py --picks single bimanual single_place
```

做什么：对三个场景各跑一遍 `prepare_logistics_scene.py <目录> --robot mars --rsi --picks single|bimanual|single_place`，再沉降、落地测试、lint（必须 0 错误）、用 `gso_family.py` 写任务族，最后渲染 MuJoCo 预览图。按文件里的 seed 摆放（`--place-seed N` 可换），放不下就依次换种子试，最多 20 次；都不行就报出物体名退出，回第 2 节换物体。已存在的场景目录原样复用，要重建就先删掉它。

得到什么（每个场景约 10 s）：
- 场景目录 `outputs/scene_discovery/logistics_room_gso_single/`、`logistics_room_gso_bimanual/` 和 `logistics_room_gso_single_place/`，都注册在 `configs/scenes.yaml`。
- 预览图 `outputs/gso_preview/logistics_room_gso_*.png`。
- 任务族 `scripts/rsi/families/gso_single_grasp.json` + `gso_single_grasp_tasks.jsonl`，`gso_bimanual_lift.json` + `gso_bimanual_lift_tasks.jsonl`；双手场景同时写 `gso_bimanual_place.json` + `gso_bimanual_place_tasks.jsonl`（7 个任务），单手放置场景写 `gso_single_place.json` + `gso_single_place_tasks.jsonl`（20 个任务）。场景目录是复用的时候，任务族也照样重写。

## 4. 起点检查与可行性探针

```bash
PYTHONPATH=src $PY scripts/gso_start_check.py scripts/rsi/families/gso_bimanual_lift.json --out outputs/gso_preview/starts_gso_bimanual_lift.json
PYTHONPATH=src $PY scripts/gso_start_check.py scripts/rsi/families/gso_single_grasp.json --out outputs/gso_preview/starts_gso_single_grasp.json
PYTHONPATH=src $PY scripts/gso_start_check.py scripts/rsi/families/gso_single_place.json --out outputs/gso_preview/starts_gso_single_place.json
PYTHONPATH=src $PY scripts/gso_start_check.py scripts/rsi/families/gso_bimanual_place.json --out outputs/gso_preview/starts_gso_bimanual_place.json
$PY scripts/scene_feasibility.py --scene outputs/scene_discovery/logistics_room_gso_single/scene_meta.json --tasks scripts/rsi/families/gso_single_grasp_tasks.jsonl --out outputs/gso_preview/feasibility_single.json
```

做什么：
- **起点检查**：每个任务用 20 个 seed 按池的方式抽起点，打印每个任务抽到几个；有任务一个都抽不到就退出码 1。只用 CPU，几秒钟。
- **可行性探针**：只作参考，不挡流程（同 1030 runbook 第 4 节）。

得到什么：最后一行 `{"family": ..., "stuck": []}` 和 `--out` 的 JSON。有任务抽不到起点时，回第 2 节去掉占地大的物体，删掉场景目录重建。

place 族（2026-12-09 实测）：`gso_single_place` 20 个任务都是 20 / 20，一件物体都没删；`gso_bimanual_place` 7 个任务是 8–11 / 20（抱的两侧要留空，抽不到的种子池会跳过）。单手放置场景的规则是每个任务 20 个种子里至少抽到 6 个，不够就从占地最大的物体删起（最少留 15 件）；双手场景不删物体，只汇报。

## 5. 检查代码

```bash
make test TESTS="tests/test_gso_scene_pick.py tests/test_gso_family.py tests/test_gso_place.py tests/test_gso_catalog.py tests/test_gso_gallery.py tests/test_gso_preview.py tests/test_rsi_knowledge.py tests/test_rsi_knowledge_transfer.py tests/test_rsi_alternate.py tests/test_rsi_alternate_multi.py tests/test_rsi_knowledge_multi.py tests/test_rsi_report_multi.py tests/test_rsi_verdict.py tests/test_rsi_merge.py tests/test_rsi_compose_program.py tests/test_rsi_no_progress.py tests/test_rsi_hit_rate.py tests/test_gso_one.py tests/test_rsi_joint.py tests/test_rsi_sandbox_fixes.py tests/test_rsi_mode6_fixes.py tests/test_rsi_pack_stage.py tests/test_rsi_try.py tests/test_rsi_records.py tests/test_scene_past.py"; echo "exit $?"
```

做什么：跑这条线的单元测试（挑选和试摆、任务族、知识库和跨族迁移、交替驱动、三族以上的驱动 / 知识库 / 报告、合并和判决、模式 4 / 5、沙盒和 `--seed` 的起点说明、模式 6 的 bug 修复、按阶段比较的验收门、`try.py`、假设的判定、PAST 的期望）。约 1 分钟，退出码 0。

## 6. 冒烟一局（不是 RSI）

```bash
$PY scripts/gso_pack_check.py --family gso_single_grasp --task pick_gso_0016
$PY scripts/gso_pack_check.py --family gso_bimanual_lift      # 第一个任务：纸箱
$PY scripts/gso_pack_check.py --family gso_single_place --task place_gso_0155            # 可加 --seed N 换起点
$PY scripts/gso_pack_check.py --family gso_bimanual_place --task place_gso_0889 --seed 40
```

做什么：按任务族建世界，按池的方式抽一个起点，跑主库 `plan_for(task)` 的计划，按最后 5 s 判定。不进沙盒、不建池、不过验收门。每局 4–12 s，另加约 15 s 载入。

得到什么：`outputs/gso_pack_check/<族>/<任务>_s<seed>.json` 和 `.npz`；最后一行带 `failure_class=`，目标里有容器时带 `stage_name=`，place 局带 `release_height_m=`。两个抓取族：链能跑通，但目标不成立，主库单手只抬 0.10 m、双手只抬 0.15 m，抬到 20 cm 要靠内环学。

两个 place 族的主库冒烟（2026-12-09；主库的放入只用来回答“箱口够不够得到”，place 族跑 RSI 是从空的技能包开始）：

| 族 | 局数 | 目标成立 | 到过箱口上方 / 进过箱 | 只拿起过 | 没拿起 |
|---|---|---|---|---|---|
| `gso_single_place` | 40（20 个任务各 1 局，另 4 件物体各 5 个起点） | 9 | 2 | 23 | 6 |
| `gso_bimanual_place` | 21（7 个任务各 3 个起点） | 0 | 2 | 15 | 4 |

- **单手**：箱口够得到。成立的 9 局里，从纸箱最近的台边伸手（纸箱离台边 0.25–0.31 m）和隔着平台伸手（0.57–0.69 m）的都有；松手时物体底面在箱底上方 0.31–0.45 m（箱沿高 0.32 m），是在箱沿高度或以上松手掉进去的。失败主要在抓取和抬起后的交接（`pull_back`），不在放入；另有 5 局在拿着物体转身或走的时候丢了（其中 2 局物体从夹爪里弹飞）。
- **双手**：放入计划在走到箱边的 16 局里都找到了站位（纸箱离台边 0.20–0.30 m）。15 局抱起后在走向纸箱的途中掉了（其中 1 局正好掉进箱里，最后 5 s 只成立 22 / 50），5 局没抱稳，1 局一直抱到箱边、两手伸到箱口上方并放低 29 cm，但松手后物体还夹在两手之间。
- 主库原来有一个错：场景里没有静态物体时，单手放入失败后把物体放回原处会报 `ValueError: operands could not be broadcast together`（`skills/clearance.py` 的 `sweep`），上面单手 40 局里有 10 局是这样结束的。这些局在报错之前就已经失败了，不影响上表。2026-12-10 已修（`a87d99ce`：没有静态物体时 `sweep` 返回 `None`），上表的数字是修之前跑的。

## 7. 跑内环：六种模式

| 模式 | 做什么 | 知识 | 代码 |
|---|---|---|---|
| 1 | 单手 `gso_single_grasp` 单独跑（7.1） | 开跑前不带知识，跑完建库 | 自己的沙盒 |
| 2 | 双手 `gso_bimanual_lift` 单独跑（7.2） | 同上 | 同上 |
| 3 | 两个抓取族交替，一个迭代是单手一轮加双手一轮（7.3） | 一个共享知识文件 | 各自的沙盒；`init --sync` 时互相合并代码 |
| 4 | 只选一件物体的抓取任务族 `gso_one_<键>`（7.7） | 不带知识，跑完不建库 | 从空的 `seeds/atomic` 开始 |
| 5 | 两个抓取族的 28 件物体一起的任务族 `gso_joint`，每批先单手后双手（7.8） | 同模式 4 | 一个技能包，从空的 `seeds/atomic` 开始 |
| 6 | 四个任务族轮流：单手抓、双手抬、单手放、双手放，一个迭代每族一个回合（7.9） | 一个共享知识文件，条目带任务和手型 | 各自的沙盒，都从空的 `seeds/atomic` 开始；不同步代码 |

选哪一种：只看一个抓取族用模式 1 或 2；看两个抓取族互相借知识用模式 3；模式 4、5 是给模式 1–3 作对照的基线；四个任务一起进化、共享知识用模式 6。模式 1–5 都只跑抓取族，place 族没有单独跑的小节：要单独跑一个 place 族，按 7.1 把任务族换成它（它的族文件自己从空的技能包起步）；这样单独跑还没有试过，模式 6 里每族的回合用的是同一条 `loop.py run`。

知识库：条目都在 `knowledge.jsonl`，每条带 `tag`（`single` 或 `bimanual`）和 `task`（`grasp` 或 `place`，取族文件的 `knowledge_task`，没写就是 `grasp`）。内环每轮在 Reviewer 之前把整个库写成 `KNOWLEDGE.md`，每条下面标出条件在现任哪些诊断局上成立；Reviewer 和 Engineer 读它，技能代码不能读。条目状态按引用记录 `usage.jsonl` 算出 `tested`、`candidate`、`doubtful`；条件只在本方已做成的局上成立的是 `resolved`。只更新引用记录用 `knowledge.py usage <沙盒> <任务族>`（不调用模型）。模式 3 和 6 另有：只翻一局的机制以 `thin` 进库；现任一局没赢、验收门接受的候选自己赢了局时，为这个包写一条设计说明（`kind: design`，每族最多一条；place 族按阶段被接受、但还没有成立局的包不写）；每轮在 Prober 之前挑一条别的族的条目移植进自己的包试一次，结论是 `transfers`、`not_transferable` 或 `port_failed`。库里有 place 条目或读的族是 place 族时，`KNOWLEDGE.md` 按任务和手型分节，离读的族近的排在前面：自己这一组、同手型的另一种任务、同任务的另一种手型、其余。

沙盒只导出已提交的代码，开跑前先确认：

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

做什么：建沙盒、抽池，在后台跑内环直到终止。`--fresh` 让沙盒不带知识库和经验库。场景目录必须在本机 `outputs/scene_discovery/` 下；技能代码里不能出现物体名字（规则第 30 条）。
- **池**：每个任务诊断 3 局、验收 10 局、封存 10 局，各族的总数见页首的表。池种子（诊断 / 验收 / 封存）：单手抓 9000000 / 9100000 / 9200000，双手抬 9500000 / 9600000 / 9700000，单手放 11000000 / 11100000 / 11200000，双手放 11500000 / 11600000 / 11700000。要改局数就重写任务族（可以只给其中几项），提交后再建沙盒：

```bash
PYTHONPATH=src $PY scripts/rsi/gso_family.py outputs/scene_discovery/logistics_room_gso_single --per-task diag=3 accept=10 sealed=10
```

- **终止条件**：验收池上赢到 95 %、跑满 20 小时、做满 5 轮、验收门调用满 12 次，或连续 2 轮没有候选过验收门第一阶段（`stop_no_progress: 2`，命令行 `--stop-no-progress N` 优先，0 关），先满足哪条就停；正常停下后自动跑封存集（7.4）。连续两次验收门调用因哨兵漂移作废时异常停（退出码 3，第 10 节）。只想先试一轮，加 `--max-iters 1`。
- **合成候选**：族文件写了 `compose: program`，三份草稿先由程序三方合并进现任，合并干净就直接送验收门；有冲突或没有正草稿时才调 Composer。`--compose llm` 改回每轮都调 Composer。

得到什么：账本 `$S1/outputs/scene_rsi_20261016/gso_single_grasp/loop/ledger.jsonl`。`stop` 行写停下的原因，后面的 `sealed` 行记封存集的结果（输出在 `loop/sealed.log`）；`gate` 行的 `result.per_task` 是按任务的回归检验，只报告、不是拒绝理由。`loop/hit_rate.json` 和 `status` 最后一行是各角色的命中率漏斗。

跑完建库并提交；第三条只在没有 `sealed` 行（异常停、pause 后续跑）或 `missing` 非空时补跑：

```bash
PYTHONPATH=src $PY scripts/rsi/knowledge.py build $S1 gso_single_grasp
git -C scripts/rsi add knowledge && git commit -m "knowledge: gso_single_grasp entries"
cd $S1 && $PY scripts/rsi/sealed.py gso_single_grasp; cd -
```

做什么：
- `build` 从账本和场景图记录（`.past.jsonl`）抽出机制，每个机制调用一次模型写条件、失败特征和修法，按每件物体上的证据定 `generality`（`multi_object`、`single_object`、`contested` 或 `thin`）。条目替换这个任务族在主仓库 `scripts/rsi/` 下 `knowledge/knowledge.jsonl` 里以前的条目，`tag` 自动判。证据没变的机制直接沿用上次结果；条目格式改过后第一次建库不沿用。约每个机制 1 USD，共 10–15 分钟，日志在 `knowledge/build/gso_single_grasp.md`。
- 提交之后，以后的沙盒才能导出这些条目。
- `sealed.py` 在封存集上跑种子和最终现任（加 `--all` 补中间每一版），已写的局跳过，见 7.4。

**7.2 模式 2：双手单独跑**

把 7.1 里的 `gso_single_grasp` 都换成 `gso_bimanual_lift`，沙盒目录换成 `gso-bimanual-a`。

**7.3 模式 3：单手抓和双手抬交替**

先冒烟一个迭代（可选，不调用模型，但占一张 GPU，约 5–10 分钟）：

```bash
R0=$LOCOMANI_WORKSPACE/code/rsi-scene/gso-alt-smoke
python3 scripts/rsi/alternate.py init $R0 gso_single_grasp gso_bimanual_lift
CUDA_VISIBLE_DEVICES=0 $PY scripts/rsi/alternate.py run $R0 --iters 1 --loop-args "--stub" --stub-knowledge > $R0/run.log 2>&1
$PY scripts/rsi/alternate.py status $R0      # blocked: no；最后一条事件 "why": "1 iterations done"
rm -rf $R0
```

做什么：角色和建库用桩，诊断池和 Prober 是真实仿真，只查链路通不通。桩的验收门记 `void`，所以 `--iters` 给 2 以上时两族都会在第 3 个迭代开头以 `no progress:` 停。要冒烟代码同步，`init` 加 `--sync`，两次同步都应是 `the merge changes nothing`。

要冒烟迁移测试，在上面的 `init` 之后、`run` 之前复制一份旧运行的库进来（新运行的库是空的，没有 `port` 这一步）：

```bash
cp $LOCOMANI_WORKSPACE/code/rsi-scene/gso-alt-atomic-20261202/knowledge/knowledge.jsonl $R0/knowledge/
```

桩的结论总是 `not_transferable`，只有先跑的单手有迁移测试；看账本的 `port` 行和沙盒里的 `loop/iter_00/port.json`。

正式运行：

```bash
R=$LOCOMANI_WORKSPACE/code/rsi-scene/gso-alt-a
python3 scripts/rsi/alternate.py init $R gso_single_grasp gso_bimanual_lift
CUDA_VISIBLE_DEVICES=0 nohup setsid $PY scripts/rsi/alternate.py run $R --iters 5 --max-hours 20 > $R/run.log 2>&1 &
$PY scripts/rsi/alternate.py status $R                                  # 看进度
```

从种子技能包重新开始（不用之前 RSI 学到的技能），`init` 加 `--seed`，其余命令不变：

```bash
R=$LOCOMANI_WORKSPACE/code/rsi-scene/gso-alt-seed
python3 scripts/rsi/alternate.py init $R gso_single_grasp gso_bimanual_lift --seed scripts/rsi/seeds/gso_picked_start
CUDA_VISIBLE_DEVICES=0 nohup setsid $PY scripts/rsi/alternate.py run $R --iters 5 --max-hours 20 > $R/run.log 2>&1 &
```

模式 1 / 2 从种子开始用 `sandbox.py $S <任务族> --fresh --seed scripts/rsi/seeds/gso_picked_start`。

做什么：
- `init` 建两个 `--fresh` 沙盒 `$R/a`（单手）、`$R/b`（双手）和空的共享知识目录 `$R/knowledge`。
- `run` 先单手后双手，各做半轮，两个半轮算一个迭代。每个半轮把共享知识复制进这一方的沙盒，跑一轮内环（`loop.py run --max-iters 1`），再用整本账本重建这一方的条目（`build --other`）。
- **代码同步**默认关，两族只共享知识；`init` 加 `--sync` 才同步，之后续跑不用再给，`status` 第一行写 `code sync on` 或 `off`。同步时把这一方的现任三方合并进对方的现任：两边改了同一处就失败，冲突写进 `sync.jsonl`，下个半轮再试；合并没有改动就跳过；否则先跑合并包的 `skills/test_*.py`，再在对方验收池上过不变差验收门（`gate.py --non-inferior`），少赢不超过多赢就成为对方的新现任。
- 终止条件，满足任一条就停：跑完 `--iters` 个迭代；跑满 `--max-hours`（默认 20，只算驱动实际在跑的时间；只在半轮开始前检查，正在跑的半轮连同它的建库会跑完）；两边都在验收池上赢到 `--stop-rate`（默认 0.95）。只有一方赢到时这一方停下，另一方接着跑。每一族还会因连续 2 轮无进展自己停（7.1）。
- 一方的内环或同步验收出错时，整个运行停下，`run.log` 最后一行写原因（第 10 节）；修好后再跑同一条 `run` 命令，从停下的那一步接着跑。想多跑几个迭代，用更大的 `--iters` 再跑同一条 `run`。给每次 `loop.py run` 加参数用 `--loop-args`，例如 `--loop-args "--candidates 3"`。同一个运行目录同时只能有一个驱动。

得到什么：`$R/knowledge/knowledge.jsonl`（两边的条目）、`sync.jsonl`（只在 `--sync` 的运行里有）、`$R/logs/`（每个半轮的日志和结束后的封存集日志）；`alternate.json` 的 `sealed` 记两族封存集的结果。一个迭代约 2 小时。

跑完把知识发布到主仓库（提交由你来做；最终代码要不要用 `writeback.py` 写回主库，由你决定）：

```bash
python3 scripts/rsi/alternate.py publish $R
git -C scripts/rsi add knowledge && git commit -m "knowledge: gso single / bimanual alternating run"
```

**7.4 跑完之后：封存集和视频**

六种模式都一样。下面按模式 3 写（`$R/a` 单手、`$R/b` 双手）；模式 1、2、4、5 换成各自的沙盒（`$S1`、`$S4`、`$S5`），只跑对应的一行（模式 4 的任务族是 `gso_one_<键>`，模式 5 是 `gso_joint`）；模式 6 是四个沙盒 `$R/a`–`$R/d`，每族一行（7.9）。命令都在主仓库根目录下跑，先执行第 0 节。

封存集在运行正常结束时已自动跑过（`--all`）：模式 3 看 `alternate.py status $R` 的 `sealed:` 行，其他模式看账本最后的 `sealed` 行。没有这条记录或 `missing` 非空时手工补跑，已跑完的版本会跳过：

```bash
R=$LOCOMANI_WORKSPACE/code/rsi-scene/gso-alt-a
H=outputs/scene_rsi_20261016_hidden
(cd $R/a && nohup setsid $PY scripts/rsi/sealed.py gso_single_grasp --all > sealed.log 2>&1 &)
(cd $R/b && nohup setsid $PY scripts/rsi/sealed.py gso_bimanual_lift --all > sealed.log 2>&1 &)
tail -n 4 $R/a/sealed.log $R/b/sealed.log      # 末尾打印出 summary（最后一项 bucket1）就跑完了
```

做什么：在封存集（单手 200 局、双手 80 局）上跑种子和最终现任，`--all` 再跑中间每一版现任。两条可以同时跑，关了终端也不停。

得到什么：`$R/a/$H/gso_single_grasp/sealed/summary.json`（双手在 `$R/b/$H/gso_bimanual_lift/sealed/`）：每一版的 `ok`、`n`、置信区间和 `per_task`，`final` 是最终版本的目录名，`final_vs_seed` 是它和种子的配对比较。只跑最终和种子时单手约 6 分钟、双手约 2 分钟；`--all` 两条同时跑 20–40 分钟。

MuJoCo 视频（等封存集跑完）：

```bash
VA=$(python3 -c "import json;print(json.load(open('$R/a/$H/gso_single_grasp/sealed/summary.json'))['final'])")
VB=$(python3 -c "import json;print(json.load(open('$R/b/$H/gso_bimanual_lift/sealed/summary.json'))['final'])")
$PY scripts/rsi/report/evolution_media.py --sandbox $R/a --family gso_single_grasp --out outputs/scene_rsi_20261016/gso_single_grasp_media --only task --versions final --rounds $R/a/$H/gso_single_grasp/sealed/$VA
$PY scripts/rsi/report/evolution_media.py --sandbox $R/b --family gso_bimanual_lift --out outputs/scene_rsi_20261016/gso_bimanual_lift_media --only task --versions final --rounds $R/b/$H/gso_bimanual_lift/sealed/$VB
```

做什么：每个任务一段视频，用最终版本在封存集上的局：有成功局取最短的一局，否则取最短的失败局。

得到什么：`--out` 下 `final_NN_<任务>.mp4`（单手 20 段、双手 8 段）、`tasks_final.json`（最终版本成功时 `final_ok` 为 true）、`media.json` 和 `previews/`。各不到 1 分钟。

同一批视频的 Unreal 版（关卡要先按第 8 节建好；编辑器已开着就跳过第一行）：

```bash
systemd-run --user --scope -p MemoryMax=24G bash scripts/start_unreal.sh --gpu 0
PYTHONPATH=src "$BRIDGE_PY" scripts/rsi/report/report_unreal.py all --media outputs/scene_rsi_20261016/gso_single_grasp_media --out outputs/scene_rsi_20261016/gso_single_grasp_media_unreal
PYTHONPATH=src "$BRIDGE_PY" scripts/rsi/report/report_unreal.py all --media outputs/scene_rsi_20261016/gso_bimanual_lift_media --out outputs/scene_rsi_20261016/gso_bimanual_lift_media_unreal
bash scripts/stop_unreal.sh
```

做什么：把每段的那一局回放进对应关卡，沿 MuJoCo 版同一条机位轨迹拍。关卡哈希和场景 XML 对不上时拒绝渲染，先跑第 8 节重建关卡。渲染时不要同时跑封存集这类重任务：CPU 占满时编辑器会被守护脚本杀掉。

得到什么：`--out` 下每段 `<名字>.mp4`、海报 `.jpg`、`previews/`、逐帧 `<名字>/panel0/`，以及 `compare_*.jpg`（Unreal 和 MuJoCo 同一时刻上下对照，先看它确认对齐）。单手 20 段约 8 分钟，双手 8 段约 4 分钟；逐帧 JPG 两边共约 2.3 GB。

可选：把成功的 Unreal 视频挑进每个任务族一个目录：

```bash
for F in gso_single_grasp gso_bimanual_lift; do
  M=outputs/scene_rsi_20261016/${F}_media; O=outputs/scene_rsi_20261016/${F}_unreal_success; mkdir -p $O
  for N in $(python3 -c "import json,os;[print(os.path.basename(r['video'])) for r in json.load(open('$M/tasks_final.json')) if r['final_ok']]"); do
    cp ${M}_unreal/$N $O/$N
  done
done
```

2026-11-25 之前渲染的片开头有 6 秒字幕卡，把 `cp` 换成 `ffmpeg -v error -y -i ${M}_unreal/$N -vf "trim=start_frame=150,setpts=PTS-STARTPTS" -c:v libx264 -crf 18 -pix_fmt yuv420p -an $O/$N` 剪掉。

这些片都不是压缩预览。要发给别人、给播放链接或打包下载，先用 `src/locomani/pipeline/video_preview.py` 压成每个不超过 500,000 字节的预览，见[视频导出](rendering.md#video-export)。

场景图（PAST）页面，每局一页 HTML（`VA`、`VB` 同上）：

```bash
bash scripts/rsi/report/past_view_all.sh $R/a/$H/gso_single_grasp/sealed/$VA --scene outputs/scene_discovery/logistics_room_gso_single --out outputs/scene_rsi_20261016/past_view/gso_single_grasp_sealed_final
bash scripts/rsi/report/past_view_all.sh $R/b/$H/gso_bimanual_lift/sealed/$VB --scene outputs/scene_discovery/logistics_room_gso_bimanual --out outputs/scene_rsi_20261016/past_view/gso_bimanual_lift_sealed_final
xdg-open outputs/scene_rsi_20261016/past_view/gso_single_grasp_sealed_final/index.html
```

做什么：把每一局的 `.past.jsonl` 画成一页自包含的 HTML，加一个索引页；页面的读法见 [rsi.md](rsi.md) 第 5.4 节。`--scene` 必须给，不给就用默认的公寓场景。`--lang zh` 出中文页，`--no-frames` 不画帧（不用 GPU，快很多）；没有 `.npz` 的目录（验收池的 `gate/<版本>/candidate/`、Prober 的 `loop/iter_NN/probe/<假设>/`）只能加 `--no-frames`。单看一局或成败对比用 `scripts/rsi/report/past_view_en.py`。

得到什么：`--out` 下每局一个 `<局名>.en.html` 和 `index.html`。单手 100 局约 3 分钟、70 MB。

**7.5 两个抓取族共享的代码：`skills/grasp_common.py`**

`src/locomani/tasks/scene/skills/grasp_common.py` 放两族共用的纯函数：按目标判抬升和补抬，以及从碰撞壳体截面量抓取宽度；策略常数留在 pick.py / grasp_program.py / bimanual.py 里传进去。Engineer 可以改它、加纯函数，但整个包的 `skills/test_*.py`（含另一方的）必须过（规则第 41 条）。这个文件只在主技能库里有：从 `scripts/rsi/seeds/gso_picked_start` 或空的 `scripts/rsi/seeds/atomic` 起步的沙盒一开始没有它，模式 4、5、6 起步时也就没有这一节说的共享代码。

**7.6 跑完之后：HTML 报告**

六种模式都能用。下面按模式 3 写；模式 1 / 2 / 4 / 5 只有一个沙盒（`$S1`、`$S4`、`$S5`）：把 `$R/a`、`$R/b` 和报告命令里的 `$R` 都换成它，只跑对应任务族的那一行；模式 6 有四个沙盒，第 3、4 步每族一行（7.9）。

第 1 步，新终端先执行第 0 节，再指定运行目录：

```bash
R=$LOCOMANI_WORKSPACE/code/rsi-scene/gso-alt-seed     # 换成这次运行的目录
H=outputs/scene_rsi_20261016_hidden
```

第 2 步，确认 RSI 已经结束：

```bash
$PY scripts/rsi/alternate.py status $R                         # 模式 3 / 6：最后一条事件是 "step": "end"，blocked: no
(cd $S1 && $PY scripts/rsi/loop.py status gso_single_grasp)    # 模式 1 / 2：最后一行是 "step": "stop"
pgrep -af 'rsi/(alternate|loop|sealed)\.py'                    # 应当没有输出
```

还在跑时不要做第 3 步。`blocked: yes` 或 `run.log` 最后一行是错误，说明运行中途停了，按第 10 节查完再跑同一条 `run` 命令。

第 3 步，封存集：`alternate.py status $R` 的 `sealed:` 行有每一族的结果就跳到第 4 步；没有或 `missing` 非空时补跑：

```bash
(cd $R/a && nohup setsid $PY scripts/rsi/sealed.py gso_single_grasp --all > sealed.log 2>&1 &)
(cd $R/b && nohup setsid $PY scripts/rsi/sealed.py gso_bimanual_lift --all > sealed.log 2>&1 &)
```

第 4 步，确认封存集跑完，每一版都有局数，`missing` 为空：

```bash
tail -n 2 $R/a/sealed.log $R/b/sealed.log
python3 -c "import json;d=json.load(open('$R/a/$H/gso_single_grasp/sealed/summary.json'));print(d['final'],{k:'%d/%d'%(v['ok'],v['n']) for k,v in d['versions'].items()},'missing',d['missing'])"
python3 -c "import json;d=json.load(open('$R/b/$H/gso_bimanual_lift/sealed/summary.json'));print(d['final'],{k:'%d/%d'%(v['ok'],v['n']) for k,v in d['versions'].items()},'missing',d['missing'])"
```

第 5 步，出报告并打开：

```bash
python3 scripts/rsi/report/run_report.py $R
xdg-open $R/rsi_report.html
```

做什么：只读运行自己的记录，不跑仿真、不调用模型，几秒钟出一页英文 HTML。`--family F` 只出某个任务族（可重复），`--out FILE` 换输出位置。没跑封存集也能出，Table 2 的位置写着要跑的命令，补跑后再出一次就完整了。

得到什么：`$R/rsi_report.html`（模式 1 / 2 / 4 / 5 在沙盒下）：
- **Table 1.n / 2.n**：每个任务族一张，每一列是一轮结束时的现任在验收池 / 封存集上按物体的成绩，列标 accepted、synced 或 kept；表下逐轮写验收门的结论和停下的原因。
- **Table 3**：每一轮每一步的墙钟分钟数、模型调用次数、token 和费用，最后一行 Run total。
- **Table 4**：每轮的小计，各任务族并排。
- **Table 5**（只在有 place 族的运行里）：按手型各一张，每件物体在 grasp 族和 place 族最终现任上的验收成绩，place 另列出各进度阶段的局数；某一族没有这件物体的任务时是横线。

第 6 步（模式 3 和 6），出知识共享页并打开：

```bash
python3 scripts/rsi/report/knowledge_report.py $R
xdg-open $R/rsi_knowledge_sharing.html
```

得到什么：`$R/rsi_knowledge_sharing.html`，同样只读记录。依次是两族每一轮现任的成绩和来路、两条共享渠道（知识库和代码同步）存在哪里、库里每个条目（种类、状态、引用次数、迁移结论）、每次跨族引用和它的结局、每次代码同步、每次迁移测试，以及设计说明。没开 `--sync` 的运行里代码同步一栏写 Off。三族以上的运行多一张 Table 7（知识流向）：行是读条目的族，列是写条目的族，格子里是引用次数、其中随候选过了验收门的次数、迁移测试的次数和迁移成功的次数。例子见 [gso-alt-seed 的知识共享页](handoff/knowledge-sharing-gso-alt-seed-20261125.html)。

**7.7 模式 4：只选一件物体的基线（`scripts/rsi/gso_one.py`）**

只学、只测一件物体，技能包从空的 `scripts/rsi/seeds/atomic` 开始（只有原子技能），跑完不建库；拿来和模式 1 / 2 里这件物体的成绩比。物体只能从两个抓取族的场景（`logistics_room_gso_single`、`logistics_room_gso_bimanual`）里选，只做抓取，不做放置；其余物体照样留在平台上当障碍；单手场景的物体按 `gso_single_grasp` 判，双手场景的按 `gso_bimanual_lift` 判。

第 1 步，看候选：

```bash
python3 scripts/rsi/gso_one.py list
W=$LOCOMANI_WORKSPACE/code/rsi-scene H=outputs/scene_rsi_20261016_hidden
python3 scripts/rsi/gso_one.py list --sealed $W/gso-single-seed-20261130/$H/gso_single_grasp/sealed/summary.json $W/gso-bimanual-atomic-20261130/$H/gso_bimanual_lift/sealed/summary.json
```

做什么：每个候选一行：物体键、任务族、任务、尺寸（cm）、质量（kg）和物体名。`--sealed` 每给一个 `summary.json` 加一列，写那次运行最终版本在这件物体上的封存成绩。上面两个文件是 11-30 的两次运行（单手从 `gso_picked_start` 起跑，双手从空种子起跑），每件物体只有 10 个封存起点；模式 4 的封存集是另外 100 个起点，所以只比成功率，不逐局比。

第 2 步，写这件物体的任务族并提交（`gso_0016` 马克杯、`nor_cal_box` 纸箱和 `gso_0154` 锤子已在仓库里，选它们就跳过）：

```bash
K=gso_0016                                     # 换成第 1 步选的物体键
python3 scripts/rsi/gso_one.py make $K
git -C scripts/rsi/families add gso_one_$K.json gso_one_${K}_tasks.jsonl
git commit -m "rsi: one-object family gso_one_$K (mode 4)"
```

做什么：从父任务族推出 `gso_one_$K`，写进 `scripts/rsi/families/`，同一件物体每次写出来都一样：
- 唯一的任务就是父任务族里这件物体的那一行，目标、摆放和判定时间不变。
- 池：诊断 15 局、验收 80 局、封存 100 局（验收门第一阶段要 30 局，每任务 3 / 10 / 10 不够）；池种子按候选序号错开，不和别的任务族重叠。
- 终止条件写在族文件里：验收池上 95 %（76/80）、5 轮、10 小时、12 次验收门调用，或连续 2 轮无进展。
- 起点技能 `sandbox.seed` 是 `scripts/rsi/seeds/atomic`；方案文件是 `scripts/rsi/plans/gso_one_object.md`，加上对应的基础方案 `scripts/rsi/plans/gso_grasp.md` 或 `scripts/rsi/plans/gso_bimanual.md`。

第 3 步，建沙盒、跑内环：

```bash
S4=$LOCOMANI_WORKSPACE/code/rsi-scene/gso-one-$K
python3 scripts/rsi/sandbox.py $S4 gso_one_$K --fresh
cd $S4 && CUDA_VISIBLE_DEVICES=0 nohup setsid $PY scripts/rsi/loop.py run gso_one_$K > loop.log 2>&1 &
cd -
cd $S4 && $PY scripts/rsi/loop.py status gso_one_$K; cd -      # 看进度
```

做什么：同 7.1，任务族换成 `gso_one_$K`。建沙盒时打印 `sandbox spec: seed scripts/rsi/seeds/atomic`，不用加 `--seed`。只想先试一轮，加 `--max-iters 1`。

得到什么：账本 `$S4/outputs/scene_rsi_20261016/gso_one_$K/loop/ledger.jsonl`，各行同 7.1。

第 4 步，跑完之后：封存集自动跑（100 个起点，`--all`），结果在 `$S4/outputs/scene_rsi_20261016_hidden/gso_one_$K/sealed/summary.json`；没有 `sealed` 行或 `missing` 非空时补跑 `(cd $S4 && $PY scripts/rsi/sealed.py gso_one_$K --all)`。不建库。报告按 7.6 第 2–5 步做，沙盒换成 `$S4`：

```bash
python3 scripts/rsi/report/run_report.py $S4
xdg-open $S4/rsi_report.html
```

得到什么：`$S4/rsi_report.html`，表头的 Mode 是 `one object (mode 4)`，另有一行 `Object, gso_one_$K`；Table 1 / 2 只有这件物体一行和 Total 一行。

**7.8 模式 5：28 件一起、一个技能包的基线（任务族 `gso_joint`）**

两个抓取族的 28 件物体（单手场景 20 件、双手场景 8 件）放进一个任务族跑标准内环，技能包从空的 `scripts/rsi/seeds/atomic` 开始，不带知识、跑完不建库。和模式 3 不同：没有知识库；单手和双手共用一套技能代码（`plan_for` 按目标和场景几何选流程，不能按物体名）；每一批先跑单手的起点、再跑双手的，合成一份诊断，验收门在全部起点上判。

任务族文件 `scripts/rsi/families/gso_joint.json` 已在仓库里：
- `parts` 是 `gso_single_grasp` 和 `gso_bimanual_lift`，每个任务的目标、摆放和判定时间都从父任务族读，并在父任务族的场景上跑。
- 池照用父任务族的池和种子：诊断 84 局、验收 280 局、封存 280 局（单手 60 / 200 / 200，双手 24 / 80 / 80）。
- 终止条件写在族文件里：验收池上 95 %（266/280）、5 轮、20 小时、12 次验收门调用，或连续 2 轮无进展。
- 方案文件 `scripts/rsi/plans/gso_joint.md`。

第 1 步，建沙盒、跑内环：

```bash
S5=$LOCOMANI_WORKSPACE/code/rsi-scene/gso-joint-a
python3 scripts/rsi/sandbox.py $S5 gso_joint --fresh
cd $S5 && CUDA_VISIBLE_DEVICES=0 nohup setsid $PY scripts/rsi/loop.py run gso_joint > loop.log 2>&1 &
cd -
cd $S5 && $PY scripts/rsi/loop.py status gso_joint; cd -      # 看进度
```

做什么：同 7.1，任务族换成 `gso_joint`。沙盒链接两个场景，两族的验收和封存种子藏进 `outputs/scene_rsi_20261016_hidden/gso_joint/seeds.json`，角色看不到。只想先试一轮，加 `--max-iters 1`。

得到什么：账本 `$S5/outputs/scene_rsi_20261016/gso_joint/loop/ledger.jsonl`，各行同 7.1，`gate` 行的 `result.per_task` 有全部 28 个任务。

第 2 步，跑完之后：封存集自动跑（280 个起点，`--all`，先单手后双手），结果在 `$S5/outputs/scene_rsi_20261016_hidden/gso_joint/sealed/summary.json`；没有 `sealed` 行或 `missing` 非空时补跑 `(cd $S5 && $PY scripts/rsi/sealed.py gso_joint --all)`。不建库。报告按 7.6 第 2–5 步做，沙盒换成 `$S5`：

```bash
python3 scripts/rsi/report/run_report.py $S5
xdg-open $S5/rsi_report.html
```

得到什么：`$S5/rsi_report.html`，表头的 Mode 是 `28 objects, one package (mode 5)`，另有一行 `Parts, <族>`；Table 1 / 2 先列 20 件单手物体、再列 8 件双手物体，每部分一行小计。

**7.9 模式 6：四个任务族轮流、共享知识库**

四个族按 `init` 的参数顺序轮流，一个迭代每族一个回合：`gso_single_grasp`（沙盒 `$R/a`）、`gso_bimanual_lift`（`$R/b`）、`gso_single_place`（`$R/c`）、`gso_bimanual_place`（`$R/d`）。四个沙盒都从空的 `scripts/rsi/seeds/atomic` 开始，各改各的技能包，不同步代码，只共享一个知识库。族可以多于四个，沙盒依次是 `a`、`b`、`c`……；同一个族不能给两次，三族以上加 `--sync` 会报错。**真实的四族运行还没有跑过**（TODO 62.10），下面的时间和费用是估计。

先冒烟（可选，不调用模型，占一张 GPU；建四个沙盒约 1.5 分钟，三个迭代约 2 分钟，共占约 5 GB 磁盘）：

```bash
R0=$LOCOMANI_WORKSPACE/code/rsi-scene/gso-four-smoke
python3 scripts/rsi/alternate.py init $R0 gso_single_grasp gso_bimanual_lift gso_single_place gso_bimanual_place --seed scripts/rsi/seeds/atomic
CUDA_VISIBLE_DEVICES=0 $PY scripts/rsi/alternate.py run $R0 --iters 3 --loop-args "--stub" --stub-knowledge > $R0/run.log 2>&1
$PY scripts/rsi/alternate.py status $R0
python3 scripts/rsi/report/run_report.py $R0 && python3 scripts/rsi/report/knowledge_report.py $R0
rm -rf $R0
```

做什么：同 7.3 的冒烟，角色和建库用桩。空的技能包对每个目标都没有计划，每局立刻结束，所以很快。

得到什么（2026-12-10 实跑）：
- `init` 最后一行打印 `"tags": ["single", "bimanual", "single", "bimanual"]`、`"tasks": ["grasp", "grasp", "place", "place"]`、`"sync": false`。
- `status`：`blocked: no`、`code sync off`，最后一条事件 `"why": "3 iterations done"`；两个抓取族在第 3 个迭代开头以 `no progress:` 停（`stop_no_progress` 2），两个 place 族跑满 3 个迭代（它们是 3）；四条 `sealed` 事件按 a、b、c、d 的顺序，都是 `"skipped": "stub"`。
- 两个报告页都能出：`rsi_report.html` 的 Mode 是 `alternating, 4 families (mode 6)`，有 Table 5；`rsi_knowledge_sharing.html` 有 Table 7。桩没有验收局和条目，表里都是横线。
- 桩的库是空的，看不到 `KNOWLEDGE.md` 的分节。要看，在 `init` 之后、`run` 之前按 7.3 复制一份旧运行的 `knowledge.jsonl` 进 `$R0/knowledge/`，并把两个 place 族放在 `init` 的前面（先跑的族建库时会把自己那一族的旧条目换掉）：place 族沙盒里知识目录下的 `KNOWLEDGE.md` 先列同手型的抓取条目，标题是 `## One-hand pick (task grasp, tag single)` 这种写法。空技能包的局没有步骤，不算命中，所以这样也没有迁移测试。

正式运行：

```bash
git status --short scripts/rsi/   # 应为空：沙盒只导出已提交的代码
R=$LOCOMANI_WORKSPACE/code/rsi-scene/gso-four-a
python3 scripts/rsi/alternate.py init $R gso_single_grasp gso_bimanual_lift gso_single_place gso_bimanual_place --seed scripts/rsi/seeds/atomic
CUDA_VISIBLE_DEVICES=0 nohup setsid $PY scripts/rsi/alternate.py run $R --iters 8 --max-hours 40 > $R/run.log 2>&1 &
$PY scripts/rsi/alternate.py status $R                                  # 看进度
```

做什么：
- `init` 建四个 `--fresh` 沙盒和空的共享知识目录 `$R/knowledge`，并检查四个沙盒的起点技能包相同（不同就报错）。池：单手抓 60 / 200 / 200 局，双手抬 24 / 80 / 80，单手放 60 / 200 / 200，双手放 21 / 70 / 70（诊断 / 验收 / 封存）。
- `run` 每个迭代按顺序给每族一个回合：把共享知识复制进这一族的沙盒，跑一轮内环（`loop.py run --max-iters 1`），再用整本账本重建这一族的条目，建库时读其余三族的诊断局，把每个特征列标成 `all`（其余各族都有）、`some: <族>` 或 `own`。条件优先用别的族也有的列，这样别的族才能在自己的局上试它。还没有诊断局的族不算进去（它有哪些列还不知道，不当成没有）。别的族的局里多出新的列值时，本族已有的条目不重写，测试记录保留，只更新条目上“只有本族有”的标记。
- **知识**：条目带 `task` 和 `tag`。每族读到的 `KNOWLEDGE.md` 按任务和手型分节，自己这一组在最前，然后是同手型的另一种任务、同任务的另一种手型、其余（例如单手放先看单手抓的条目，再看双手放的）。每个回合在 Prober 之前最多做一次迁移测试，从其余所有族的条目里挑条件在现任失败局上成立最多的一条。
- **终止条件**，满足任一条就停：跑完 `--iters` 个迭代；跑满 `--max-hours`（只在一族的回合开始前检查，正在跑的回合连同它的建库会跑完）；四族都停了。一族赢到 95 % 或连续无进展（两个抓取族 2 轮，两个 place 族 3 轮）时只是这一族停，它的条目留在库里，其余的族接着跑。
- place 族的验收门按进度阶段比较两个版本（没拿起、拿起、到过箱口上方、进过箱、目标成立），所以还没有一局成立时也能接受把起点带得更远的改动。现任还没有一局成立时，候选的摔倒数上限是它带得更远的起点数的十分之一，掉落数上限是一半（都不低于现任的数 + 1）；现任有了成立的局之后回到现任的数 + 1。目标成立的局数比现任少的候选不接受。角色用 `try.py --ref` 自查时，place 族的对照行也按阶段写（`further` / `back`，带每个起点的阶段变化）。
- **角色的临时目录**每次运行各一套：`$LOCOMANI_WORKSPACE/tmp/rsi_scene_<运行目录名>-<沙盒>/`（这里是 `rsi_scene_gso-four-a-a` 到 `-d`），`try.py` 每个角色每个迭代 240 局的额度也记在里面。`init` 发现这个目录里已有文件会打一行 `warning:`，说明同名的运行目录以前用过：换一个运行目录名，或确认里面的文件不要了再删。模式 3 新建的运行也这样分（`-a`、`-b`）；这次改动之前建的运行续跑时仍用原来的 `rsi_scene_a`、`rsi_scene_b`。
- 出错、续跑、`--loop-args` 同 7.3。

得到什么：`$R/knowledge/knowledge.jsonl`（四族的条目）、`$R/logs/NN_<沙盒>_<族>_loop.log`、`alternate.json`（`tasks`、每个回合的事件、`sealed` 里四族封存集的结果）。

跑完之后：
- **封存集**自动按 a、b、c、d 的顺序跑（`--all`），看 `status` 的 `sealed:` 行；某一族写 `no version (the gate was never called)`，说明它整个运行没有候选到过验收门，没有可测的版本。补跑按 7.4，每族一行：

```bash
(cd $R/a && nohup setsid $PY scripts/rsi/sealed.py gso_single_grasp --all > sealed.log 2>&1 &)
(cd $R/b && nohup setsid $PY scripts/rsi/sealed.py gso_bimanual_lift --all > sealed.log 2>&1 &)
(cd $R/c && nohup setsid $PY scripts/rsi/sealed.py gso_single_place --all > sealed.log 2>&1 &)
(cd $R/d && nohup setsid $PY scripts/rsi/sealed.py gso_bimanual_place --all > sealed.log 2>&1 &)
```

- **报告**按 7.6 第 5、6 步（两条命令不变，给 `$R`）。`rsi_report.html` 多一张 Table 5：每件物体在 grasp 族和 place 族最终现任上的验收成绩，按手型分两张表；`rsi_knowledge_sharing.html` 多一张 Table 7：哪一族读了哪一族的条目。
- **发布知识**同 7.3 的 `alternate.py publish $R`，提交由你来做。
- 视频和场景图页面按 7.4，沙盒、任务族和场景换成对应的（单手放的场景是 `logistics_room_gso_single_place`，双手放用 `logistics_room_gso_bimanual`）。

时间和费用（估计，从两族的实测推的，没有量过）：一个迭代 3–4 小时、80–100 USD；8 个迭代的上限是 24–32 小时、640–800 USD。`--max-hours 40` 留了余量。

起点说明：两个抓取族的族文件和方案文件在主仓库里写的是“从主库技能开始”。`init --seed` 建沙盒时会把 `$R/a`、`$R/b` 里的这几处改成空技能包的说明：族文件的 `skills_note`（角色提示词里 The code 那一行）和 `about`，方案第 2 节的 **The seed** 一条；主仓库的文件不动。两个 place 族的文件本来就按空技能包写，不改。2026-12-10 的桩冒烟里，这两族第 0 轮的 Reviewer 提示词写的是 `the seed was empty (scripts/rsi/seeds/atomic: ...)`，没有 `main skill library`。建好沙盒后可以自己看一眼：

```bash
grep -h '"skills_note"' $R/a/scripts/rsi/families/gso_single_grasp.json $R/b/scripts/rsi/families/gso_bimanual_lift.json
grep -A 4 'The seed' $R/a/scripts/rsi/plans/gso_single_grasp.md $R/b/scripts/rsi/plans/gso_bimanual_lift.md
```

方案文件里没有 **The seed** 这一条的任务族，建沙盒时会打印一行 `sandbox seed: ... has no ... bullet`，方案里讲起点的文字不变，要自己改。11-30 和 12-02 两次从空技能包起跑，沙盒里的这几处是手工改的。

## 8. Unreal 关卡与预览图

```bash
systemd-run --user --scope -p MemoryMax=24G bash scripts/start_unreal.sh --gpu 0   # 编辑器没开着时
PYTHONPATH=src "$BRIDGE_PY" scripts/gso_preview_unreal.py --picks single bimanual single_place --build
bash scripts/stop_unreal.sh
```

做什么：`--build` 先给缺关卡或关卡过期的场景运行 `bash scripts/build_scene.sh <场景> --unreal`（关卡在 `/Game/Levels/logistics_room_gso_single`、`/Game/Levels/logistics_room_gso_bimanual` 和 `/Game/Levels/logistics_room_gso_single_place`），再从和 MuJoCo 预览图同样的两个视角各拍一帧。重建场景后再跑同一条命令，关卡会自动重建。每个关卡加一张预览图约 1 分钟。

得到什么：`outputs/gso_preview/logistics_room_gso_*_unreal.png` 和 `index_unreal.json`。

## 9. 改物体、改判据

- **换物体**：回第 2 节重选，删掉场景目录，再跑第 3、4、8 节。只换摆法就用 `prepare_logistics_scene.py ... --place-seed N`，或者改页头的 seed。
- **抬升高度**：默认 0.20 m（`gso_family.py` 的 `PICKED_LIFT_M`）。要换就运行 `PYTHONPATH=src $PY scripts/rsi/gso_family.py outputs/scene_discovery/logistics_room_gso_single --lift 0.25` 重写任务族（双手同理），场景不用改；再改两份方案里的高度，提交，并在方案和账本里记一次人工干预。
- **数量规则**：`src/locomani/sim/gso_objects.py` 的 `PICK_SCENES`。
- **两手留空**：`scripts/rsi/gso_family.py` 的 `HANDS_CLEAR_M`（0.18 m）。
- **纸箱的摆法**（place）：`scripts/rsi/gso_family.py` 的 `CARTON_BAND`（离台边 0.18–0.31 m，长边顺着台边）和 `place_rows` 里的 `front_clear`。改了就重跑第 3、4 节。

## 10. 常见错误

- `prepare_logistics_scene.py` 报 `no placement of the N objects in 20 tries; no spot left for ...`：放不下，按报出的物体回第 2 节换掉，或者换 `--place-seed`。
- 报 `objects picked, want 20`（或 `want 5-9`、`want 15-20`）：挑选文件的件数不对，回第 2 节补齐。
- 报 `not single training objects of the catalog`：目录重建后这件物体的种类变了或被排除了，回第 2 节换掉。
- `gso_start_check.py` 报 `no spot on A for <键> clear of the task objects (shuffle_others)`：太挤，见第 4 节。
- 挑选页数量上限不对，或保存时报 400：服务还是改代码前起的，重启 `--pick --serve`。
- `alternate.py init` 报 `<目录> exists`：换一个运行目录。报 `its sandbox has no scripts/rsi/knowledge.py`：把 `knowledge.py` 提交，任务族文件的 `sandbox.keep` 里也要有它，再 `init`。
- `alternate.py run` 报 `another alternate.py (pid N) is running on this directory`：已经有一个驱动在跑，用 `status` 看进度。报 `no alternate.json in <目录>`：这个目录没 `init` 过。
- `run.log` 最后一行以 `blocked` 开头（退出码 3）：一方的内环或同步验收出错。看 `status` 和 `$R/logs/` 里最后一个日志，修好后再跑同一条 `run` 命令，停下的那个回合会重跑，这一族不会因为出错那次的 `stop` 行被记成已停。原因是 `gate error: sentinel drift in 2 gate calls in a row` 时，现任已经跑过的局重跑结果变了，说明场景、资产或依赖在运行中变了，先查清再 `run`。
- 账本 `stop` 行的 `reason` 以 `no progress:` 开头：连续 2 轮没有候选过验收门第一阶段，是正常停，封存集已自动跑；要接着跑，用更大的 `--stop-no-progress N`（0 关）再执行同一条 `run` 命令。模式 3 / 6 里这只是一族自己停，其余的族接着跑。
- 其余（GL、Unreal 编辑器、物理副本的路径）同 1030 runbook 第 10 节。
