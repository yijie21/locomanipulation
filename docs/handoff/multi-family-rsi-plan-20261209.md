# 四个任务族一起进化、共享知识：详细设计（2026-12-09）

在物流间的手挑 GSO 物体上，把现有的两个任务族 `gso_single_grasp` 和 `gso_bimanual_lift` 扩成四个：再加 `gso_single_place` 和 `gso_bimanual_place`。同时把两族交替的驱动（[runbook](../rsi_logistic_room_1030_single_bimanual.md) 的模式 3，`scripts/rsi/alternate.py`）扩成任意多族轮转，各族仍然共用一个知识库（[两层知识库](shared-knowledge-plan-20261111.md)，迁移测试见 TODO 61）。

本页是 2026-12-09 用户在 /brainstorming 和 /grill-me（Q1–Q17）里定下的设计。实施计划另写在 `docs/superpowers/plans/2026-12-09-multi-family-rsi.md`。这次只做代码、单元测试、建场景和冒烟，不跑真实 RSI。

## 0. 已定的决定

| 问题 | 决定 | 理由 |
|---|---|---|
| 四类任务怎么分族 | 四个族、四个技能包、一个知识库（讨论里的模式 A） | 唯一同时满足“四族以上一起进化”和“共享知识”的分法；加一族只是加一个沙盒 |
| 技能起点 | 四族都从 `scripts/rsi/seeds/atomic` 起步 | 四族起点相同，才能直接比较“有 grasp 族的知识时 place 学得快不快” |
| 轮转顺序 | `gso_single_grasp`、`gso_bimanual_lift`、`gso_single_place`、`gso_bimanual_place` | 用户指定 |
| place 的目标 | 物体在箱里、已松手、纸箱还在平台上，最后 5 s 每次检查都成立 | 用户：“把物体放进箱子，然后 release 物体” |
| 放入的方式（Q5） | 不限制，从箱沿上方松手掉进去也算；松手高度只记录 | 先让整条链学会；双手物体多半只能这样放 |
| 场景 | single-place 新建带纸箱的单手场景；bimanual-place 用现有的双手场景 | 用户指定 |
| 知识条目的标签（Q1） | `tag` 仍是手型，新加字段 `task`（`grasp` / `place`） | 旧库和旧报告不用改；第 5 类任务只要一个新的 `task` 名字 |
| 迁移测试（Q2，用户后来改回 a） | 每轮最多一条，从其余所有族的条目里挑 | 迁移测试还没有真实运行的数据，先保持一条 |
| 运行参数（Q9、Q10） | `--iters 8 --max-hours 40`；place 两族连续 3 轮无进展才停，grasp 两族保持 2 轮 | place 从零学一条长链，早停就用不上 grasp 族后来产出的知识 |
| 这次的范围（Q11） | 代码、单元测试、建场景、起点检查、主库放入冒烟、四族桩冒烟；不跑真实 RSI | 用户：“先不跑RSI，只做smoke test” |
| 执行方式（Q16、Q17） | 分两期，第一期（place 任务）做完停下汇报；每步测试通过后在 `henry-dev` 本地提交，不推送 | 箱口够不够得到要先看结果，再决定第二期 |

## 1. 四个任务族

| 任务族 | 场景 | 任务 | 目标 | 池（诊断 / 验收 / 封存） |
|---|---|---|---|---|
| `gso_single_grasp`（不变） | `logistics_room_gso_single` | 20 个 `pick_<键>` | `held(X)`、`lifted(X, 0.20, 60)` | 60 / 200 / 200 |
| `gso_bimanual_lift`（不变） | `logistics_room_gso_bimanual` | 8 个 `lift_<键>`（7 件加纸箱） | 同上 | 24 / 80 / 80 |
| `gso_single_place`（新） | `logistics_room_gso_single_place`（新） | 20 个 `place_<键>`（建好后的实数，一件没删） | `in(X, nor_cal_box)`、`released(X)`、`on(nor_cal_box, A)` | 60 / 200 / 200 |
| `gso_bimanual_place`（新） | `logistics_room_gso_bimanual` | 7 个 `place_<键>`（纸箱不能放进自己） | 同上 | 21 / 70 / 70 |

- 前两个族的族文件、任务文件、场景和池种子一个字节都不改。实现后重新生成一次，和仓库里的文件逐字节比对。
- 起点采样只会把物体摆在台面上，不会让机器人开局就拿着物体。所以 place 任务是整条链：走过去、拿起、搬到箱边、放入、松手，只按结尾的目标判定。
- 两个新族的池种子用新的区间：`gso_single_place` 11 000 000，`gso_bimanual_place` 11 500 000（现有手挑族占 9.0–9.7 × 10^6，单物体族从 9.8 × 10^6 起）。
- 每任务的起点数、95 % 停止线、20 h 上限沿用手挑族现在的值（`PER_TASK` 3 / 10 / 10，`STOPS`）。place 两族的族文件里 `stop_no_progress` 写 3。
- 两个新族的族文件带 `"knowledge_task": "place"`（见第 5 节）。

## 2. place 任务的目标和判定

### 2.1 新谓词 `released(X)`

- 加在 `src/locomani/scene_discovery/predicates.py`：`ARITY["released"] = 1`。
- 成立的条件：没有手碰着物体，即 `state["objects"][X]["touching"]` 为空。不成立时的说明写出是哪只手还碰着。
- `held` 用的是同一个 `touching` 集合，所以两个谓词对“手碰没碰”的判断一致。
- 所有按谓词名分支的代码要过一遍，确认认识新谓词。实施计划里用 `grep` 列出 `ARITY` 的使用者。

### 2.2 目标的三条

任务行里的目标按这个顺序写：

```json
["in(gso_0016, nor_cal_box)", "released(gso_0016)", "on(nor_cal_box, A)"]
```

- `in(X, nor_cal_box)`：现成的谓词，物体包围盒中心在纸箱的内盒里。
- `released(X)`：见上。
- `on(nor_cal_box, A)`（Q6）：纸箱还在平台 `A` 上。纸箱在台面上被推动一点不算失败，掉下平台或被拿起来算失败。
- 时间沿用双手族的：`hold_s` 2、`judge_s` 5，即计划结束后静止 2 s，最后 5 s 内每次检查三条都成立。
- 第一条是 `in(X, …)`，`knowledge.tag_of` 取第一条谓词的第一个参数判断手型，所以 place 族的 `tag` 自动是 `single` 或 `bimanual`。

### 2.3 进度阶段和验收门

- 目标里有 `in(X, C)` 的局，`scene_round.py` 已经自动记进度阶段（`failure_class.STAGES`：none、picked、over_opening、in_container、goal）。不用改代码。
- 验收门逐局比较时，有阶段的局按阶段比。一个改动让更多局“拿起过”或“到过箱口上方”，就可能被接受，不用等整条链成功。
- 95 % 停止线和封存集只数目标成立的局（goal）。
- 最高一级 goal 就是这一局的 `ok`，按整个目标（三条）判，不是只看 `in`（`failure_class.stage`，已查过代码）。
- 失败分类里装箱那一支（`failure_class._classify_pack`）是给“放入再抬箱”写的。实施时查了：物体进了箱但目标不成立的 place 局会被分成 `in_but_not_lifted`（箱子没抬起来），而 place 的目标里没有抬箱。所以补了三类（`rules.md` 第 35 版，第 32 条）：`in_not_released`（进了箱但手还碰着）、`container_moved`（纸箱不在平台上了）、`in_not_settled`（进了箱，最后 5 s 没稳住）。

### 2.4 松手高度（只作诊断）

- 每局记录加一个字段 `release_height_m`：物体被拿起之后，第一次没有手碰着它的那一步，物体底面比纸箱内底高多少。没拿起过或没松过手是 `null`。
- 在 `src/locomani/tasks/scene/episode.py` 里算（每 0.1 s 的判定采样上，`ReleaseHeight`），`scene_round.py` 和 `gso_pack_check.py` 只把它抄进局记录。原设计写的是在 `scene_round.py` 里算，但那里拿不到逐步的接触状态。不参与判定，不进验收门。

### 2.5 主库的 `plan_for`（只为冒烟）

- 主库 `skills/__init__.py` 的 `plan_for` 现在只在目标是单独一条 `in(X, C)` 时走放入（`pack.put_in`）。改成：目标是 `in(X, C)` 加同一个 X 的 `released(X)`、同一个 C 的 `on(C, S)` 时也走放入。
- 这只影响从主库起步的运行和第 8 节的冒烟。四族运行从 `seeds/atomic` 起步，包里没有这段代码。

## 3. 场景和起点

### 3.1 新场景 `logistics_room_gso_single_place`

- `gso_objects.PICK_SCENES` 加一项 `single_place`：`kind` 为 `single`，件数范围 15–20，场景名 `logistics_room_gso_single_place`，带纸箱。
- 挑选文件 `assets/mujoco_scanned_objects/scene_picks.json` 加 `single_place`：物体清单先从 `single` 复制，摆放种子相同。
- 挑选页（`gso_gallery.py --pick`）加第三个标签页，用户可以在上面改清单。
- 纸箱 0.3 kg（Q7），和双手场景是同一个箱子。两个 place 族面对同一个箱子，知识才好迁移。
- 建法和另外两个场景一样：`gso_preview.py --picks single_place` 建场景、沉降、落地测试、lint、写任务族、出预览图；场景注册进 `configs/scenes.yaml`。
- 也建 Unreal 关卡（Q14）。

### 3.2 放不开时删物体（Q8）

由我手工按下面的规则做，不写成脚本：

1. 用 20 件建场景，跑起点检查（每个任务 20 个种子）。
2. 只要有任务抽到的起点少于 6 个，就从清单里删掉占地（平台上的包围盒面积）最大的一件，重建，再查。
3. 最少删到 15 件。到 15 件还不满足就停下汇报。
4. 把删了哪几件、每个任务抽到几个起点，写进第一期的汇报。

双手场景不删物体，因为那会改动 `gso_bimanual_lift`。`gso_bimanual_place` 有任务抽不到 6 个起点时，只在第一期的汇报里写出来，由用户定。

实测（2026-12-09）：20 件全留，`gso_single_place` 每个任务 20 / 20；`gso_bimanual_place` 的 7 个任务是 9、11、9、8、10、11、8 / 20，都不少于 6。

### 3.3 纸箱够得到

- 纸箱的摆法沿用 `gso_family.py` 的 `CARTON_BAND`：离台沿 0.18–0.31 m，长边沿着台沿（`yaw_deg` 85–90）。
- 每局起点多一个条件：纸箱和它最近的台沿之间不放别的物体。写成任务行 `placement.objects.nor_cal_box` 里的新键 `"front_clear": true`，在 `src/locomani/tasks/scene/start.py` 里检查。
  - 检查的区域：从纸箱占地到最近台沿的那一条，宽度等于纸箱占地沿台沿方向的长度。区域里有别的物体的占地就不成立。
  - 之后摆放的物体（`shuffle_others`）也不能落进这一条，做法和双手走廊（`hand_corridors`）一样。
  - 条件满足不了时抛 `RuntimeError`，池跳过这个种子，和现有的摆放条件一致。
- 任务行的 `placement`：

```json
{"depth_m": [0.0, 0.35], "shuffle_others": true,
 "objects": {"nor_cal_box": {"depth_m": [0.18, 0.31], "yaw_deg": [85, 90], "front_clear": true}}}
```

- `gso_bimanual_place` 的行在 `placement` 这一层再加 `"hands_clear_m": 0.18`（和 `depth_m` 并列，写法同 `gso_bimanual_lift`）：X 要用两手抱，两侧要留走廊。原设计写的是放在 `objects` 里 X 的那一项，实施时改成和抬起族同一种写法。
- 开跑前的验证见第 8 节：起点检查，再加主库放入的冒烟。发现箱口够不到时，我停下汇报，不自己改纸箱的摆法。

### 3.4 任务族文件和计划

- `gso_family.py` 的 `PICKED` 从“一个场景一个族”改成“一个场景一组族”：`single` 一个族，`bimanual` 两个族（`gso_bimanual_lift`、`gso_bimanual_place`），`single_place` 一个族。每个族的说明多一项目标类型（抬起或放入）。`write_picked` 把一个场景的每个族都写出来。
- 新增两份计划：`scripts/rsi/plans/gso_single_place.md` 和 `gso_bimanual_place.md`。写法和现有两份手挑族的计划一样：自己只写目标、场景、起点和进度阶段，结构、动作层和测量指向同手型的基础计划（`gso_grasp.md`、`gso_bimanual.md`）。计划里写明放入的方式不限制。
- 原设计这里写“从 `seeds/atomic` 起步时，`sandbox.py` 会改写族说明和计划里‘主库技能’的那几句”，这句是错的：`sandbox.py --seed` 只改沙盒里族文件的 `sandbox.seed`，不改说明和计划。所以两个 place 族的族文件直接写 `sandbox.seed` 为 `scripts/rsi/seeds/atomic`，`about`、`skills_note` 和计划本身就按空技能包写。前两个族在主仓库里的文件不动。2026-12-10 用户要求修：`sandbox.py --seed` 现在会把沙盒里的 `skills_note`、`about` 和方案第 2 节 The seed 一条改成这个种子的说明（第 13 节）。
- 族文件里还有三项以前是手工加的（`compose`、`stop_no_progress`、`sandbox.keep` 里的 `verdict.py` / `merge.py` / `hit_rate.py`），这次写进了生成器，重新生成的前两个族和仓库里的文件逐字节相同。

## 4. N 族驱动

改的是 `scripts/rsi/alternate.py`。

```bash
python3 scripts/rsi/alternate.py init <运行目录> F1 F2 [F3 ...] [--ref HEAD] [--seed DIR] [--sync]
```

- 接受 2 个或更多任务族，参数顺序就是轮转顺序。同一个族写两次报错。
- 沙盒按顺序叫 `a`、`b`、`c`、`d`……。
- 一个迭代是每族各一个回合。一个回合三步，和现在一样：把共享知识库复制进这一族的沙盒，跑一轮内环，建库。
- 建库时把其余所有族的沙盒传给 `knowledge.py build`（`--other` 可以写多次）。
- 停止规则不变，“两边”改成“所有族”：做完 `--iters` 个迭代；跑满 `--max-hours`（默认仍是 20）；所有族都停了（到停止线，或连续无进展）。已停的族跳过它的回合，它的条目留在库里，其余族继续。
- 每族的内环仍带 `--alternating`：没有验收门次数上限、没有时钟、没有迭代上限、没有 Manager 的停止。
- 运行结束后按 `a`、`b`、`c`、`d` 的顺序各跑一次封存集。
- `init` 的起点检查：每个沙盒的起点技能包都和第一个沙盒的比，不同就报错。
- 代码同步（`--sync`）只支持两族；三族以上带 `--sync` 时 `init` 报错。
- `status` 和 `publish` 对所有族循环；`publish` 把所有族的条目发布到主仓库。
- 状态文件 `alternate.json`：`families` 和 `tags` 是 N 项的列表，`turn` 是 0 到 N−1 的下标，新加 `tasks` 列表。旧的两族状态文件没有 `tasks`，照常能读。
- **两族运行的行为完全不变**：`tests/test_rsi_alternate.py` 现有的测试不改，全部要过；旧运行目录的 `status` 和报告照常能用。

## 5. 知识库

改的是 `scripts/rsi/knowledge.py`，以及 `loop.py` 里读它的地方。

### 5.1 条目的 `task` 字段

- 条目里和 `tag` 并列加一个字段 `task`，取值来自任务族文件的 `knowledge_task`；族文件没写的是 `grasp`。这次只有 `grasp` 和 `place` 两个值。
- 旧条目没有这个字段，读作 `grasp`（现有条目全部来自抓取和抬起的族）。
- `KNOWLEDGE.md` 按“任务 × 手型”分节。节的顺序按离读它的族的远近排：同任务同手型，同手型另一任务，同任务另一手型，其余。同手型排在前面是我定的细节：place 的链包含抓取，同手型的抓取条目最先用得上。

### 5.2 特征列（Q3）

- 建库时 `columns.txt` 给每个特征列写明哪几族有：其余族都有、其中几族有（列出族名）、只有自己有。只有一个其他族时，标记的写法和现在一样（`both` / `own`）。
- 条件里的一个子句，只有在其余族都没有这一列时才进 `condition.own_only`，要写理由。
- 提示词里要求优先用拥有的族最多的列。

### 5.3 阶段表（Q4）

- `STAGES` 加三个：`carry`（拿着走到箱子旁）、`place`（移到箱口上方并放低）、`release`（松手、撤手）。
- 格式号 `FORMAT` 从 2 改成 3。旧库下一次建库时每个机制会重写一遍；这次的四族运行是全新的运行目录，不受影响。

### 5.4 迁移测试（Q2）

- 仍然每轮最多一条。`loop.py` 的 `port_pick` 现在就是从“不是本族的条目”里挑条件命中失败局最多的一条，N 族下不用改规则，只要确认并加测试。
- 不加 `--port-max` 开关。

## 6. 报告

改的是 `scripts/rsi/report/run_report.py` 和 `knowledge_report.py`。

- 两个报告页都支持 N 族。现在把两族并排画的表：两族时版面不变；三族以上时改成每族一块，上下排列。
- `run_report.py` 新增逐件物体对比表（Q12 a）：一行一件物体，按手型分组，列出它在 grasp 族和 place 族最终现任上的验收池成功数，place 再列出各进度阶段的局数。按任务名里的物体键对齐（`pick_<键>`、`lift_<键>`、`place_<键>`）。从 single-place 场景删掉的物体和纸箱自己，place 那一格留空。
- `knowledge_report.py` 新增知识流向表（Q12 b）：行是读条目的族，列是写条目的族，格子里是引用次数、引用它的假设后来被接受的次数、迁移测试的次数和结果。
- 不做和以前单族运行的对比（Q12 c）：以前的运行条件不完全相同。

## 7. 运行参数和 runbook

- 命令作为“模式 6”写进 [runbook](../rsi_logistic_room_1030_single_bimanual.md) 的 7.9 节，新场景的建法并进它的第 2–4 节和第 8 节（Unreal 关卡），不另起文档（Q13）。
- 四族运行的命令：

```bash
python3 scripts/rsi/alternate.py init $R gso_single_grasp gso_bimanual_lift gso_single_place gso_bimanual_place --seed scripts/rsi/seeds/atomic
CUDA_VISIBLE_DEVICES=0 nohup setsid $PY scripts/rsi/alternate.py run $R --iters 8 --max-hours 40 > $R/run.log 2>&1 &
```

- 估计（没有实测）：两族的模式 3 实测是每个迭代 1.5–2 h、40–50 USD，推到四族是每个迭代 3–4 h、80–100 USD。grasp 两族到 95 % 或无进展会自己停，多出来的迭代主要花在 place 两族上。四族都跑满 8 个迭代是上限，约 24–32 h、640–800 USD。
- C 基线（四类任务一个包、不共享知识）这次不做，只记进 TODO。

## 8. 测试和冒烟

单元测试（只用 CPU）：

| 改动 | 测试 |
|---|---|
| `released` 谓词 | 手碰着和没碰着两种状态；目标解析认识它 |
| `front_clear` | 条里有物体时不成立；后摆的物体不落进条里；满足不了时跳过种子 |
| `PICK_SCENES`、挑选页 | `tests/test_gso_scene_pick.py`、`tests/test_gso_gallery.py` 加 `single_place` |
| 任务族生成 | `tests/test_gso_family.py`：两个 place 族的行、池种子、`stop_no_progress`；前两个族的文件逐字节不变 |
| 主库 `plan_for` | 三条目标走放入 |
| N 族驱动 | `tests/test_rsi_alternate.py`：三族和四族的轮转、跳过已停的族、停止条件、封存顺序、`--sync` 报错、旧状态文件 |
| 知识库 | `task` 字段和分节、N 族的特征列标记、新阶段、从三个其他族里挑迁移条目 |
| 报告 | 四族的假运行目录能出两个报告页；逐件物体对比表和知识流向表的内容 |

冒烟（要 GPU 或仿真，不调用模型）：

1. 建新场景，跑两个 place 族的起点检查。
2. 主库放入冒烟：`gso_pack_check.py` 对两个 place 族各跑几个任务，看主库的放入能走到进度阶段的哪一级。这一步回答“箱口够不够得到”。
3. 四族桩冒烟：`alternate.py init` 四个族，再按 runbook 7.3 节桩冒烟的写法跑 `run`（`--loop-args "--stub" --stub-knowledge`）。看四个沙盒都走完回合、状态文件和 `status` 正确、封存集按顺序跑、两个报告页能生成。

验证时不碰共享路径；跑任何脚本前先查它有没有 `rm` 或 `mv`。

## 9. 实施顺序

**第一期：place 任务。**

1. `released` 谓词和测试。
2. `front_clear` 起点条件和测试。
3. `PICK_SCENES` 的 `single_place`、挑选文件、挑选页第三个标签页。
4. `gso_family.py`：一个场景多个族、place 的任务行、两份计划；主库 `plan_for`。
5. `release_height_m`；确认失败分类在 place 目标上是对的。
6. 建新场景（含 Unreal 关卡），按 3.2 的规则删物体，跑起点检查。
7. 主库放入冒烟。
8. runbook 第 2–4、8 节加新场景。
9. **停下汇报**：删了哪些物体、每个任务的起点数、放入冒烟的结果。箱口够不到也在这里汇报。

**第二期：N 族一起进化（用户确认第一期之后）。**

10. `alternate.py` 改成 N 族，测试。
11. `knowledge.py`：`task` 字段、分节、特征列、阶段表；`port_pick` 的 N 族测试。
12. 两个报告页：N 族、逐件物体对比、知识流向。
13. runbook 7.9 节“模式 6”、第 5 节测试清单。
14. 四族桩冒烟。
15. TODO、DECISIONS 收尾；C 基线和真实运行留在 TODO 里由用户定。

每一步的测试通过后在 `henry-dev` 本地提交，只提交这次改的文件，不推送。

## 10. 这次不做的

- 真实的四族 RSI 运行，和 C 基线。
- 三族以上的代码同步。
- 每族各自的迭代上限、`--port-max` 开关、掉落高度的限制。
- 报告里和以前单族运行的对比。
- 一开局就拿着物体的 place 任务（起点采样不支持）。

## 11. 风险

- **place 从空包起步没有先例。** 装箱这条线从来没跑过 RSI。能起步主要靠按进度阶段比较的验收门。8 个迭代也可能不够。
- **双手放入多半只能从箱沿上方松手。** 箱口内尺寸 0.43 × 0.30 m，双手物体加上两只手伸不进去。
- **双手物体在搬运途中会掉。** 11-07 的装箱复测里双手物体在走的时候掉落过，降低搬运高度的修法当时没做完。
- **双手场景的 place 起点可能偏少。** X 要留抱取走廊，纸箱前要留空，7 件物体加纸箱在 1.2 × 0.9 m 的台面上不一定每个任务都抽得到 6 个起点。第一期会量出来。
- **主库放入现在什么水平不知道。** 11-05 手写之后没有在这两个场景上测过，第一期的冒烟会给出数字。
- **费用是估计。** 四族每个迭代的时间和费用是从两族的实测推的。

## 12. 第一期的结果（2026-12-09）

第一期（第 9 节的 1–8 步）做完，提交在 `henry-dev` 本地，没有推送。命令和数字在 [runbook](../rsi_logistic_room_1030_single_bimanual.md) 第 2–6、8 节。

- **场景**：`logistics_room_gso_single_place` 建好（20 件单手物体加纸箱，沉降、落地测试、lint 0 错误），Unreal 关卡 `/Game/Levels/logistics_room_gso_single_place` 建好并出了预览图。一件物体都没删。
- **起点**：见 3.2 节的实测。`front_clear` 的效果：带这个条件时，单手 40 个、双手 20 个起点里纸箱前的那一条都是空的；去掉条件，单手 40 个里有 4 个被别的物体挡住。
- **主库放入冒烟**（`gso_pack_check.py`，61 局）：单手 40 局 9 局成立，双手 21 局 0 局成立。箱口够得到：单手从纸箱最近的台边和隔着平台都放进去过；双手的放入计划在走到箱边的 16 局里都找到了站位，一直抱住的那一局两手伸到了箱口上方并放低。所以没有改纸箱的摆法。
- **双手的问题不在箱口**：21 局里 15 局是抱起后在走向纸箱的途中掉的，和第 11 节写的风险一样。四族运行从空的技能包开始，不用主库这段代码，但这说明双手 place 最难的一段是搬运。
- **对设计的更正**（都已改在上文原处）：松手高度在 `episode.py` 里算（2.4）；失败分类补了三类（2.3）；`gso_bimanual_place` 的 `hands_clear_m` 写在 `placement` 这一层（3.3）；`sandbox.py --seed` 不改说明和计划，place 族的族文件自己写空技能包的起点和说明（3.4）；生成器补上了以前手工加的三项（3.4）。
- **留给第二期或用户定的**：
  - 前两个族从 `seeds/atomic` 起步时，说明和计划里仍写着“主库技能”（3.4）。2026-12-10 修了，见第 13 节。
  - 两份 place 计划里没有写知识库怎么用，因为 `knowledge_task` 第二期才有代码读它；第二期补上了（两份计划第 2 节的 Knowledge 一条）。
  - 主库 `skills/clearance.py` 的 `sweep` 在没有静态物体的场景里报错（`static_boxes` 为空时数组形状不对）。只在单手放入失败后放回物体时触发，不影响判定。2026-12-10 按用户的要求修了（`a87d99ce`：没有静态物体时返回 `None`）。
  - 三个给抓取任务写的工具（`choose_check.py`、`capability_write.py`、`report/grasp_backtest.py`）只认 `pick_` / `lift_` 前缀的任务名。第二期没有改，见第 13 节。

## 13. 第二期的结果（2026-12-10）

第二期（第 9 节的 10–15 步）做完，提交在 `henry-dev` 本地，没有推送。计划在 [第二期计划](../superpowers/plans/2026-12-09-multi-family-rsi-phase2.md)，命令在 [runbook](../rsi_logistic_room_1030_single_bimanual.md) 7.9 节。真实的四族运行没有跑。

- **驱动**（`a1d47d11`、`e146ac27`）：`alternate.py init` 接受 2 个以上的族，沙盒 `a`、`b`、`c`……，其余按第 4 节。`tests/test_rsi_alternate.py` 一行没改，全部通过；新测试在 `tests/test_rsi_alternate_multi.py`。三族以上 `status` 第一行写“某族的 turn”，两族仍写 half。
- **知识库**（`630d9b51`）：按第 5 节。和设计不同或设计没写到的几处：
  - `INDEX.md` 的 `task` 列放在最前面（放在 `id` 和 `tag` 之间会让一条现有测试钉住的行对不上）。
  - 库里和读的族都是 `grasp` 时，`KNOWLEDGE.md` 的版式和以前一字不差；只要有一条 place 条目或读的族是 place 族，才按任务 × 手型分节，并在每节标题下写一行它离读的族多远。
  - `tests/test_rsi_knowledge_transfer.py` 有三条测试拿 `carry` 当“不存在的阶段”，现在 `carry` 是合法阶段，这三处换成了 `fly`。
  - `rules.md` 升到版本 36（规则 40、42），Consolidator 和 Designer 的提示词、内环的知识说明跟着改。
- **报告**（`8132d837`、`895a1c1d`）：按第 6 节。`run_report.py` 的逐件物体对比是 Table 5，只在运行里有 place 族时出现；`knowledge_report.py` 的知识流向是 Table 7，只在三族以上时出现。三族以上时，原来两族并排的两张表（运行报告的 Table 4、知识页的 Table 1）改成每族一张、上下排列。两族的页面不变，两份现有的报告测试没改。
- **runbook 和计划文件**（`a89313c0`）：7.9 节“模式 6”，第 5 节的测试清单加了三个新测试文件，两份 place 计划第 2 节加了 Knowledge 一条。
- **四族桩冒烟**（2026-12-10，`init` 约 1.5 分钟，三个迭代约 2 分钟）：退出码 0，`blocked: no`，结束原因 `3 iterations done`。前两个族在第 3 个迭代开头以连续 2 轮无进展停，两个 place 族跑满 3 个迭代；四条封存事件按 a、b、c、d 的顺序，都是桩跳过；两个报告页都生成，运行报告的 Mode 是 `alternating, 4 families (mode 6)`、有 Table 5，知识页有 Table 7。
- **补充冒烟**：把 `gso-alt-atomic-20261202` 的库（13 条，都没有 `task` 字段）复制进一个新的运行目录，place 两族排在前面跑一个迭代。单手放的沙盒里 `KNOWLEDGE.md` 先列 `One-hand pick (task grasp, tag single)`、再列双手的，双手放的相反，标题下都有远近的那一行；后跑的两个 grasp 族读到的是旧版式。
- **冒烟没有覆盖到的**：
  - 迁移测试。空技能包的局没有步骤，不进命中统计，所以四族都没有条目命中，也就没有 `port` 这一步。N 族下的挑选只由单元测试覆盖（三族的 `port_pick`）。
  - 真实的建库。桩建库不产生条目，`columns.txt` 的 `all` / `some` / `own` 标记只由单元测试覆盖。
  - 封存集和有成绩的报告。桩的验收门不记成绩，Table 5 和 Table 7 在冒烟里都是横线；有数字的版面只在合成数据的测试里看过。
- **起点说明（2026-12-10 用户要求修）**：前两个族从 `seeds/atomic` 起步时，族文件的 `skills_note` 和计划文件写的是“从主库技能开始”，和实际的空技能包不一致。现在 `sandbox.py --seed` 建沙盒时把沙盒里的 `skills_note`、`about` 和计划第 2 节 The seed 一条改成这个种子的说明，文字按种子目录里有什么生成（空包，或列出包里的模块），主仓库的文件不动；两份 lift 计划的起点改成 The seed 一条，供改写。四族 `init` 加一轮桩运行验证过：`a`、`b` 两个沙盒的族文件、计划和 Reviewer 提示词都是空技能包的说明，`c`、`d` 没变。更正：这里原来写“12-02 的模式 3 重跑也是这样跑的”，不对，那次和 11-30 一样在沙盒里手工改写过（DECISIONS 2026-12-02）。
- **没有改的一处，由用户定**：
  - 三个抓取工具 `choose_check.py`、`capability_write.py`、`report/grasp_backtest.py` 只认 `pick_` / `lift_` 的任务名。它们是抓取任务的离线工具，四族运行和两个报告页都不调用，所以没动。
- **下一步**（TODO 62.10、62.11）：真实的四族运行和 C 基线，都等用户定。
