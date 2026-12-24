# LocoMan 上的 RSI Teacher：solo 模式

solo 模式下，Teacher 从学生失败的接管点开始，自己把任务做完，不再交还给学生。Teacher 做成的回合就是学生下一轮的训练数据；学生训练后重新评测，新的失败再交给 Teacher，如此交替。原来的模式（Teacher 纠正后交还学生）叫 handback，命令和产出都不变，说明在 [handback 的 runbook](locoman.md)。两种模式并存，每个步骤脚本用 `--mode handback|solo` 选，不写就是 handback。代码在分支 `locoman-henry` 上。

**现在的状态**（2026-12-23）：代码和单元测试已写完；替身场景和真实场景上各做了小规模检查，步骤脚本在一个隔离的临时目录里实跑了一部分（第 6 节）。真实的一轮还没跑过：540 个接管点的失败分类、70k 的严格基线、内环、采集、训练和评测都等你来跑。

环境配置和 handback 完全相同，见 [handback 的 runbook](locoman.md) 第 1 节。所有命令都在仓库根目录执行。

## 1 两种模式的差别

| | handback | solo |
|---|---|---|
| Teacher 做什么 | 纠正失败的原因，然后 `env.handback()` 交还学生 | 自己做完整个任务；没有 `env.handback`，学生不再被调用 |
| 技能包返回之后 | 学生接着做 | 机器人保持技能包留下的姿态，直到判定器判成功或回合时钟走完 |
| Teacher 的 token | 先在学生的采样里找最接近的，找不到才自己编码 | 一律由 Teacher 的运动规划直接编码，不看学生的采样 |
| 训练场景上的判定 | 严格判定 `placed`（可改成官方判定） | 只有严格判定 `placed` |
| 进数据集的帧 | 接管后的帧，按控制者加权 | 从接管到判成功的全部帧（含最后静止的 1 秒），权重都是 1.0；不含接管前学生的帧 |
| 学生的评测 | 官方判定 | 严格判定，同一局里同时记下官方判定 |
| 学生过线 | 官方成功率的配对区间下界大于 0 | 严格成功率的配对区间下界大于 0 |
| 失败分类 | 没有 | 每个失败按仿真真值归入五类之一 |
| 产出 | `outputs/locoman/round<k>/` | `outputs/locoman/solo/round<k>/` |
| 失败池 | `outputs/locoman_bench_pools_placed/`、`outputs/locoman_bench_pools_round<k>/` | `outputs/locoman_solo_pools_round<k>/` |
| 沙盒 | `locoman-bc-round<k>` | `locoman-solo-round<k>` |
| 任务族 | `locoman_bc` | `locoman_solo` |

两种模式共用的部分：仿真环境、两个判定器、快照、学生推理服务、十个原子技能、失败池的格式、数据集构建、训练配方（P1-LoRA，每轮从 checkpoint-70000 开始）和评测场景。systemd 单元的名字也共用（`locoman-serve`、`locoman-pools`、`locoman-loop` 等），所以两种模式不能同时跑同一步；内环的回合也共用同一把锁，同一时间只有一个 LocoMan 回合在跑。

## 2 solo 模式里一局怎么进行

1. 接管点和 handback 一样：学生从开局跑到失败，接管点选在失败之前，事先存进失败池（BC1、BC3 上是第 160 tick）。
2. 测试台恢复接管点，运行技能包的 `run(env)`。技能包只能用 `env.me` 的十个原子技能和 `env.blocks` 的四个模块；四个模块执行的是学生的采样，仍然可用，它们的 tick 单独计数（`block_ticks`）。
3. `run(env)` 返回后，机器人保持不动，直到严格判定器判成功，或者官方的回合时钟走完（BC1 1000 tick，BC3 1950，BC6 850，从开局算起）。这个时钟对 Teacher 和对学生一样有效。
4. 赢的条件：严格判定成功，而且技能包至少动过 1 tick。严格判定是官方检查通过之后，箱子连续 50 tick（1 秒）放在目标面上、居中、不被机器人碰着、静止、端正。

行里的 `why` 说明没赢的原因：`error`（技能包或测试台抛了异常）、`fell`（摔倒）、`idle_ok`（技能包没动，判定器自己判了成功，不算赢）、`returned_early`（技能包返回了，直到时钟走完任务也没做成）、`budget`（2000 tick 的接管预算用完）、`timeout`（时钟走完时技能包还在做）、`not_success`（其他）。行里的 `solo` 一项记着技能包怎么结束（`end`）、用了多少 tick（`package_ticks`）、保持了多少 tick（`hold_ticks`），以及学生和 Teacher 各自的失败记录。

### Teacher 能看到的仿真真值

Teacher 可以读仿真里的一切，但只能读，而且只能通过 `env.view`；学生只看得到头部相机。除了 handback 已有的（骨盆、手腕和手、任务物体、目标面 `region()`、目标位置 `goal()`、起始支撑面 `support()`、任务进度），solo 多了四个调用：

| 调用 | 返回什么 |
|---|---|
| `env.view.obstacles(around=None, radius=1.0)` | 某一点（默认是目标面中心）周围的实体，由近到远：货架立柱、桌面和桌腿、手推车的板。每个有名字、包围盒、是否固定、距离 |
| `env.view.contacts()` | 此刻的接触：左右手是否碰着物体、物体放在什么上面、机器人除物体外还碰着什么 |
| `env.view.checks()` | 严格判定此刻的六项检查（`valid`、`supported`、`centered`、`released`、`still`、`upright`）、哪几项不通过、已经连续满足了多少 tick |
| `env.view.failure()` | 学生从这个接管点继续跑时是怎么失败的（下一小节的记录） |

这些调用不写仿真状态。技能包不能直接碰 MuJoCo：静态检查（`src/locomani/bench/locoman_solo/guard.py`）拒绝门面以外的任何访问，也拒绝 `env.handback`。

### 失败分类

每个失败按仿真真值归类，取下面第一条成立的：

| 类别 | 含义 |
|---|---|
| `fell` | 机器人摔倒 |
| `never_lifted` | 箱子从没被抬离支撑面 |
| `dropped` | 抬起来过，后来在目标之外脱手 |
| `not_placed` | 官方检查通过了，但严格判定不通过：到了目标处，却还抓着、歪了、偏了或在动 |
| `not_at_target` | 抬着没掉，但时限内没到目标 |

记录里还有抬起和脱手的 tick、箱子移动的距离、结束时离目标面中心的水平距离、严格判定哪几项不通过等。分类有三个用处：

- 内环里每个回合的卡片写着学生在这个接管点是怎么失败的；Teacher 没做成时，卡片上还有 Teacher 这一段的同一种记录。
- 第 1b 步打印这一轮失败池的各类数量和占比，并和上一轮并排。
- 第 7c 步的报告对评测场景上的失败也这样分类，比较新旧两个学生。

分类只用来读，失败池不按类别加权或分层。记录来自学生的一次重跑，而真实场景上的回合不是逐位可重复的：同一个接管点再跑一次，类别可能不同（2026-12-23 的检查里，`bc1/P/1` 一次是 `not_placed`，另一次是 `dropped`）。重跑时学生自己做成了的接管点记成 `student_ok`，仍留在池里。

## 3 一轮的步骤

脚本和 handback 是同一套，都在 `scripts/locoman/` 下，第一个参数是轮次，加上 `--mode solo`。耗时长的步骤放进带内存上限的 systemd 用户单元，脚本立刻返回。脚本只打印结果和下一步的提示，不会自动停下或自动进入下一步：每一步跑不跑由你决定。

| 步骤 | 命令（第 k 轮） | 在哪里跑（内存上限） | 产出（`outputs/locoman/solo/round<k>/` 下） |
|---|---|---|---|
| 1 学生的推理服务 | `1_serve.sh <k> --mode solo` | `locoman-serve`（14G） | 第 2 轮起写 `locoman.json` |
| 1b 失败池和失败分类 | `1b_pools.sh <k> --mode solo` | `locoman-pools`（32G） | 池在 `outputs/locoman_solo_pools_round<k>/`；`failure_classes.json` |
| 1c 70k 的严格基线（只有第 1 轮） | `1c_baseline.sh 1 --mode solo` | `locoman-eval`（36G） | `eval_70k_pilot/` |
| 2 沙盒 | `2_sandbox.sh <k> --mode solo` | 前台 | 沙盒 `~/workspace/code/rsi-scene/locoman-solo-round<k>` |
| 3 Teacher 的 RSI 内环 | `3_loop.sh <k> 100 --mode solo` | `locoman-loop`（24G） | 沙盒里的账本和封存集结果 |
| 4 导出最终技能包、采数据 | `4_harvest.sh <k> --mode solo` | `locoman-harvest`（16G） | `teacher_final/skills`、`harvest/` |
| 5 数据集和可学性检查 | `5_dataset.sh <k> --mode solo` | 前台 | `corr/`（第 1 到 k 轮合并）、`corr_third_person/`、`learnability.json` |
| 6 训练学生 | `6_train.sh <k> --mode solo` | `locoman-train`（56G） | `train/checkpoint-1200` |
| 6b 合并权重 | `6b_export.sh <k> --mode solo` | 前台（56G） | `candidate_runtime.txt` |
| 7a 候选的推理服务 | `7a_serve_candidate.sh <k> --mode solo` | `locoman-serve-cand`（14G） | |
| 7b 严格评测候选 | `7b_eval.sh <k> --mode solo` | `locoman-eval`（36G） | `eval_cand_pilot/` |
| 7c 报告 | `7c_report.sh <k> --mode solo` | 前台 | `report.md`、`report.json` |

第 1、2、3、4、6、6b、7a 步用的是 handback 的同一个脚本，只是路径、任务族和测试台换成 solo 的；这几步的细节（内环的四个停止条件、续跑、训练的内存要求等）见 [handback 的 runbook](locoman.md) 3.10 节。第 1b、1c、5、7b、7c 步在 solo 下有自己的脚本（`scripts/locoman/solo/`），由同名的脚本转过去，不用直接调用。

随时看一轮走到哪一步：

```bash
scripts/locoman/status.sh 1 --mode solo     # 各单元的状态、池的条数、每步的产出有没有
```

### 3.1 第 1 轮：逐步运行

上一步跑完再跑下一步。下面的路径除非注明，都在 `outputs/locoman/solo/round1/` 下。

**开始前**

```bash
echo "$LOCOMANI_WORKSPACE"                  # 要打印工作区路径；空的话先 export LOCOMANI_WORKSPACE=$HOME/workspace
git status --short                          # 第 2 步的沙盒从当前提交导出，改过的代码要先提交
```

**第 1 步：学生推理服务**

```bash
scripts/locoman/1_serve.sh 1 --mode solo    # 等到打印 serving 那一行才返回
```

第 1 轮的学生是 checkpoint-70000，和 handback 第 1 轮是同一个服务。`locoman-serve` 已经是 active 而且跑的是 70k 时，跳过这一步。更新过代码的话，先停掉它再起，服务才会用上新代码。

**第 1b 步：失败池和失败分类**

```bash
scripts/locoman/1b_pools.sh 1 --mode solo   # 立即返回，要 locoman-serve 开着
while systemctl --user is-active -q locoman-pools; do sleep 300; done
cat outputs/locoman/solo/round1/pools.log   # 末尾是各类失败的数量和占比
```

第 1 轮不重新建池。脚本把 handback 的 9 个严格池（`outputs/locoman_bench_pools_placed/`，540 个接管点，70k 学生）复制到 `outputs/locoman_solo_pools_round1/`，然后让学生从每个接管点各重跑一次，记下它是怎么失败的。原来的池只读不写；记录写在副本里每个池的 `failures.jsonl`。耗时没有全量实测：6 个进程同时跑时，每个接管点 BC1 约 20 秒、BC3 约 37 秒、BC6 约 16 秒，估计 40 分钟左右。中断后重跑同一条命令，只补还没有记录的接管点。

得到 `failure_classes.json` 和每个池的日志 `pools/pool_<任务>_<池>.log`。

**第 1c 步：70k 的严格基线**（只做一次）

```bash
scripts/locoman/1c_baseline.sh 1 --mode solo   # 立即返回，要 locoman-serve 开着
while systemctl --user is-active -q locoman-eval; do sleep 300; done
ls outputs/locoman/solo/round1/eval_70k_pilot/all_eval_results.jsonl
```

70k 在官方评测场景上重测一遍，判定换成严格判定：BC1、BC3、BC6 各 30 个场景、2 个种子，共 180 局，分 4 个进程，估计半小时（没实测）。handback 的 70k 基线是官方判定，不能拿来和严格判定的候选配对，所以要重测。它和第 1b 步共用学生服务和内存，最好一个跑完再跑另一个；另一个在跑时脚本会打印一行警告。每一行里：

- `strict_success` 是严格判定；`official_success` 在这些行里也是严格判定（共用的写行代码把判定器的结果写在这一项）。
- `official_task_success` 是官方判定会给的结果：官方检查在这一局里通过过。
- `failure_class` 和 `failure` 是失败分类和记录；成功的局是 `student_ok`。

**第 2 步：沙盒**

```bash
scripts/locoman/2_sandbox.sh 1 --mode solo  # 前台，最后打印沙盒路径和 ready
```

沙盒是 `~/workspace/code/rsi-scene/locoman-solo-round1`（`LOCOMAN_SANDBOXES` 可改）。9 个池不满 60 条时脚本拒绝。有接管点还没有失败记录时只打印警告：这些回合照常跑，只是卡片和 `env.view.failure()` 是空的。沙盒已存在时脚本拒绝；要重建，先把旧沙盒和 `$LOCOMANI_WORKSPACE/tmp/rsi_scene_locoman-solo-round1` 改名。

**第 3 步：Teacher 的 RSI 内环**（只有这一步花 LLM 费用）

```bash
scripts/locoman/3_loop.sh 1 100 --mode solo   # 花费上限 100 USD，立即返回
scripts/locoman/status.sh 1 --mode solo       # 随时看进度
while systemctl --user is-active -q locoman-loop; do sleep 600; done
```

种子技能包是空的：`run(env)` 立刻返回，种子的每个回合都以 `returned_early` 结束。停止条件和 handback 相同：花费到上限、连续两轮没有进展、验收池上的救回率到 70 %、时钟到 48 小时。每个任务的诊断池、验收池、封存池各 20 条。内环停下时自动在封存集上跑最终包：

```bash
H=~/workspace/code/rsi-scene/locoman-solo-round1/outputs/scene_rsi_20261016_hidden/locoman_solo
python3 -c "import json,sys; s=json.load(open(sys.argv[1])); f=s['final']; v=s['versions'][f]; print(f, v['ok'], v['n'], v['per_task'])" $H/sealed/summary.json
```

打印最终包、封存集上做成的局数、总局数和每个任务的结果。最终包是 `seed` 时，说明一份包都没被接受，第 4 步会拒绝。

第 2 步之后、第 3 步之前可以先跑一次假迭代（角色的回答写死，不调用模型；空种子在诊断池的 30 个接管点上真实跑一遍）。它会在沙盒里留下账本，跑完要把沙盒改名再重建：

```bash
scripts/locoman/3_loop.sh 1 --mode solo --stub
```

**第 4 步：导出最终包，采数据**

```bash
scripts/locoman/4_harvest.sh 1 --mode solo  # 立即返回，要 locoman-serve 开着
while systemctl --user is-active -q locoman-harvest; do sleep 300; done
tail -n 1 outputs/locoman/solo/round1/harvest.log   # verified rescues: 做成并复核过的局数
```

三个任务的每个 train_raw 场景跑 4 个种子，共 452 局，一次一局。学生失败的局由 Teacher 从接管点做完；严格判定成功的局再重放核对，通过的存进 `harvest/<任务>/rescues/`，一个 pkl 加一个 mp4。采集不能续跑：中途停掉要先把 `harvest` 改名。

**第 5 步：数据集和可学性检查**

```bash
scripts/locoman/5_dataset.sh 1 --mode solo  # 前台，先打印每轮做成的局数
```

得到 `corr/`（LeRobot 格式）、`corr_third_person/`（每局一段第三视角视频）和 `learnability.json`。每一局从接管的那一 tick 取到判成功，全部是 Teacher 的帧。采集已经按严格判定，所以没有 handback 那一步严格复核。合计不足 20 局时脚本打印警告，数据集照建：按约定，够 20 局才训练。

**第 6、6b、7a 步：训练、合并权重、候选的推理服务**

```bash
free -g                                              # available 一列要 ≥ 55
scripts/locoman/6_train.sh 1 --mode solo             # 停掉学生服务，开始训练，立即返回
while systemctl --user is-active -q locoman-train; do sleep 300; done
scripts/locoman/6b_export.sh 1 --mode solo           # 前台，最后打印 candidate runtime 那一行
scripts/locoman/7a_serve_candidate.sh 1 --mode solo  # 等到打印 serving 那一行才返回
```

和 handback 相同：从 checkpoint-70000 训练 1200 步，约 1 小时。

**第 7b 步：严格评测候选**

```bash
scripts/locoman/7b_eval.sh 1 --mode solo    # 立即返回
while systemctl --user is-active -q locoman-eval; do sleep 300; done
```

和第 1c 步是同一种评测，对象换成候选，得到 `eval_cand_pilot/`。保留集（BC4、BC5、LB1、PA4、UB3，300 局，官方判定）只给最终的学生测，加 `--retention`：

```bash
scripts/locoman/7b_eval.sh 1 --mode solo --retention
```

**第 7c 步：报告**

```bash
scripts/locoman/7c_report.sh 1 --mode solo  # 前台，打印过没过和失败分类的变化
cat outputs/locoman/solo/round1/report.md
systemctl --user stop locoman-serve-cand    # 看完报告后停掉候选服务
```

过线的条件：BC1、BC3、BC6 合起来，候选减基线的严格成功率，配对 bootstrap 95 % 区间下界大于 0。第 1 轮的基线是 70k（第 1c 步），第 k 轮的基线是第 k-1 轮的候选。脚本打印 PASS 或 FAIL 后正常结束，什么也不停：要不要开下一轮由你看报告决定。报告里其余的内容只供参考：

- 同一批回合的官方判定；
- 每个任务单独的结果；
- 两个学生的失败分类：各类的数量、占比和变化；
- 第 2 轮起，对 70k 的同样几张表；
- 第 7b 步带了 `--retention` 时的保留集。它和 handback 的 70k 保留集结果配对（`outputs/locoman/round1/eval_70k_retention/`，官方判定）。

### 3.2 第 2 轮起

```bash
systemctl --user stop locoman-serve-cand    # 若上一轮的候选服务还开着，先让出端口
scripts/locoman/1_serve.sh 2 --mode solo    # 第 1 轮的候选学生，写本轮的 locoman.json
scripts/locoman/1b_pools.sh 2 --mode solo   # 新学生自己的 9 个池，建池时就记下失败记录
scripts/locoman/2_sandbox.sh 2 --mode solo  # 种子是第 1 轮的最终包
```

之后从第 3 步起和第 1 轮相同，把轮次换成 2。和第 1 轮的差别：

- 第 1b 步是真的建池（每个接管点学生再重跑 2 次，都失败才收），估计和 handback 一样要 2.5 到 3 小时；失败记录在找接管点的那一次运行里就记下了，不用另外重跑。脚本打印的失败分类和第 1 轮并排。
- 没有第 1c 步：这一轮的基线就是上一轮第 7b 步的结果。
- Teacher 从上一轮的最终包开始改，不是空种子。
- 数据集合并第 1 到 k 轮做成的局，各轮一样对待；训练仍从 checkpoint-70000 开始。
- 报告多出对 70k 的几张表。

## 4 不经过步骤脚本的命令

看一个池的失败分类（不跑仿真）：

```bash
PYTHONPATH=src third_party/SIMPLE/.venv/bin/python -m locomani.bench.locoman_solo classes \
  --set pool_dir=outputs/locoman_solo_pools_round1
```

用一个手写的技能包在几个接管点上跑一遍（要 `locoman-serve` 开着）。`--skills` 是包的目录，里面是 `__init__.py` 和 `skill.py`；不给就是空种子：

```bash
PYTHONPATH=src third_party/SIMPLE/.venv/bin/python -m locomani.bench.locoman_solo run bc1 \
  --ids bc1/P/0-5 --skills <包的目录> --out <结果文件.jsonl> \
  --set policy=tcp://127.0.0.1:5555 --set student=gr00t-70k --set render=true \
  --set locoman_config=outputs/locoman/locoman.json --set pool_dir=outputs/locoman_solo_pools_round1
```

每个回合打印一行，包括 `success`、`why`、技能包用的 tick、保持的 tick 和学生的失败类别。

先对一个包做静态检查（不跑仿真）：

```bash
python3 -I src/locomani/bench/locoman_solo/guard.py src/locomani/bench/locoman_solo/seed <包的目录>
```

第一个参数是种子包的目录，第二个是要查的包；打印 `ok` 是否为真和每条违规。

只评测几局、再出一份报告（检查评测这条线通不通；`--shard 0/60` 是 180 局里的 3 局）：

```bash
PYTHONPATH=src third_party/SIMPLE/.venv/bin/python -m locomani.locoman.solo.evaluate run \
  --out-dir <目录> --shard 0/60 --policy tcp://127.0.0.1:5555 --locoman-config outputs/locoman/locoman.json
```

## 5 代码在哪

solo 自己的代码都是新文件，改动和测试的对应关系见 [LocoMan 的 change-map](reference/change-map-locoman.md)：

| 内容 | 位置 |
|---|---|
| 一局的流程、门面和四个新的真值调用、失败分类、严格评测和报告 | `src/locomani/locoman/solo/` |
| 测试台：一轮回合、失败记录的旁路文件、静态检查、空种子包 | `src/locomani/bench/locoman_solo/` |
| 任务族、角色看的规则说明、回合行到卡片的转换 | `scripts/rsi/families/locoman_solo.json`、`scripts/rsi/rules_notes/locoman_solo.md`、`scripts/rsi/bench_locoman_solo.py` |
| solo 自己的步骤脚本 | `scripts/locoman/solo/`、`scripts/locoman/1c_baseline.sh` |
| 测试 | `tests/test_locoman_solo_*.py` |

共用的文件只加了默认不生效的选项：`find_root` 的 `observe`、`run_shard` 的 `row_extra`、步骤脚本的 `--mode`、两张登记表里 solo 的一项。handback 的命令、产出和测试都没有变。

规则说明里写进了 handback 那边实测得到的事实（文字，不是代码）：抱箱前先 `arms_home`、走路留下的侧向余差、BC3 货架立柱每侧只有 5.5 cm、`reach` 和 `walk_to` 各自的用时。三个任务都没有手写流程：种子包是空的，规则说明也不写某个流程的阶段顺序（2026-12-23 删掉了 BC1 手写流程的阶段顺序和各阶段用时，以及"第一版流程该做哪些阶段"那一句）。这次没有新增或修改原子技能。

## 6 检查过的、没检查过的和已知问题

2026-12-23 在本机做过的检查（都只写临时目录，没有动 `outputs/` 下的任何东西；学生是正在运行的 70k 服务）：

- 单元测试：`tests/test_locoman_solo_*.py` 六个文件，替身场景上的整局流程也在里面；handback 的测试全部照过。
- 失败分类，真实场景：
  - 在严格池的副本上直接跑分类命令：BC1 6 个、BC3 2 个、BC6 2 个接管点，没有报错。BC1 是 `dropped` 2、`never_lifted` 2、`not_placed` 1、`student_ok` 1；BC3 是 `never_lifted` 2；BC6 是 `not_placed` 1、`dropped` 1。
  - 第 1b 步的脚本在隔离目录里跑了一遍：每个池 2 条，共 18 个接管点，`never_lifted` 4、`dropped` 10、`not_placed` 4。原池没有被写入。
- Teacher 自己做完，真实场景：把 2026-12-20 手写的 BC1 整段流程改成 solo 包（去掉交还，读四个新的真值调用），在 `bc1/P/0-5` 上各跑 1 次。
  - 严格判定赢 4 局；技能包用了 528 到 669 tick，之后保持 32 到 37 tick 判成功。
  - 另外 2 局箱子没抬起来，包提前返回，保持到时钟走完，记成 `returned_early`。
  - 6 局里学生的采样一次都没用（`sampled_ticks` 和 `fallback_ticks` 都是 0）。
- 采集和数据切片，真实场景：同一个包在 BC1 上采了 20 局（每个场景 1 个种子）。
  - 学生自己成功 9 局，Teacher 做成并通过重放核对 7 局，没做成 4 局。
  - 这 7 个 pkl 里，接管前是学生的帧，接管后全部是 Teacher 的帧。数据集取的切片从第 160 tick 开始，权重全是 1.0，包含最后保持的 32 到 40 帧。
- 严格评测，真实场景：70k 跑了 3 局（BC1、BC3、BC6 各 1 局）。BC1、BC6 两种判定都成功；BC3 官方判成功、严格判失败（`not_placed`）。用这 3 行跑通了报告命令。
- 步骤脚本：在一个隔离的临时目录里（当前代码的副本，自己的 `outputs/` 和沙盒目录）带 `--mode solo` 实跑了六个：
  - `status.sh`；
  - `1b_pools.sh`：上面的 18 个接管点；
  - `2_sandbox.sh`：沙盒建成，泄漏检查通过；
  - `3_loop.sh --stub`：空种子在诊断池的 30 个接管点上真实跑完，约 6.5 分钟，30 局都是 `returned_early`；卡片（带学生和 Teacher 的失败记录）、各角色的提示词、候选补丁和验收门的静态检查都正常；
  - `5_dataset.sh`：用上面采到的 7 局建出数据集，4368 帧，等于 7 局从接管到判成功的帧数之和；第三视角预览每段 209 到 279 KB；
  - `7c_report.sh`：用上面的 3 行评测结果出了报告。

没跑过的：

- 真实的内环、全量采集、训练、180 局的严格基线、540 个接管点的全量分类。
- `1_serve.sh`、`1c_baseline.sh`、`4_harvest.sh`、`6_train.sh`、`6b_export.sh`、`7a_serve_candidate.sh`、`7b_eval.sh` 在 solo 下只做了语法检查和单元测试；它们调用的 Python 命令在上面分别跑过小规模的。
- 第 2 轮起的流程（新学生自己的池、从上一轮最终包开始）只有单元测试。
- BC3 和 BC6 没有手写流程试过，Teacher 能不能在时钟内做完还不知道。BC1 接管后剩 840 tick，手写流程要 528 到 815 tick，余量不大。

已知问题和要留意的：

- 接管点在 BC1、BC3 上是固定的第 160 tick（官方检查只有一个阶段，接管规则退化成定时），这时学生多半还没碰到箱子，所以 Teacher 基本要做整个任务，学到的数据也是从第 160 tick 起的整段流程。
- Teacher 的每一 tick 都会成为训练数据，绕路和等待也会被学生照抄。规则说明里要求在能做成的流程里选更短更直接的，验收门本身不比较长短。
- 失败类别不是逐位可重复的（第 2 节）；看占比的变化时，几个百分点以内的差别不要当真。
- 严格判定比官方判定苛刻：70k 的严格成功率会低于 handback 报告里的 79.4 %，两个数不能直接比。
- Teacher 的 token 离演示集比 handback 的纠正数据远。上面那 7 局（BC1，一个手写流程）的可学性检查：到演示集的最近邻距离中位数 1.09；演示集自身是 0.39，handback 第 1 轮的纠正数据是 0.45。落在 FSQ 网格上的比例 1.00，没有演示集里没见过的取值。这只是一个流程的 7 局，RSI 写出的包会不一样；训练前看一眼第 5 步的 `learnability.json`。按约定，这次没有先做可学性探测就把整个模式做完了，学生能不能从这样的数据里学会还没有验证。
- 20 局的训练门槛是我定的数，不是测出来的。
- 共用的内环问题（一次只跑一个回合、仿真慢、小步侧移走不掉）和 handback 相同，见 [handback 的 runbook](locoman.md) 第 4 节。
