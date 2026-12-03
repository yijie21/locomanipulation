# 场景 RSI 在物流间 1030：模式 4，只选一件物体的基线

[单手 / 双手测试场景 runbook](rsi_logistic_room_1030_single_bimanual.md)第 7 节的第 4 种内环模式（用户 2026-12-02，TODO 57）。先选一件物体，再对它跑标准内环（诊断池、Reviewer、Prober、Manager、三个 Engineer、compose、验收门），只学这一件，也只测这一件。技能包从空的种子 `scripts/rsi/seeds/atomic` 开始，里面只有动作层的原子技能；开跑前不带知识库和经验库，跑完不建库。它是基线：拿来和模式 1 / 2 里这件物体的成绩比。

物体只能从那份 runbook 的两个人工挑选场景里选（单手 20 件；双手 7 件加纸箱）。场景不变，其余物体照样留在平台上、每局重摆，只当邻居和障碍。选的物体决定用单手还是双手。为什么这样定，见 DECISIONS 2026-12-02。

命令都在主仓库根目录下跑。新终端先执行那份 runbook 的第 0 节（`PY`、`LOCOMANI_WORKSPACE`、`RSI_GPUS=0`）。

## 1. 看候选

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

## 2. 写这件物体的任务族并提交

`gso_0016` 马克杯（单手）和 `nor_cal_box` 纸箱（双手）已在仓库里，选这两件就跳过这一步。

```bash
K=gso_0016                                     # 换成第 1 步选的物体键
python3 scripts/rsi/gso_one.py make $K
git -C scripts/rsi/families add gso_one_$K.json gso_one_${K}_tasks.jsonl
git commit -m "rsi: one-object family gso_one_$K (mode 4)"
```

做什么：`make` 从父任务族（`gso_single_grasp` 或 `gso_bimanual_lift`）推出任务族 `gso_one_$K`，写进 `scripts/rsi/families/` 下的两个文件。同一件物体每次写出来都一样：
- 唯一的任务就是父任务族里这件物体的那一行，目标、摆放和判定时间（`hold_s` 2、`judge_s` 5）原样不变；场景、出生范围和 `compose: program` 也不变。
- 池：诊断 15 局、验收 80 局、封存 100 局，都是这件物体的起点。只有一个任务时，诊断池补抽不受每任务 6 局的上限，最多留 14 局失败、1 局通过。
- 池种子：9800000、9900000、10000000 各加 1000 乘以候选序号（`list` 的行号，从 0 数），和别的任务族不重叠。`gso_0016` 是 9802000 / 9902000 / 10002000，`nor_cal_box` 是 9820000 / 9920000 / 10020000。
- 终止条件：验收池上赢到 95 %（76/80）、做满 5 轮、跑满 10 小时、验收门调用满 12 次，或连续 2 轮没有候选过验收门第一阶段，先满足哪条就停。都写在族文件里，不用加命令行参数，也不用设 `RSI_MAX_WALL_H`。
- 起点技能：`sandbox.seed` 是 `scripts/rsi/seeds/atomic`；`about` 和 `skills_note` 写明技能包是空的、要写的新技能是单手抓起或双手抱起（规则第 24 条）。
- 方案文件：两种物体共用 `scripts/rsi/plans/gso_one_object.md`，只写和基础方案不同的地方；基础方案单手是 `scripts/rsi/plans/gso_grasp.md`，双手是 `scripts/rsi/plans/gso_bimanual.md`。沙盒只保留这两份，不带父任务族自己的方案（那份写的是 20 件物体、从主库起跑）。
- `one_object`：记下父任务族、任务、物体键、物体名和种类，报告读它。

沙盒只导出已提交的代码，所以要先提交再建沙盒。

## 3. 建沙盒、跑内环

```bash
S4=$LOCOMANI_WORKSPACE/code/rsi-scene/gso-one-$K
python3 scripts/rsi/sandbox.py $S4 gso_one_$K --fresh
cd $S4 && CUDA_VISIBLE_DEVICES=0 nohup setsid $PY scripts/rsi/loop.py run gso_one_$K > loop.log 2>&1 &
cd -
cd $S4 && $PY scripts/rsi/loop.py status gso_one_$K; cd -      # 看进度
```

做什么：和那份 runbook 的 7.1 一样，只是任务族换成 `gso_one_$K`。`--fresh` 让沙盒不带知识库和经验库。建沙盒时打印 `sandbox spec: seed scripts/rsi/seeds/atomic`，不用加 `--seed`。没设 `RSI_GPUS=0` 时，仿真分片会被派到本机的核显上直接退出（7.1）。只想先试一轮，加 `--max-iters 1`。

得到什么：账本 `$S4/outputs/scene_rsi_20261016/gso_one_$K/loop/ledger.jsonl`，各行的意思同 7.1，`stop` 行写着停下的原因。

## 4. 跑完之后

- 封存集：内环正常停下时自动跑（7.4），在 100 个封存起点上跑种子和每一版现任（`--all`）。结果在 `$S4/outputs/scene_rsi_20261016_hidden/gso_one_$K/sealed/summary.json`，账本最后一行 `sealed` 记着退出码和 `missing`。没有这一行或 `missing` 非空时补跑 `(cd $S4 && $PY scripts/rsi/sealed.py gso_one_$K --all)`。
- 不建库：不跑 7.1 的 `knowledge.py build`。
- 报告：按 7.6 的第 2–5 步做，沙盒换成 `$S4`。

```bash
python3 scripts/rsi/report/run_report.py $S4
xdg-open $S4/rsi_report.html
```

得到什么：`$S4/rsi_report.html`，和 7.6 的页面一样。表头的 Mode 是 `one object (mode 4)`，另有一行 `Object, gso_one_$K`，写物体、它是哪个父任务族的哪个任务、技能包从哪里来。Table 1 / 2 只有这件物体一行和 Total 一行。

12-02 从 b7b3096a 冒烟：两个例子各建一个 `--fresh` 沙盒，各跑一个桩迭代（第 3 步的命令加 `--stub --max-iters 1`，角色不调用模型），两个同时跑，各约 15 秒，退出码 0。结果：
- 沙盒里的技能包和 `seeds/atomic` 逐字相同，只有自己的两个族文件和两份方案，没有知识库。
- 诊断池 15 局、验收池 80 局。纸箱的起点常被挡住，为凑够局数跳过了 42 和 197 个种子；马克杯一个都没跳。
- 空种子在 15 局上都以 `no skill covers this goal` 失败，失败局已经够多，所以没有补抽。
- 账本依次是 knowledge、review、probe、manager、三个 engineer、compose、gate（桩的验收门只做静态检查，记 void）、pause。
- `meta.json` 记着 95 %、10 小时、5 轮、2 轮无进展和 `compose: program`。
- 报告的表头有 Mode 和 `Object, gso_one_…` 两行。

冒烟目录用完已删。空种子的局不进仿真就失败，所以冒烟没测到这件物体在仿真里的一局；同样的任务行在父任务族的冒烟和 11-30 的两次运行里跑过。

## 5. 测试

```bash
make test TESTS="tests/test_gso_one.py tests/test_rsi_diag_pool.py tests/test_rsi_run_report.py"
```

做什么：`tests/test_gso_one.py` 查候选和 `make` 写出的内容，并查仓库里的两个例子和 `make` 写出来的逐字相同、种子区间不和别的任务族重叠；`tests/test_rsi_diag_pool.py` 查一个任务时补抽不受上限；`tests/test_rsi_run_report.py` 查表头那一行。
