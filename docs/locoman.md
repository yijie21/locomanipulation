# LocoMan 上的 RSI Teacher：环境配置和运行

这条线让 RSI 循环改写 Teacher 的技能代码。Teacher 在 GR00T 学生失败的地方接管，把任务做对后交还给学生；这样得到的纠正数据用来微调学生。代码在分支 `locoman-henry` 上。每个设计决定和它的来由见[方案](handoff/locoman-rsi-teacher-plan-20261215.md)。

本页讲的模式叫 handback（Teacher 纠正后交还学生）。2026-12-23 加了另一种模式 solo：Teacher 接管后自己把任务做完，不交还，见 [solo 模式的 runbook](locoman_solo.md)。`scripts/locoman/` 下的步骤脚本用 `--mode handback|solo` 选模式；不写就是 handback，本页的命令都不用改。

**现在的状态**：代码已写完，替身场景上的冒烟测试也跑通了。本机 2026-12-16 做完了第 1 节：官方仓库、数据、checkpoint-70000 和演示集都已就位，运行时目录和配置文件已生成，GR00T 环境也建好了；推理服务在一个评测场景上跑通了 200 tick。2026-12-16 到 17 日又跑了真实回合：学生节奏对比、70k 基线、三个任务的失败池，以及 `loop.py` 的 `--stub`。2026-12-18 第 1 轮的 RSI 内环真实跑完（3.10 第 3 步），2026-12-19 采了纠正数据（36 局，严格复核后剩 13 局）。2026-12-20 起失败池、内环和采集都按严格判定，9 个严格池当天已重建（3.4）；同一天补了技能包看得到的目标信息，改了走路和伸手的原子技能（3.5）。2026-12-21 验收门取消了整段接管和兜底的两个上限，接管预算从 600 tick 改成 2000 tick（3.5）；同一天加了第十个原子技能 `arms_home`，把 `reach` 的稳定时间默认值从 1.2 s 改成 0.5 s 并加了按步骤设置的 `settle` 参数（3.5）；`walk_to` 的结果分开报前后和侧向的余差，原地踏步的走路提前结束（3.5）。2026-12-21 到 22 日严格判定下的内环真实跑了一次：一轮用了 7 小时 40 分，撞上 6 小时的时钟上限停下，没有包被接受（3.10 第 3 步）。2026-12-22 改了三处：同一份观测要多个样本时学生服务只跑一次骨干，Teacher 每次决策的样本数从 8 改成 4（都在 3.1），`3_loop.sh` 的时钟上限默认 48 小时（3.10 第 3 步）。还没跑过的：严格判定下的采集、训练。跑之前先看第 4 节。

所有命令都在仓库根目录执行。

## 1 环境

### 1.1 Python 环境

| 环境 | 用途 | 来源 |
|---|---|---|
| `third_party/SIMPLE/.venv` | LocoMan 运行时、冒烟、采集、评测、RSI 适配器 | [Setup](setup.md) 第 7 步 |
| `third_party/GR00T-WholeBodyControl/.venv_sim` | `make test` 和提交钩子 | Setup 第 2 步 |
| GR00T 环境 | 学生推理服务和训练 | 1.5 节 |

```bash
third_party/SIMPLE/.venv/bin/python -c "import mujoco, onnxruntime, torch; print(mujoco.__version__, onnxruntime.__version__, torch.__version__)"
```

做什么：确认运行时环境里三个包都在。

得到什么：本机打印 `3.3.6 1.23.2 2.7.0+cu128`。mujoco 必须是 3.3.6，和集群一致；版本不同时，回合结果没法和集群逐位对比。`.venv_sim` 里没有 onnxruntime，依赖 ONNX 的测试在那里会跳过。

### 1.2 SONIC 文件和官方 LocoMan 仓库

SONIC v1.1 的 decoder、encoder、planner 和 `policy_parameters.hpp` 由 Setup 第 2 步装进 `third_party/GR00T-WholeBodyControl/gear_sonic_deploy/`，和 LocoMan 发布的文件哈希一致。官方仓库要另外克隆：

```bash
git clone https://github.com/LocoManBench/LocoMan.git third_party/LocoMan
git -C third_party/LocoMan checkout --detach 1ccfddefc6e1a3cb90c7016808731ee90525fcf4
```

做什么：克隆官方仓库，并固定在集群用过的提交上。本仓库只在运行时导入它的判分器、SONIC 参数读取和 GR00T 训练树（`train/repo/Isaac-GR00T`）。它没有 LICENSE 文件，所以不拷进本仓库。

得到什么：约 14 MB 的 `third_party/LocoMan`。

```bash
PYTHONPATH=src third_party/SIMPLE/.venv/bin/python -c "from locomani.locoman.config import LocomanConfig; print(LocomanConfig().problems() or 'ok')"
```

做什么：按默认配置检查 SONIC 文件和官方仓库在不在。

得到什么：打印 `ok`；否则每行列出一个缺的文件。

### 1.3 数据和权重（只有真实运行才要，冒烟不要）

```bash
REV=48eb3836d72805bb2c672001401f668afb06c928
mkdir -p datasets/locoman
hf download Zhutengjie/LocoMan --repo-type dataset --revision $REV --local-dir datasets/locoman \
  --include 'data/eval_tasks_six_categories/*' --include 'data/raw_trajectories/Bimanual-Coordination/*' \
  --include 'mujoco/*'
hf download Zhutengjie/LocoMan --repo-type dataset --revision $REV --local-dir datasets/locoman \
  --include 'models/gr00t/checkpoint-70000/*'
```

做什么：第一条下载三样东西，约 12.1 GB、3.6 万个文件：
- 评测场景，加上每个任务的时限（0.09 GB）；
- 三个试点所在类别的原始轨迹场景，失败池只从这里抽（8.3 GB）；
- 场景引用的机器人和物体模型（3.7 GB）。

第二条下载学生 `checkpoint-70000`（6.9 GB，7 个文件）。两条都固定在 2026-12-10 发布 checkpoint 的那个版本；12-16 核对过，这几个目录在这个版本和 main 上完全相同。`hf` 是 huggingface_hub 2.x 的命令行，每个模式各写一个 `--include`；把几个模式跟在同一个 `--include` 后面，后面的会被当成文件名，`--include` 就被忽略了。命令末尾加 `--dry-run` 只列出要下的文件和大小。`datasets/` 是运行时目录，永远不进 git。

得到什么：`datasets/locoman/data/` 和 `datasets/locoman/mujoco/`，路径和 `LocomanConfig.data_root` 的默认值对得上；以及 `datasets/locoman/models/gr00t/checkpoint-70000/`。训练（3.7、3.8 节）还要 LeRobot 演示集，用同样的命令，把 `--include` 换成 `'data/sonic_six_mujoco_left/*'`（20.1 GB，1.8 万个文件）。Cosmos-Reason2-2B 不用再下：本机 `~/Checkpoints/Cosmos-Reason2-2B` 和 LocoMan 仓库里 `models/gr00t/Cosmos-Reason2-2B` 的每个文件哈希都一致（12-16 核对过）；别的机器上用 `--include 'models/gr00t/Cosmos-Reason2-2B/*'` 下载（4.9 GB）。

```bash
mkdir -p datasets/locoman/models/gr00t/nvidia
cp -al ~/Checkpoints/Cosmos-Reason2-2B datasets/locoman/models/gr00t/nvidia/Cosmos-Reason2-2B
```

做什么：给 Cosmos 建一份路径里带 `nvidia/Cosmos-Reason2` 的副本。训练用的 GR00T 树按这个名字选模型结构，路径里没有它就会报 Unsupported model name，推理和训练都起不来。`cp -al` 只建硬链接，不占新空间，但要求两边在同一块盘上。不能用软链接，因为下一条命令会把软链接解析回原来的路径。别的机器上下载完以后，把 `datasets/locoman/models/gr00t/Cosmos-Reason2-2B` 移到这个位置即可。

得到什么：`datasets/locoman/models/gr00t/nvidia/Cosmos-Reason2-2B/`，文件和原目录相同。

```bash
(cd third_party/LocoMan && python3 -m eval.sync_eval_mujoco_gr00t.checkpoint \
  --checkpoint ../../datasets/locoman/models/gr00t/checkpoint-70000 \
  --cosmos ../../datasets/locoman/models/gr00t/nvidia/Cosmos-Reason2-2B)
```

做什么：用官方脚本核对 checkpoint 的 SONIC 约定，然后生成一个离线推理用的运行时目录。这个目录里是指向 checkpoint 的软链接，加上指向 Cosmos-Reason2-2B 的配置。

得到什么：打印 `~/.cache/locoman/gr00t/<哈希>`。这个路径就是 `LocomanConfig.checkpoint` 要填的值。哈希由 checkpoint 和 Cosmos 的路径决定，换了 Cosmos 的位置就会得到一个新目录，1.4 节的配置要跟着改。

### 1.4 配置文件

所有入口都读同一个 `LocomanConfig`。可以用 `--locoman-config 文件` 给一个 JSON（冒烟入口叫 `--config`），也可以用 `--locoman-set 键=值` 逐项覆盖（冒烟入口叫 `--set`）。JSON 里只写和默认值不同的项：

```bash
mkdir -p outputs/locoman
cat > outputs/locoman/locoman.json <<'JSON'
{"checkpoint": "/home/<用户>/.cache/locoman/gr00t/<哈希>", "exec_steps": 40}
JSON
```

做什么：写一份本机的运行配置，其余字段用代码里的默认值。相对路径都相对仓库根。字段和默认值见 `src/locomani/locoman/config.py`。`exec_steps` 是学生的节奏：每推理一次，执行动作段（40 个动作）的前几个。默认是 10，这一轮用 40，理由见 3.2 节。

得到什么：`outputs/locoman/locoman.json`。

### 1.5 GR00T 环境

学生推理和训练要用 LocoMan 自己的 GR00T 树 `third_party/LocoMan/train/repo/Isaac-GR00T`，不用本仓库 `src/gr00t/` 下的那份。环境建在 `third_party/LocoMan/train/.venv-gr00t`，版本都来自这棵树的 `uv.lock`：Python 3.12、torch 2.9.0（CUDA 12.8 版）、DeepSpeed 0.17.6、transformers 4.57.3、peft 0.17.1。集群用的是另一套：Python 3.10、torch 2.7.0、DeepSpeed 0.20.2。按 Q9，学生只和本机重测的基线比，所以不用和集群对齐。

开始前要有：
- CUDA 12.8 工具包，本机在 `/usr/local/cuda-12.8`；DeepSpeed 要用它现场编译 CPU Adam。
- uv。
- 系统的 FFmpeg 4 到 7 的运行库，torchcodec 读视频要用；本机是 Ubuntu 22.04 自带的 4.4。

不要跑官方的 `bash train/setup_env.sh`。它会用 sudo 装 apt 包，还会多建一个用不到的 WB-WAM 环境。只跑它里面装 GR00T 的那一步：

```bash
export CUDA_HOME=/usr/local/cuda-12.8 UV_BIN=$(command -v uv) UV_CACHE_DIR=$HOME/.cache/uv
PATH=$CUDA_HOME/bin:$PATH bash third_party/LocoMan/train/scripts/setup_gr00t_n17.sh
```

做什么：建 Python 3.12 的环境，按锁文件装依赖并逐个校验哈希，然后把 GR00T 树以可编辑方式装进去。flash-attn 和 TensorRT 不装，模型会改用 PyTorch 自带的注意力实现。`UV_CACHE_DIR` 让它用本机已有的 uv 缓存；不设的话，它会在 `third_party/LocoMan/results/` 下面另建一份缓存。

得到什么：本机用了 40 秒，因为大部分包缓存里已经有了；缓存是空的时候要先下载几 GB。最后一行打印 `GR00T .../gr00t/__init__.py PyTorch 2.9.0+cu128 Transformers 4.57.3`。环境目录约 7.7 GB。

```bash
export G=third_party/LocoMan/train/.venv-gr00t/bin/python
$G -c "import torch; print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"
```

做什么：确认 torch 认得显卡。

得到什么：本机打印 NVIDIA GeForce RTX 5090 和 (12, 0)。RTX 5090 要 torch 带 sm_120 的内核，torch 2.9.0 的 CUDA 12.8 版带了。

```bash
export CUDA_HOME=/usr/local/cuda-12.8 PATH=$PWD/third_party/LocoMan/train/.venv-gr00t/bin:/usr/local/cuda-12.8/bin:$PATH
$G -c "import torch; from deepspeed.ops.adam import DeepSpeedCPUAdam as A; p = torch.nn.Parameter(torch.ones(8)); o = A([p], lr=0.1); p.grad = torch.ones(8); o.step(); print(p.data[:2])"
```

做什么：编译 DeepSpeed 的 CPU Adam 并走一步。单卡训练把优化器状态放在 CPU 上，用的就是它。第一次运行时现场编译，产物缓存在 `~/.cache/torch_extensions/py312_cu128/cpu_adam/`。

得到什么：打印两个 0.9。以后每次加载 CPU Adam，都要能在 PATH 上找到 ninja，而 ninja 在环境自己的 `bin` 里；所以训练前（3.8 节）都要先执行上面的 `export`，漏了会报 `verify_ninja_availability` 的错。

```bash
PYTHONPATH=src nohup setsid $G -m locomani.locoman.serve --endpoint tcp://127.0.0.1:5599 --policy gr00t \
  --locoman-config outputs/locoman/locoman.json --gr00t-root third_party/LocoMan/train/repo/Isaac-GR00T \
  > outputs/locoman/serve_check.log 2>&1 &
PYTHONPATH=src third_party/SIMPLE/.venv/bin/python -m locomani.locoman.evaluate run \
  --tasks Bimanual-Coordination/task1 --seeds-per-scene 1 --shard 0/30 --max-ticks 200 \
  --policy tcp://127.0.0.1:5599 --locoman-config outputs/locoman/locoman.json --out-dir outputs/locoman/serve_check
```

做什么：检查推理。第一条在 GR00T 环境里起推理服务。等 `serve_check.log` 打印 `serving` 那一行后，再跑第二条：它从 SIMPLE 环境连上服务，在 BC1 的第一个评测场景上只跑 200 tick，也就是 20 次推理。用的是 1.3、1.4 节准备好的运行时目录和配置。跑完用 `kill <进程号>` 停掉服务。

得到什么：
- 服务约 16 秒加载完，占显存约 6.7 GB。
- 评测约 9 秒，`outputs/locoman/serve_check/shards/shard_00.jsonl` 有一行，`ticks` 是 200。
- 200 tick 时判分器还没下结论，所以 `official_stop` 是 `v5_fall_cutoff`，这是正常的；`fall_official` 应为 `false`。
- 停服务时，日志最后一行的 `items` 是 20。

训练要等有了纠正数据才能跑（3.8 节）；环境装好后，可以先用 3.8 节第一条的 `--dry-run` 检查。本机检查通过：可训练参数 16.3 亿，CPU 上的优化器状态约 18.2 GiB，本机 62 GB 内存够用。

## 2 冒烟测试（替身场景，不需要第 1.3 节的数据）

替身场景用 SONIC 自带的 43 自由度 G1（带 Dex3 手）搭了一张桌子和一个盒子，有 `Stub/stand` 和 `Stub/lift_box` 两个任务。学生换成 `FakePolicy`，一个站着不动、带一点固定噪声的假策略。冒烟只查整条链路接不接得上，不代表任何真实成功率。渲染走 EGL，代码自己设 `MUJOCO_GL=egl`，显卡号取 `LocomanConfig.egl_device`（默认 0；这台机器上 1 号是核显）。

```bash
make test TESTS="tests/test_locoman_*.py"
PYTHONPATH=src third_party/SIMPLE/.venv/bin/python -m pytest -q tests/test_locoman_*.py
```

做什么：第一条在 `.venv_sim` 里跑全部 LocoMan 单元测试；第二条在 SIMPLE 环境里再跑一遍，把依赖 onnxruntime 和 mujoco 3.3.6 的测试也跑上。

得到什么：两条都全部通过，第一条会跳过依赖 ONNX 的测试。

```bash
PYTHONPATH=src third_party/SIMPLE/.venv/bin/python -m locomani.locoman.smoke runtime --out outputs/locoman/smoke_runtime
```

做什么：检查运行时底座的四项：
- `stand`：站立 300 tick，不倒；
- `rollout`：学生回合 300 tick；
- `snapshot`：从快照恢复，和从 t=0 重放，两种方式的状态哈希都要逐位一致；
- `server`：两个客户端同时请求批处理推理服务，结果要和直接调用相同。

得到什么：本机约 15 秒。最后一行是一个 JSON，四项都是 `true`，退出码为 0；有一项失败时退出码为 1。每项的数字写在输出目录的 `summary.json` 里。

```bash
PYTHONPATH=src third_party/SIMPLE/.venv/bin/python -m locomani.locoman.smoke teacher --out outputs/locoman/smoke_teacher
```

做什么：检查 Teacher 的四项：
- `primitives`：运动原语从复位起各跑一次，包括走路、转身、双臂抬起后放回（`arms_home`）、姿态，以及走近、抱住、抬起盒子；对比每个原语的指令值和实际值；
- `intent`：按意图选 token。学生的采样离意图够近就用学生的，否则直接编码，算作兜底，两种都记账；
- `takeover`：一次完整接管。先从学生失败的回合里找接管点，再由 Teacher 接管，最后交还学生；
- `determinism`：同一个回合接管两次，状态哈希要逐位一致。

得到什么：本机约 80 秒。最后一行 JSON 的 `ok` 为 `true`，退出码为 0；细节在 `teacher_summary.json`。替身上的学生站着不动，所以 Teacher 的 token 全部来自兜底。

```bash
export PY=third_party/SIMPLE/.venv/bin/python PYTHONPATH=src
SM="--set stub=true --set pool_dir=outputs/locoman/smoke_pools"
$PY -m locomani.bench.locoman pools --task stub_lift --pool P --count 2 $SM
$PY -m locomani.bench.locoman run stub_lift --ids stub_lift/P/0-1 --out outputs/locoman/smoke_rows.jsonl $SM
$PY -m locomani.bench.locoman harvest stub_lift --skills src/locomani/bench/locoman/seed \
  --out outputs/locoman/smoke_harvest --reps 1 --set stub=true --set render=true
```

做什么：把 RSI 适配器的三个入口各走一遍：
- `pools`：让学生从复位跑起，存下 2 个失败回合的接管点；
- `run`：用空种子包跑这 2 个 id，每局写一行 JSON；
- `harvest`：用同一个包在新种子上接管并录像。

空种子包一接管就交还，所以三条都不会救回任何一局。

得到什么：三条加起来约 35 秒，退出码都是 0：
- `pools` 打印 `"entries": 2`；
- `run` 每个 id 打印一行，里面有 `why=no_rescue tier=none`，最后是一行汇总 JSON；
- `harvest` 的汇总里 `no_rescue` 为 1，`smoke_harvest/shards/shard_00.jsonl` 有一行，没有 pkl。

想看到救回，可以换一份会抬盒子的技能包，用 `--skills` 指给它。本机试过一份手写的包：池里第 0 个 id 由整段接管救回（tier B，第 612 tick 成功），`harvest` 用它重放出一段 612 帧的视频和一个 pkl，`dataset.py` 能读。

## 3 一轮外循环（真实运行）

按方案的 Q12，先只跑一轮试点，这一轮 LLM 花费不超过 100 USD；学生没过就停下复盘。三个试点任务是 Bimanual-Coordination 的 task1、task3、task6，命令里写作 bc1、bc3、bc6（2026-12-16 起，BC3 换下了方案里的 BC2）。下面的 `$L` 指 `outputs/locoman/locoman.json`，`$R` 指这一轮的输出目录，`$G` 指 GR00T 环境的解释器：

```bash
export PY=third_party/SIMPLE/.venv/bin/python PYTHONPATH=src L=outputs/locoman/locoman.json R=outputs/locoman/round1
export G=third_party/LocoMan/train/.venv-gr00t/bin/python BASE=datasets/locoman/data/sonic_six_mujoco_left
mkdir -p $R
```

内存：每个仿真进程（评测、建池、采集）峰值约 4.8 GB，推理服务约 3 GB。本机 62 GB，同时最多开 6 个仿真进程。2026-12-16 一次开了 15 个，内存耗尽，systemd-oomd 把 VS Code 连同从里面启动的所有进程一起杀掉了；`nohup setsid` 躲不开这一点。长时间的批量任务放进单独的 systemd 单元，内存不够时只停这个单元：

```bash
systemd-run --user --unit=<名字> -p MemoryMax=32G <脚本>
```

### 3.1 起 GR00T 推理服务

```bash
systemd-run --user --unit=locoman-serve --working-directory=$PWD --setenv=PYTHONPATH=src -p MemoryMax=14G \
  -p StandardOutput=file:$PWD/$R/serve.log $PWD/$G -m locomani.locoman.serve --endpoint tcp://127.0.0.1:5555 \
  --policy gr00t --locoman-config $L --gr00t-root third_party/LocoMan/train/repo/Isaac-GR00T
```

做什么：在 GR00T 环境里加载 `LocomanConfig.checkpoint`，然后在本机 5555 端口提供批处理推理。后面所有仿真进程都用 `--policy tcp://127.0.0.1:5555` 连它，几个进程的请求会合并成一批送进 GPU。仿真进程这边只需要 pyzmq 和 msgpack，SIMPLE 环境里都有。

**同一份观测要多个样本（2026-12-22 起）。** Teacher 每 10 tick 做一次决策，每次向学生要同一份观测的几个样本（当时是 8 个）。原来服务对每个样本都把整个模型跑一遍，取特征时又把骨干多跑 7 遍，一次决策共 15 遍骨干。现在的做法：
- 客户端把这份观测只传一次；
- 服务对它只跑一遍骨干，动作头按 8 份噪声各跑一遍，一次一个样本。
- 样本不变。在 BC3 和 BC1 各一个真实观测上，新旧两个服务用同样的噪声，8 个样本和特征逐位相同。
- 耗时：一次决策从 0.56 秒降到 0.24 秒。3.10 第 3 步那次内环里工程师写的 BC3 包，同一个接管点跑一局，从 145 秒降到 78 秒，结果行除耗时外相同。
- 服务用的是启动时的代码。更新代码后要重启它：先执行下面停服务的那条命令，再重新起。没重启时新客户端照旧能用，只是没有提速。

**每次决策 4 个样本（2026-12-22 起，原来 8 个）。** 上面改完以后，一次决策剩下的时间主要是动作头，每个样本跑一遍，所以样本数减半再省一截。默认值是 `TeacherConfig` 的 `n_samples`，内环、采集和单独的 `run` 都用它。
- 耗时：一次决策从 0.24 秒降到 0.13 秒；上面那一局 BC3 从 78 秒降到 56 秒（最初 145 秒），结果行除耗时外相同。
- 这 4 个样本就是原来 8 个里的前 4 个：每个样本的噪声只由回合种子、第几次决策和样本序号决定（实测逐位相同）。
- 代价：学生的采样离 Teacher 的意图够近才会被采用，候选少了一半，被采用的机会也变小。到目前为止的真实回合里采样一次都没被采用过（兜底 100 %，第 4 节），所以现在的回合不受影响；以后调 `intent_tol` 时要记得这一点。
- 单次运行想换回 8 个：`run` 和 `harvest` 的命令里加一项 `--set`，键是 `teacher.` 加字段名 `n_samples`，值是 8。

得到什么：`serve.log` 的最后一行是一个 JSON，`serving` 是端口地址，`identity` 是 checkpoint 路径。停服务用下面这条，退出前它会打印请求计数：

```bash
systemctl --user stop locoman-serve
```

### 3.2 本机重测 70k 基线

```bash
for ts in pilot retention; do
  for i in 0 1 2 3; do
    nohup setsid $PY -m locomani.locoman.evaluate run --task-set $ts --out-dir $R/eval_70k_$ts --shard $i/4 \
      --policy tcp://127.0.0.1:5555 --locoman-config $L > $R/eval_70k_${ts}_$i.log 2>&1 &
  done
  wait
  $PY -m locomani.locoman.evaluate merge --task-set $ts --out-dir $R/eval_70k_$ts --num-shards 4
done
```

做什么：在官方评测场景上跑当前学生（checkpoint-70000）。`pilot` 是三个试点任务，每个任务 30 种场景配置（20 个场景，加上其中 10 个改了站位的扰动版本），每种 2 个种子，一共 180 局。`retention` 是 5 个保留任务（方案 Q21 的 6 个去掉 BC3），一共 300 局，用来查训练会不会让别的任务变差。每组分 4 个进程跑，跑完再合并（Q9：以后只和本机这份基线做配对比较，不和集群的数字比）。

得到什么：`$R/eval_70k_pilot/all_eval_results.jsonl` 和 `$R/eval_70k_retention/all_eval_results.jsonl`，一局一行。`merge` 会检查每一局刚好出现一次、而且都用同一个策略，不满足时报错。

节奏：2026-12-16 在试点任务上用新代码把 70k 按五种节奏各测了 180 局（`--locoman-set exec_steps=N`，每种 6 个进程）：

| `exec_steps` | BC1 | BC3 | BC6 | 合计 |
|---|---|---|---|---|
| 5 | 13/60 | 38/60 | 52/60 | 57.2 % |
| 10（代码默认） | 22/60 | 39/60 | 50/60 | 61.7 % |
| 20 | 33/60 | 40/60 | 54/60 | 70.6 % |
| 30 | 42/60 | 41/60 | 49/60 | 73.3 % |
| 40 | 45/60 | 44/60 | 54/60 | 79.4 % |

节奏越长越好，和上游 Commit-VLA 的结果同向（fixed10 52.3 % → fixed40 65.4 %，那是 36 个任务）。40 和 10 的 95 % 区间不重叠（73–85 % 对 54–68 %）。所以这一轮的基线、失败池和候选评测都用 40，1.4 节的配置里写着。节奏 40 的试点基线就是这次的结果，已复制到 `$R/eval_70k_pilot/`，3.2 节只需要再测 `retention`。结果在 `outputs/locoman/cadence_sweep/exec<N>/`。

每一行评测结果都记着 `exec_steps`（没有这一项的旧结果按 10 算）：`run` 续跑时、`merge` 和 `report` 都拒绝混用不同的节奏，失败池也拒绝节奏不同的运行。

基线要用 2026-12-16 以后的代码测。那天环境改成每个 tick 的物理子步之后再调一次 `mj_forward`，和官方评测器一样，这样相机、判分器和学生的状态都对应同一时刻。物理轨迹不变，但图像和接触会有细微差别，学生的动作和判分也会跟着变。在这之前测的结果不能和候选配对。

### 3.3 风险模型（第一轮可以跳过）

```bash
for i in 0 1 2 3; do
  nohup setsid $PY -m locomani.locoman.collect collect --out-dir $R/collect --shard $i/4 \
    --policy tcp://127.0.0.1:5555 --locoman-config $L > $R/collect_$i.log 2>&1 &
done
wait
$PY -m locomani.locoman.train_risk --mc-dir $R/collect/mc_shards --out-dir $R/risk --device cuda
```

做什么：先让学生在三个试点任务的原始轨迹场景上各跑一局。再从回合中途的若干点各续跑 3 次，用续跑的输赢给这些点标失败概率。最后用这些标注训练风险模型（Q22）。风险模型本来是用来选接管点的，但适配器现在还没有读它（第 4 节），所以第一轮可以先跳过。

得到什么：`$R/collect/mc_shards/` 下的标注样本；`$R/risk/risk_best.pt` 和 `$R/risk/risk_metrics.json`，后者里有验证集上的 AUROC。

### 3.4 失败池

```bash
B="--set policy=tcp://127.0.0.1:5555 --set student=gr00t-70k --set render=true --set locoman_config=$L"
B="$B --set judge=placed --set pool_dir=outputs/locoman_bench_pools_placed"
for t in bc1 bc3 bc6; do
  for p in P A S; do $PY -m locomani.bench.locoman pools --task $t --pool $p --count 60 $B; done
done
```

做什么：让学生在三个任务的 `train_raw` 场景上从复位跑起，每遇到一次失败就存一个接管点。三个池各有用途：P 是诊断池，A 是验收池，S 是封存集；它们的场景互不重叠。每个任务每个池 60 个，一共 540 个。

**判定器和重跑（2026-12-20 起）。** 建池有两条规则，都是为了让池里只留下 Teacher 真正要解决的失败：
- `judge=placed`：失败按严格判定算（`PlacedJudge`，六条检查见 3.6）。学生只拿到官方成功、箱子没放稳的局也算失败，会进池。接管点的快照带着这个判定器，所以之后 RSI 内环里的每一局、验收门和封存集都按它判胜负，不用另外设置。不写 `judge` 时是官方判定器（`official`），替身任务只能用它。
- `root_reruns=2`（默认值）：找到接管点以后，让学生从这个接管点自己再跑 2 次，每次换一条噪声流；只要有一次成功，这个接管点就丢掉（日志里记 `flaky`），两次都失败才进池。原因：学生的失败有一部分时好时坏，Teacher 什么都不做、立刻交还也能“救回”（第 4 节）。`--set root_reruns=0` 关掉。

池子记下建它时的 `judge` 和 `root_reruns`。往池里再加条目时两者要和原来一致；`run` 和 `check` 要求 `judge` 一致，否则拒绝。旧池（2026-12-17，官方判定、没有重跑）留在 `outputs/locoman_bench_pools`，不要和新池混用。

BC6 的候选从扰动站位开局（`src/locomani/bench/locoman/config.py` 的 `PERTURBED_START`）。原因：节奏 40 下 BC6 从普通站位几乎不失败（评测场景 1/40，`train_raw` 候选 2/96），从扰动站位 5/20；只用普通站位，每个池要走约 3000 个候选。偏移由官方扰动的生成函数给出（`manifest.py` 的 `stance_perturbation`，`pert_seed` 取 `rep+1`），同一场景的每次重复站在不同位置。接管回合会恢复接管点的快照，站位就在快照里；条目里记着 `start` 和 `stance_offset`。改了某个任务的开局方式之后，它的旧池子会被拒绝。BC1、BC3 从普通站位开局。

同一个池不能同时有两个进程在建（建池不加锁），不同的池可以并行；同时最多 6 个进程（见第 3 节开头的内存说明）。

BC1 的 `train_raw` 只用 39 个场景，第 0 个不用：它是旧版手推车，没有官方判分器要找的顶板，判分器建不起来。被排除的场景列在 `manifest.EXCLUDED_TRAIN_RAW`，环境也拒绝打开它们。BC3、BC6 的 40 个都能用。

几个参数和用法：
- `--count` 是这次要再加的个数。中断后重跑，会从上次走到的候选接着走。
- `student` 是给这份 checkpoint 起的名字。池子会记下它，之后换一个学生来跑这些池会被拒绝。
- 加 `--dry-run` 只列出要走的候选，不真跑。

本机 2026-12-16 实测（官方判定、不重跑，节奏 40，同时 6 个进程）：BC1 走了 546 个候选，失败 33 %，三个池约 45 分钟；BC3 走了 778 个，23 %，约 1.5 小时；BC6（扰动开局）走了 753 个，24 %，约 45 分钟。540 个条目一共约 1.6 小时。

本机 2026-12-20 用严格判定加 2 次重跑试建了三个小池（同时 2 个进程，池子在临时目录里，没有进 `outputs/`）：

| 任务 | 走过的候选 | 学生成功 | 时好时坏，丢掉 | 进池 | 每个候选 |
|---|---|---|---|---|---|
| BC1 | 29 | 7（24 %） | 2（7 %） | 20（69 %） | 约 20 秒 |
| BC3 | 37 | 19（51 %） | 6（16 %） | 12（32 %） | 约 30 秒 |
| BC6 | 17 | 9（53 %） | 0 | 8（47 %） | 约 14 秒 |

和官方判定相比，学生的失败多了很多：BC1 从 33 % 到 76 %，BC3 从 23 % 到 49 %，BC6 从 24 % 到 47 %。BC3 的失败里有三分之一时好时坏，BC1 只有一成，BC6 这次没有。按这些比例估算，9 个池建满 540 个条目要 2.5 到 3 小时（同时 6 个进程），最慢的是 BC3 的三个池。

本机 2026-12-20 晚按这两条规则把 9 个池建到了 `outputs/locoman_bench_pools_placed/`（`scripts/locoman/1b_pools.sh 1`，同时 6 个进程）。540 个条目全部建满，用时 2 小时 26 分钟：

| 任务 | 池 | 走过的候选 | 时好时坏，丢掉 | 进池 |
|---|---|---|---|---|
| BC1 | P | 125 | 11 | 60 |
| BC1 | A | 109 | 8 | 60 |
| BC1 | S | 150 | 9 | 60 |
| BC3 | P | 212 | 52 | 60 |
| BC3 | A | 127 | 21 | 60 |
| BC3 | S | 144 | 40 | 60 |
| BC6 | P | 144 | 6 | 60 |
| BC6 | A | 152 | 7 | 60 |
| BC6 | S | 150 | 8 | 60 |

三个任务合计：BC1 走了 384 个候选，丢掉 28 个；BC3 走了 483 个，丢掉 113 个；BC6 走了 446 个，丢掉 21 个。

得到什么：`<pool_dir>/train_raw/<任务>/<池>/` 下面三样东西：`entries.jsonl`、`meta.json` 和 `roots/*.pkl`（`pool_dir` 默认是 `outputs/locoman_bench_pools`，第 1 轮的脚本用 `outputs/locoman_bench_pools_placed`）。`meta.json` 里的 `flaky` 是丢掉的接管点个数。官方评测场景在每一层都会被拒绝。每个接管点的 pkl 里存的是官方判分器的状态，不是判分器对象本身；读回时在当前场景上重建判分器，再把状态装回去。每个接管点还存着学生从复位到接管点的动作，3.6 节要用。

### 3.5 RSI 内环

```bash
S=$HOME/workspace/code/rsi-scene/locoman-bc-round1 LPY=$PWD/third_party/GR00T-WholeBodyControl/.venv_sim/bin/python
python3 scripts/rsi/sandbox.py $S locoman_bc
```

做什么：建一个沙盒：把当前提交导出到 `$S`，再在里面抽诊断池（每个任务 20 个）和验收池（每个任务 20 个）。只抽 id，不跑仿真。

得到什么：`$S` 下的沙盒，诊断池在 `$S/outputs/scene_rsi_20261016/locoman_bc/pool_diag/`。

然后改沙盒里的 `scripts/rsi/families/locoman_bc.json`，把 `bench.config` 改成真实学生：

```json
"config": {"policy": "tcp://127.0.0.1:5555", "student": "gr00t-70k", "render": true, "locoman_config": "outputs/locoman/locoman.json",
           "pool_dir": "outputs/locoman_bench_pools_placed", "judge": "placed"}
```

`pool_dir` 和 `judge` 要和 3.4 建池时一致：`judge` 和池子记下的不一样，每一局都会被拒绝。

`bench.root` 是适配器运行的那份代码，相对路径都相对它；默认是这台机器上的仓库。换机器时要改；长时间运行前最好指向一个固定在某个提交上的 worktree，免得改着代码影响正在跑的循环。

```bash
cd $S && $LPY scripts/rsi/loop.py run locoman_bc --stub --max-iters 1; cd -
cd $S && RSI_COST_CAP_USD=100 RSI_GPUS=0 nohup setsid $LPY scripts/rsi/loop.py run locoman_bc > loop.log 2>&1 &
cd $S && $LPY scripts/rsi/loop.py status locoman_bc; cd -
```

做什么：
1. 第一条跑一次假迭代：角色的回答是写死的，不调用模型；现任在诊断池上真实跑一遍，验收门只做静态检查。
2. 第二条在后台跑真实内环。各角色改写 Teacher 技能包，验收门在验收池上和现任做配对比较。花费到 100 USD 就停。
3. 第三条随时看进度。

**技能包看得到的目标信息（2026-12-20 起）。** 技能包通过 `env.view` 读仿真真值。原来只有机器人自己、物体和进度，看不到要把箱子放到哪里、箱子原来放在什么上面；`goal()` 在三个任务里返回的都是箱子当前的位置。现在有：

| 调用 | 给出什么 |
|---|---|
| `env.view.region()` | 任务要把物体放到的那个面，取自判定器自己的放置检查：所在物体的名字、面的中心、法向、轮廓的角点、上方净空（`ceiling`，没有遮挡时是 `None`）、是否要求松手（`release`） |
| `env.view.goal()` | 物体保持当前姿态、平放在这个面正中时，它的 `pos` 应该在的位置 |
| `env.view.support()` | 开局时物体下面那个固定的面：名字、顶面高度、轮廓。机器人走近时不能撞上它的边 |
| `env.view.target()`、`objects()` 里的 `center` | 物体包围盒的中心。`pos` 是物体的原点，不一定在中心 |

三个任务各取一个训练场景核对过（2026-12-20，和场景里的几何体逐项对照）：

| 任务 | `region()` | `support()` | 要注意的 |
|---|---|---|---|
| BC1 | 手推车的顶板，轮廓 0.92 × 0.68 m，中心高 0.409 m | 桌子，顶面高 0.824 m，轮廓 1.208 × 0.802 m | 顶板前倾 3°，`center` 的高度取的是板的最高点，板中心实际低约 2.4 cm |
| BC3 | 货架从下往上第二层，轮廓 0.276 × 0.501 m，高 0.439 m，`ceiling` 0.272 m | 货架第三层，顶面高 0.742 m | 箱子的原点在底面上，`center` 比 `pos` 高 6.2 cm；箱子比层板深，放上去会探出一截 |
| BC6 | 桌面，轮廓 0.9 × 0.8 m，高 0.74 m，`release` 是 `False`（不要求松手） | 地面（没有轮廓） | 箱子高 0.48 m，`goal()` 的高度是 0.98 m |

`half_extent` 的算法也改了：原来网格物体的三个方向都取包围球半径，BC3 箱子的半尺寸报成 0.32 × 0.31 × 0.27 m，实际是 0.15 × 0.20 × 0.06 m。现在按每个几何体自己的包围盒算；BC1、BC6 的箱子是长方体，数值没有变。

验收：把第 4 节的手写 BC1 流程改成只从门面取手推车顶板和桌边的位置（`probe/flow_v6/skill.py`，不再用场景常数，也不越过门面读场景），在 20 个接管点上各跑 1 次，救回 12 个；用场景常数的同一版流程救回 11 个，救回的点除多出的 1 个以外相同。

**走路和伸手的原子技能（2026-12-20 起）。** 第 4 节的手写流程探测里，接管时学生双臂已经伸向箱子的 11 个接管点全部失败。原因有三个，都在 `src/locomani/locoman/teacher/motor.py`：

| 现象 | 原因 | 改法 |
|---|---|---|
| `reach` 收不回手，手掌离目标 4–32 cm | 调用时没给手掌朝向，`reach` 仍把朝向锁在起始值；肘部又不许折过直角 | 没给朝向、手里也没夹着东西时：朝向放开，肘部可以折到关节下限（−60°），腿和腰尽量留在原位。给了朝向或夹着东西的 `reach` 和原来一样 |
| 双臂前伸时 `walk_to` 原地不动，直到超时 | 每 25 tick 重新规划一次；第一只脚还没抬起，新规划又让这一步从头开始 | 机器人还站在一个走路规划上时，这个规划保留 1 s（`walk_start_s`、`walk_start_speed`） |
| 侧向小步走过头 13–17 cm | 侧向一步有 0.25–0.3 m，停得晚 | 一开始就是侧向的走路提前停（`side_lead_s`） |

改前改后各跑一遍手写流程（BC1 的 20 个接管点各 1 次，70k 学生，`judge=placed`，预算放宽到 840 tick（`max_teacher_ticks`，当时默认 600），`reach` 之后的稳定时间 0.5 s（`reach_settle_s`，当时默认 1.2 s）；改后那一遍用的是上面只读门面的流程）：

| | 改前 | 改后 |
|---|---|---|
| 严格救回 | 7/20 | 12/20 |
| 其中双臂前伸的 11 个点 | 0/11 | 3/11 |
| 其中双臂下垂的 9 个点 | 7/9 | 9/9 |
| 收手到位（双臂前伸的点） | 0/11 | 5/11 |
| 走到箱子前到位（双臂前伸的点） | 3/10 | 8/11 |
| 抱着箱子走到手推车前到位 | 8/9 | 10/12 |
| 替身上 15 种走法，双臂下垂 | 11/15 | 13/15 |
| 替身上 15 种走法，双臂前伸 | 2/15 | 14/15 |

还试过一条规则，没有留下：目标不在正前方、朝向又差得多时，先原地转身再走。用场景常数的流程在同样 20 个点上，带这条规则救回 9/20，不带 11/20；抱着箱子走到位 7/11 对 10/12，走到箱子前两边一样。抱着箱子原地转约 2.5 rad，骨盆会漂约 10 cm，剩下的侧向余差走不掉。

还没解决的：
- 真实场景的回合不是确定的：同一份代码、同一个接管点重跑，一次超时、一次救回。20 个点上相差 1–2 个点不算差别。
- 收手仍有 6/11 不到位，差 3.4–9.3 cm（改前 4–32 cm）。
- 收手没到位的点里有 3 个，接下来走到箱子前仍然超时。
- 双臂前伸的点上，夹箱子前的那次伸手是下一个卡点：9 局里只有 2 局到 3 cm 以内，其余差 4.6–13.4 cm。这次伸手带手掌朝向，走的还是原来的解法，上身前倾 25–29°。2026-12-21 加了 `arms_home`，见下面“第十个原子技能”。
- `walk_to` 走不掉 8–13 cm 的侧向余差（侧向一步比它大），会来回挪到超时；它报“到位”的标准是离目标 12.5 cm 以内。2026-12-21 量了这件事并改了结果的报法，见下面“走路的余差”。
- 抱着箱子向前走有时原地碎步（一个点 290 tick 只走了 0.18 m）。
- 替身上还有 3 种走法失败：双臂下垂时 `(0.45, 0.19)` 转 −0.665 rad 和 `(0.5, 0)` 转 0.5 rad 停在 13–15 cm 外，双臂前伸时 `(0.3, 0.3)` 超时。

逐局结果在 `outputs/locoman/probe_bc1_flow_20261220/probe/batch/`：`T2` 是改前，`F6` 是改后（最终代码），`M2` 和 `M3` 是带和不带转身规则的对比；替身上的走法在 `motorfix/side2/`（`V0` 改前，`Vg` 改后）。

**第十个原子技能 `arms_home`（2026-12-21 起）。** 双臂前伸的接管点卡在夹箱子前的那次伸手。流程先用 `reach` 把手收回胸前，肘部折过了直角；接下来带手掌朝向的 `reach` 从这个姿势出发，解出来的关节留在起始值附近，手臂展不开，只能靠上身前倾去够。箱子离得一样远时，从下垂的双臂出发就没有这个问题。

`arms_home()` 在 `src/locomani/locoman/teacher/motor.py` 里：
- 把腰和双臂按关节轨迹放回规划器的站立姿势（双臂下垂），同时张开手。不做 IK；腿和骨盆的参考不动。
- 时长按摆动最大的关节 1.5 rad/s 算，最短 0.8 s（`arms_home_speed`、`arms_home_min_s`）。真实场景里用了 50–78 tick。
- 所有手臂关节离站立姿势不超过 0.15 rad 才算到位（`arms_home_tol`）；没到位时，结果里的 `arm_err_joint` 是差得最多的关节。
- 它会结束夹持并张开手，手里有东西时不能用。
- 技能包的静态检查放行了这个名字（`src/locomani/bench/locoman/guard.py`），规则说明里写了用法和限制（`scripts/rsi/rules_notes/locoman.md`）。

三种做法的对比。BC1 双臂前伸的 11 个严格接管点各跑 1 次，70k 学生，`judge=placed`，默认预算 2000 tick，`reach_settle_s` 0.5 s（当时默认 1.2 s）；流程是 `probe/flow_v7/skill.py`，三组只差接管后的第一步。伸手的三列只算走到箱子前到位、箱子够得着的局：

| 接管后的第一步 | 救回 | 伸手到 5 cm 以内 | 伸手误差中位 | 上身前倾中位 |
|---|---|---|---|---|
| 收手（原来的做法） | 4/11 | 3/7 | 6.6 cm | 25° |
| `arms_home` | 7/11 | 8/10 | 3.0 cm | 10.5° |
| 先收手，再 `arms_home` | 5/11 | 9/10 | 3.2 cm | 14° |

再用只做 `arms_home` 的流程把 20 个接管点各跑 1 次（`probe/flow_v8/skill.py`；和上表第二行相比，少了 `arms_home` 之前单独松手的 0.3 s，由 `arms_home` 自己张开手）：

| | 改前（上面的 `F6`，预算 840 tick） | `arms_home`（`G8`） |
|---|---|---|
| 严格救回 | 12/20 | 15/20 |
| 其中双臂前伸的 11 个点 | 3/11 | 6/11 |
| 其中双臂下垂的 9 个点 | 9/9 | 9/9 |
| 伸手到 5 cm 以内（双臂前伸的点，算法同上表） | 3/7 | 8/10 |

15 局都是 B 类，Teacher 段 603–815 tick，兜底占 100 %。双臂下垂的 9 个点不调用 `arms_home`，逐阶段的数值和改前相同。

还没解决的：
- `arms_home` 需要手下方有空间。下垂时手掌点在骨盆前 0.19 m、比骨盆低 0.10 m，低于桌面（0.824 m）。接管时骨盆离桌边 0.27–0.38 m、手在桌面上方的点，手会落在桌面上，结果是没到位（手臂关节差 16–41°，20 点那一遍里差得最多的都是腕关节）。两次共 22 次调用里有 11 次这样。之后的伸手到 5 cm 以内：落在桌面上的 8/11，正常到位的 8/9。先后退再放手臂要多走两段路，时钟不够（下一条），没有试。
- 回合时钟成了新的卡点。BC1 一局 1000 tick，接管点在第 160 tick，只剩 840 tick；救回的局用到第 699–975 tick。第一张表的三组里有 6 局是流程还在做、时钟先到：有的走到箱子前就用了 211–673 tick，有的抱着箱子走用了 158–230 tick。20 点那一遍里还有 1 局，抱着箱子走了 500 多 tick 没走到。
- 场景 33 的箱子离桌边最远，手够不着，三种做法都失败（1 个点）。
- 同一个点重跑结果会变：第 12 个点在第一张表的三组里都救回，在 20 点那一遍里没抬起箱子。

逐局结果在 `outputs/locoman/probe_bc1_flow_20261220/probe/batch/`：`H0a`、`H0b` 是只收手，`H1a`、`H1b` 是只做 `arms_home`，`H2a`、`H2b` 是先收手再做，`G8-0` 到 `G8-3` 是 20 个点，`DG1` 是手臂碰到什么的诊断（`probe/diag_home/skill.py`）。

**带朝向的 `reach` 从折肘姿势起步（2026-12-21 起）。** 上面第一条限制的另一条路：不放下手臂，让收手之后的那次伸手自己解得好一点。

先在替身模型上离线算 IK（只算计划，不跑物理）。原先以为换一个起解姿势就行，结果不是：把求解的初值换成站立手臂，解不变；把第一段改成关节空间插值，解也不变。起作用的是 IK 的锚定姿势，它决定两件事：解出来的关节往哪个姿势靠，重心按哪个姿势的重心来平衡。把锚定姿势里的手臂换成站立手臂以后，从收手姿势出发的解和从下垂双臂出发的几乎一样：

| 手掌目标在骨盆前 | 0.38 m | 0.40 m | 0.42 m |
|---|---|---|---|
| 收手姿势出发，原来 | 前倾 12.0° | 16.6° | 21.4° |
| 收手姿势出发，锚定站立手臂 | 1.9° | 8.5° | 15.0° |
| 下垂双臂出发 | 1.5° | 8.3° | 14.8° |

实现在 `reach` 里（`src/locomani/locoman/teacher/motor.py`）：带 `rot`、不保持夹持、起步时有肘关节折过这次求解允许的下限（5°）时，求解器锚定在“实测的腿和腰加规划器的站立手臂”上，路径仍从手掌的实际位置出发；结果里 `folded_start` 为真。其他 `reach` 不走这条分支。

真实场景：只收手的流程在 11 个双臂前伸的接管点各跑 1 次（`A0`；`flow_v8`，`HOME` 设 0），和改前的只收手、`arms_home` 比。伸手的四行只算走到箱子前到位、箱子够得着的局：

| | 收手，改前（`H0`） | 收手，改后（`A0`） | `arms_home`（`H1`） |
|---|---|---|---|
| 救回 | 4/11 | 3/11 | 7/11 |
| 没走到箱子前 | 3 局 | 3 局 | 0 局 |
| 伸手时上身前倾中位 | 25° | 14° | 10.5° |
| 前倾超过 20° | 5/7 | 2/7 | 0/10 |
| 伸手误差中位 | 6.6 cm | 5.2 cm | 3.0 cm |
| 伸手到 5 cm 以内 | 3/7 | 3/7 | 8/10 |

结论：
- 前倾少了将近一半，手掌误差只小了一点，救回数没有变多（差 1 局，在重跑的波动之内）。
- 收手这条路还输在走路上：手收在胸前走到箱子前，11 个点里有 3 个超时；先做 `arms_home` 的一个都没有。
- 所以 `arms_home` 仍是首选。这个改动的作用是：流程收手后直接伸手时，不再那么容易前倾。“手落在桌面上”的那一半没有因此解决。

逐局结果在同一目录的 `A0-0` 到 `A0-5`，离线 IK 的脚本是 `seed/ik_seed.py`。

**省时钟（2026-12-21 起）。** BC1 接管后只剩 840 tick，判定还要箱子静止 50 tick。上面 20 点那一遍里，救回的局用了 603–815 tick；有两次是各阶段都做完了，只差 22 和 28 tick 的静止时间。各阶段的耗时（tick）：`arms_home` 50–78，走到箱子前 33–214，伸手 119，夹和握 70，抬起 65，抱着箱子走 70–211，放下 111，松手 30。

试了四件事，留下两件：

| 做法 | 结果 | 处理 |
|---|---|---|
| `reach` 的稳定时间默认 1.2 s 改 0.5 s（`reach_settle_s`） | 3 个点对比，都救回；伸手、抬起、放下各少 35 tick；Teacher 段 −98、−95、+3 tick | 采用，改了默认值 |
| `reach` 加 `settle` 参数，放下时设 0 | 9 个双臂下垂的点全部救回，放下之前逐 tick 相同；Teacher 段少 1–48 tick，中位 30 | 采用 |
| 抬起时也设 0 | 一起救回的 11 个点中位少 78 tick，但 9 个双臂下垂的点丢了 2 个：抱着箱子走了 393 和 508 tick 没走到，另一个走了 347 tick | 不采用，写进规则说明 |
| 走路进入近区立即停、已在站位 12.5 cm 内就不走 | 一起救回的 12 个点中位少 13.5 tick（约 2 %），丢了 1 个原本每次都救回的点 | 不采用，代码已撤 |

说明：
- 稳定时间是 `reach` 走完最后一段后等手掌到位、并按实测偏差重解的时间。手里有箱子时手掌到不了 1.5 cm 以内，这段时间总会用满。0.5 s 够做一次修正（35 tick），1.2 s 做两次（70 tick）。之前所有真实场景的结果都是用 0.5 s 跑的，改默认值以后不传参数就和那些结果一致：最终代码不带任何覆盖重放 3 个点，和 `G8` 逐 tick 相同。
- 抬起那一步不能省。不等修正时箱子被举得偏低，之后抱着走容易卡住。反过来，抬起用 1.2 s 时，3 个点抱着箱子走都更快（61–106 tick，0.5 s 时是 68–210 tick）。流程可以按步骤设：`reach(..., settle=s)`。
- 走路是耗时不稳的部分。走到箱子前 0.39–0.51 m 并转 21–71°，用了 76–254 tick（中位 172）；目标偏在身体侧面时一步一步横移，最快也要 172 tick。不到 0.2 m 的短距离用了 33–235 tick（中位 59），走完还差 0.04–0.11 m。抱着箱子原地转 101–122° 用了 85–149 tick。这部分受规划器限制，这次没有找到有效的改法。

这些数字和用法写进了规则说明的 The clock 一节（`scripts/rsi/rules_notes/locoman.md`）。逐局结果在同一目录：`S12` 是 1.2 s，`V9-0` 到 `V9-4` 是两个走路改动（`probe/flow_v9/skill.py`），`X10-0` 到 `X10-4` 是抬起和放下都设 0（`probe/flow_v10/skill.py`），`L10-0` 到 `L10-4` 是只有放下设 0，`R8` 是最终代码的重放；分析脚本在 `clock/`。

**走路的余差（2026-12-21 起）。** `walk_to` 停在离目标 12.5 cm 以内就报到位；停下时离目标还差的那一段，下面叫余差。前后方向的余差可以再走掉，侧向的走不掉。

先量了它多常见、影响多大。数据是前面几批里录下的 136 次走路：`G8` 和 `X10` 各 20 个点，`H0`、`H1`、`H2`、`A0` 各 11 个双臂前伸的点。同一批点重复跑，不是独立样本。

| | 走到箱子前（84 次） | 抱着箱子走（52 次） |
|---|---|---|
| 报到位 | 78 | 41 |
| 侧向余差超过 5 cm | 37 | 31 |
| 侧向余差超过 8 cm | 15 | 18 |

- 对结果的影响小。抱着箱子走、侧向差 8 cm 以上的 18 次里，17 次箱子仍然放好了：`reach` 的目标是世界坐标，全身 IK 会补上这段差。走到箱子前、报到位但侧向差 8 cm 以上的有 10 次，之后伸手的误差中位是 6.0 cm，其余是 3.4 cm；这 10 次里难的接管点偏多，差别不能都算在余差上。
- 对时间的影响大一些。走到箱子前的 84 次里，有 24 次在离目标 0.2 m 以内发了两次以上侧向走路规划，用时中位 146 tick，其余是 63 tick。从轨迹看，这时机器人每 25–50 tick 收到一次 0.4 m/s 的侧向规划，骨盆在晃但迈不出一步，持续 140–240 tick，最后被速度提前量判成“已到”，停在 10–11 cm 外。

再查规划器里有没有侧向小步（替身模型，双臂下垂；脚本是 `side3/plan_probe.py` 和 `side3/step_stub.py`）：
- 只看规划：慢走模式侧向 0.1 / 0.2 / 0.4 m/s，规划出的根位移是 0.11 / 0.21 / 0.43 m；其他带风格的走路模式在同样速度下位移相同；规划器的指定目标输入，每次规划走完偏移的 55–60 %。
- 实际跟踪（8 种 5–13 cm 的移动）：前后 10 cm 能走到 1.7–2.2 cm 以内。侧向的三种做法都不行：现在的 `sidestep` 不动；按“距离除以 1 s”给慢速规划，机器人移动不到 2 cm；用指定目标并重复规划，245 tick 移动不到 2 cm。
- 结论：规划里画得出小步，跟踪器不执行。规划器里没有侧向小步，这条路不用再试。

改了三处（用户 2026-12-21 选的做法：不加新的原子技能）：
1. `walk_to` 的结果分开报余差：`ahead_err_m`（正数表示目标还在前面）和 `side_err_m`（正数表示目标在左边），按要求的最终朝向算。超时的结果也带这些数。
2. 原地踏步的走路提前结束。发走路规划期间，离目标的距离变化不超过 3 cm、朝向误差变化不超过 0.15 rad，这样持续 2 s，就算原地踏步（`walk_stall_s`、`walk_stall_m`、`walk_stall_rad`；`walk_stall_s` 设 0 就关掉）。这时在 12.5 cm 以内的，转到最终朝向并站稳，报到位；更远的立刻站住，报没到位。两种情况下结果里的 `stalled` 都为真。判据是“没有变化”，不是“没有更近”：替身上向后走 0.3 m 会先向前漂 10 cm 再走到，按“没有更近”会把它截掉。
3. 规则说明加了 The rest a walk leaves 一节（`scripts/rsi/rules_notes/locoman.md`）：12 cm 以内的侧向余差不要重走，按骨盆实际站的位置伸手；`stalled` 之后不要原样重走。

验证：

| 检查 | 结果 |
|---|---|
| 在 136 次录下的走路上离线估计 | 规则会触发 10 次。7 次是本来就失败的走路，能早 150–340 tick 结束；另外 3 次触发时停在 10.2、12.4、13.9 cm 外 |
| 替身上 15 种走法，双臂下垂和前伸各一遍，带规则对不带 | 30 次里 29 次相同；双臂前伸的 `(0.3, 0.3)` 从 282 tick 超时变成 258 tick 判原地踏步，两边都没走到 |
| 真实场景 20 个点（`W12`，流程同 `G8`） | 救回 14/20，`G8` 是 15/20。34 次走路里规则一次都没触发。双臂下垂的 9 个点全部救回，每个阶段结束的 tick 和 Teacher 段的长度都和 `G8` 相同 |
| 差的那个点（第 15 个）各重跑 3 次 | 新代码救回 1/3，提交的代码救回 2/3。新代码的 4 次里规则都没触发 |
| 只收手的流程，3 个点（`T12`） | 触发 1 次：第一次走路 302 tick 超时，重走时 120 tick 就判原地踏步，离目标 0.32 m。这一局仍然失败 |

结论：
- 规则不触发时，发给规划器的指令和改前相同。所以第 15 个点的差别是重跑的波动：这个点上同一份代码也是有时救回、有时失败。
- 典型的来回挪没有变快。那种情况下余差和朝向一直在变，规则不触发。规则只截断走不动的走路，省下的 tick 留给流程做别的；这次触发的那一局没有因此救回。
- 这次改动的作用主要在信息上：技能包能看到余差在哪个方向，规则说明告诉它什么时候不要重走。`W12` 的 34 次走路里，侧向余差超过 5 cm 的有 14 次，超过 8 cm 的有 4 次。
- 侧向小步本身没有解决。

逐局结果在同一目录：`W12-0` 到 `W12-4` 是 20 个点，`T12` 是只收手的 3 个点，`R11a` 到 `R11c`、`R12a` 到 `R12c` 是第 15 个点在提交的代码和新代码上的重跑；离线估计、替身上的对比和分析脚本在 `side3/`。

**验收门和接管预算（2026-12-21 起）。** 验收门除了胜负，只多看一条（Q17 B）：可学性损失不明显变差，也就是候选的平均损失不比现任高出 5 % 以上。

下面两个比例只记数，不设上限（用户 2026-12-21 决定）：

| 比例 | 原来的上限 | 现在 |
|---|---|---|
| B 类（整段接管）占救回局数 | 30 % | 只记数 |
| 兜底 token 占 Teacher tick | 20 % | 只记数 |

每次接管的预算 `max_teacher_ticks` 同一天从 600 tick 改成 2000 tick（40 s）。2000 是实现时选的数，用户只说要加大：

| 任务 | 一局的长度 | 严格池的接管点之后还剩 |
|---|---|---|
| BC1 | 1000 tick | 840–960 tick |
| BC3 | 1950 tick | 1790 tick |
| BC6 | 850 tick | 290–690 tick |

预算比哪个任务的一局都长，所以 Teacher 可以一直做到判定成功或回合结束，中途不会被强制交还。

为什么改：严格判定下，一次救回就是 Teacher 把剩下的流程整段做完。上面改后的那一遍手写流程，救回的 12 局里 11 局是 B 类，这 11 局的 Teacher 段 603–806 tick，12 局的兜底都占 100 %。按原来的预算和两个上限，这 12 局全都不算数。

已经建好的沙盒不受影响：沙盒里的验收门和族配置是建它那次提交的拷贝。要用新规则，先提交，再按 3.10 第 2 步换一个新沙盒。

得到什么：账本在 `$S/outputs/scene_rsi_20261016/locoman_bc/loop/`；验收门的记录在 `$S/outputs/scene_rsi_20261016_hidden/locoman_bc/gate/`，每次判定里的 `teacher` 一项列出 B 类比例、兜底比例和可学性损失。内环停下时自动在封存集上跑最终现任，结果在 `$S/outputs/scene_rsi_20261016_hidden/locoman_bc/sealed/summary.json`：`final` 是最终版本，`confirm` 是它对种子的配对检验。

### 3.6 用最终技能包采纠正数据

```bash
H=$S/outputs/scene_rsi_20261016_hidden/locoman_bc
F=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['final'])" $H/sealed/summary.json)
for t in bc1 bc3 bc6; do
  $PY -m locomani.bench.locoman harvest $t --skills $H/gate/$F/cand/skills --out $R/harvest/$t $B
done
```

做什么：用最终技能包在 `train_raw` 场景上跑全新的种子（命令默认每个场景 2 次，`--reps` 可改；`4_harvest.sh` 用 4 次，见 3.10），和池里的种子分开。每局的流程：
1. 学生跑到失败，记下它从复位到接管点的每个动作；
2. 从复位把这些动作重放到接管点，状态要和接管点的快照逐位一致，不一致记 `prefix_diverged`；
3. Teacher 接管；
4. 救回的局整段重放一遍并录像；
5. 重放结果和原来逐位一致，才存下来。

**严格验收（`--set judge=placed`，3.4 的 `$B` 里已经带着）。** 官方判定对这三个放置任务很宽：BC1 箱子第一次碰到手推车底板就算成功，这时箱子常常还在飞（1–3 m/s）；BC3 箱子还在手里、投影和货架有一点重叠就算成功。`judge=placed` 换成 `PlacedJudge`（`src/locomani/locoman/judge.py`）：官方判成功以后这一局不停，由当时的控制者继续，要连续 50 tick（1 秒）同时满足下面几条才算成功：
- 官方的放置条件本身成立；
- 箱子和目标面有向上的支撑接触（官方的 `supporting_contact`）；
- 箱子中心在目标面范围内（官方的容差）；
- 机器人没碰箱子，即已松手；
- 箱子相对目标面的速度低于官方的 `max_speed`（0.05 m/s）；
- 箱子没有歪着：z 轴和开局时相差不超过约 45°；或者换了一个面平放，某个面的法线和目标面的法线相差不超过约 25°。BC6 的箱子从地上抱起来时会翻 90°，换一个面放在桌上，这算放好；斜靠在别的东西上不算。

摔倒、任务失败和时限照旧。找学生的失败点、Teacher 接管、带相机重放三处都用它，所以学生只拿到官方成功、箱子没放稳的局也算失败，会被接管；采集会更慢，救回率会低于官方判定下的数字。pkl 里的 `judge` 记着用的是哪个判定器。

失败池、RSI 内环和采集用同一个判定器（`env.sh` 的 `JUDGE=placed`，2026-12-20 起；之前只有采集用它）。这样内环里优化的“救回”和采集时存下来的“救回”是同一件事。评测（3.2、3.9）仍用官方判定器，数字和官方可比。每一行结果的 `judge` 一项记着判定器；严格判定下还记着官方是否判过成功（`official_done`）、连续满足了多少 tick（`placed_ticks`）和最后一刻六条检查各自的结果，卡片上也有这一行。

交还以后有一处和官方判定不同：官方判过成功、严格判定还没判成功的这段时间（`settling`），物理监视器的告警不再终止这一局。原因：箱子被放到比起点低的手推车或货架上，在监视器看来和“掉了”一样。

采集时不做 3.4 的重跑：学生失败的每一局都接管。

第 2 步重放记下的动作，不重新请求学生：EGL 每次渲染的图像会差几个灰度（新建的渲染器第一帧差得最多），GR00T 的动作会跟着变，重新请求就走不回同一个状态。

`F` 是 `seed` 时说明一份都没被接受，先停下复盘。能并行时加 `--shard I/N`。

得到什么：`$R/harvest/<任务>/rescues/` 下面每个救回的局一个 pkl 和一个 50 fps 的 mp4，每帧带控制者编号；`shards/` 里每局一行结果。

### 3.7 纠正数据集和可学性检查

```bash
$PY -m locomani.locoman.placed --harvest-root $R/harvest --out-dir $R/harvest_placed --locoman-config $L
$PY -m locomani.locoman.dataset --base-dir $BASE --out-dir $R/corr --harvest-roots $R/harvest_placed \
  --third-person-dir $R/corr_third_person --locoman-config $L
$PY -m locomani.locoman.learnability --sources demo=$BASE corr=$R/corr --out $R/learnability.json
```

做什么：
- 第一条用 `PlacedJudge` 复核采到的局，只把通过的链接进 `$R/harvest_placed/`，见下面的“严格复核”。
- 第二条把通过的局转成 LeRobot 格式的纠正数据集。每帧按控制者加权：学生 1.0、纠正 2.0、交还 1.5、整段接管 1.0、兜底 0.5，可以用 `--segment-weights` 改。
- 同一条命令接着给每个纠正局渲染一段第三视角视频，供人看（`src/locomani/locoman/views.py`），见下面的“第三视角视频”。不要视频时去掉最后两个参数。
- 第三条比较纠正数据和演示集的 motion token 分布：最近邻距离、FSQ 网格的占用情况、演示集里从没出现过的取值所占的比例（Q7 C）。

得到什么：`$R/corr/`（LeRobot 目录）和 `$R/learnability.json`。纠正数据离演示集太远时，学生多半学不会，先回头查 Teacher 的 token。

`--harvest-roots` 可以给几个目录，比如几轮各自的采集结果。每个目录里，同一场景、同一种子只留最短的一份；不同目录各自保留，所以几轮在同一场景上的救回局都会进数据集。互相包含的目录会被拒绝。

**第三视角视频。** 数据集本身只有头部相机一路视频，训练只用它；第三视角视频放在数据集外面的 `$R/corr_third_person/`，不写进 `info.json`，不改变训练输入。每个纠正局这样生成：
- 按 harvest pkl 里记下的动作，在新建的 `train_raw` 场景里从复位开始重放，每个 tick 都和记录的 `state43` 对比，超过 1e-6 就跳过这一局（视频就不是数据集里那一局了）；
- 主画面 640x480，相机在机器人起始朝向的左后方 60°，距离 2.8 m，俯角 22°，对准骨盆前方 0.35 m，随机器人平滑移动；
- 右下角的小窗是这一局在数据集里的第一视角视频（672x376 缩到宽 240）；
- 第 k 帧对应 parquet 的第 k 行，也就是 harvest 局的第 `start_frame + k` 个 tick。

目录里有：
- `source/episode_<序号>_<局名>.mp4`：50 fps 的原片；
- `episode_<序号>_<局名>.mp4`：10 fps、不超过 500,000 字节的预览，看视频用这个；一个文件放不下时拆成 `_part1of2` 等；
- `index.jsonl`：每个数据集 episode 一行，写着预览文件名，或者没有视频的原因。

数据集里复制出来的 episode 指向第一份的文件。没有 pkl、扰动起点、重放偏离的局只跳过并打印 `WARN`，不会让数据集构建失败。

已经建好的数据集也可以单独补视频，比如第 1 轮的 `corr/`：

```bash
$PY -m locomani.locoman.views --dataset-dir $R/corr --out-dir $R/corr_third_person --locoman-config $L
```

输出目录已存在时会拒绝。命令在入口处就切到 EGL 离屏渲染（显卡 0），终端里没有 DISPLAY 也能跑。

2026-12-20 在本机给第 1 轮的 `corr/` 渲染过一次，输出在临时目录：36 局全部渲染，没有跳过；重放和记录的状态完全一致（最大偏差 0）；预览 83–476 KB，原片合计 80 MB；共约 6 分钟，每局 6–14 秒。

**严格复核（`src/locomani/locoman/placed.py`）。** 给 `judge=placed` 之前按官方判定采的局用（pkl 里没有 `judge`，或者是 `official`）。这些局停在官方第一次判成功的那个 tick，看不出箱子之后会不会掉。每一局这样复核：
- 从复位按记录的动作重放，判定器换成 `PlacedJudge`；`state43` 逐 tick 对比，偏离就记 `diverged`；
- 重放完以后“松手”：保持最后一个 motion token，双手张开，最多 2 秒（`--settle-s`），不受任务时限截断；
- 这期间 `PlacedJudge` 判成功就算通过（`placed`）。

松手只用来检验记录的结束状态，不写进数据集，数据集仍只用记录里的 tick。按 `judge=placed` 采的局直接通过。通过的局在 `$R/harvest_placed/<任务>/rescues/` 下各有一个指向原 pkl 的符号链接（不链接视频）。`audit.jsonl` 每局一行，写着结论、停止原因和最后一个 tick 各项检查的结果。输出目录先写成 `<目录>.partial`，跑完才改名；两者已存在都会拒绝。

2026-12-20 复核第 1 轮的 36 局，约 5 分钟：通过 13 局，BC1 12/18，BC3 1/18，重放偏差都是 0。当天先按旧的“没有歪着”条件复核过一次，通过 12 局；这一条改过以后（第 4 节）重新复核，多通过的 1 局是 BC1 的 `s11_r2`：箱子换了一个面平放在手推车上，其余五条本来就满足。旧的复核结果在 `harvest_placed-upright-old-20261220/`。下面的对比是按第一次复核写的，除这 1 局外没有变化。和人工看视频的标注（标了 10 局失败）对比：
- 人工标失败的 10 局里有 9 局没通过。ep4（BC1 s10_r2）通过了：松手后箱子正立、静止地停在手推车上；
- 人工看着成功的 26 局里有 15 局没通过。BC1 的 ep0、6、10、14 松手后箱子从手推车边上掉到地上；BC3 有 11 局在官方判成功时箱子还在手里，悬在货架边上，中心在货架外，一松手就掉到地上；
- 7 局松手过程的第三视角预览在 `outputs/locoman/round1/placed_release_check/`（ep0、4、8、10、20、22、27）。

### 3.8 训练学生

```bash
export CUDA_HOME=/usr/local/cuda-12.8 PATH=$PWD/third_party/LocoMan/train/.venv-gr00t/bin:/usr/local/cuda-12.8/bin:$PATH
T="--base-dataset $BASE --corr-dataset $R/corr --cosmos datasets/locoman/models/gr00t/nvidia/Cosmos-Reason2-2B"
T="$T --locoman-config $L --locoman-set checkpoint=datasets/locoman/models/gr00t/checkpoint-70000"
$G -m locomani.locoman.train --mode train --output-dir $R/train $T --dry-run
nohup setsid $G -m locomani.locoman.train --mode train --output-dir $R/train $T > $R/train.log 2>&1 &
$G -m locomani.locoman.train --mode prepare_wise --output-dir $R/export $T \
  --tuned-ckpt $R/train/checkpoint-1200 --out-runtime-file $R/candidate_runtime.txt
```

做什么：开头的 `export` 让 DeepSpeed 找到 CUDA 和 ninja（见 1.5 节）。`--cosmos` 要用 1.3 节建在 nvidia 目录下的那份 Cosmos。三条命令分别是：
1. 第一条只打印训练计划，不加载模型：配置、DeepSpeed 设置、批大小怎么算出来、哪些参数要训。
2. 第二条按 P1-LoRA 配方单卡训练（Q6 A、Q11 A）：全量演示集和纠正数据按 0.75 : 0.25 混合；LoRA r 16；lr 2e-5；1200 步；全局批 48 = 16 × 3 × 1。
3. 第三条把训好的权重按 WiSE 0.85 / 0.55 / 0.35 合回基座，再生成推理用的运行时目录。

训练和导出要的是原始的 checkpoint-70000 目录，运行时目录它们自己生成；推理服务要的才是运行时目录。

得到什么：`$R/train/checkpoint-1200/`，以及 `$R/candidate_runtime.txt`，里面是候选学生运行时目录的路径。

### 3.9 评测候选学生

先停掉 3.1 的服务，再用候选学生起一个：

```bash
nohup setsid $G -m locomani.locoman.serve --endpoint tcp://127.0.0.1:5555 --policy gr00t --locoman-config $L \
  --locoman-set checkpoint=$(cat $R/candidate_runtime.txt) --gr00t-root third_party/LocoMan/train/repo/Isaac-GR00T \
  > $R/serve_r1.log 2>&1 &
```

做什么和得到什么同 3.1，`identity` 换成候选学生的路径。然后把 3.2 的循环再跑一遍，输出目录 `eval_70k_` 换成 `eval_r1_`。

```bash
$PY -m locomani.locoman.evaluate report \
  --baseline 70k=$R/eval_70k_pilot/all_eval_results.jsonl --baseline 70k=$R/eval_70k_retention/all_eval_results.jsonl \
  --candidate R1=$R/eval_r1_pilot/all_eval_results.jsonl --candidate R1=$R/eval_r1_retention/all_eval_results.jsonl \
  --out-json $R/report.json --out-md $R/report.md
```

做什么：把候选和基线逐局配对，按 Q20 判学生过没过：
- BC1、BC3、BC6 合起来，候选减基线成功率的配对 bootstrap 95 % 区间下界要大于 0。
- 规则里的任务在两边结果里都没有局时，这条规则判不过，报告写明缺了哪个任务。

保留任务只报告不判过（Q21）：扰动场景上掉 10 个百分点以上会标警告。

得到什么：`$R/report.md`，命令也会把它打印出来；`$R/report.json` 是同样的数字。没过就按 Q12 停下复盘，不进下一轮。

### 3.10 按轮运行：每步一个脚本

3.1–3.9 的长命令写成了 `scripts/locoman/` 下的脚本，每步一个，第一个参数是轮次（1、2、…）。每个脚本先检查上一步的产出，缺了就报错，并说明该先跑哪一步。耗时长的步骤放进带内存上限的 systemd 用户单元，脚本立刻返回；等单元停下（`inactive`）再跑下一步。3.1–3.9 的长命令和这些脚本做的是同一件事：按轮运行时用脚本，3.1–3.9 留作每步的说明。

| 步骤 | 脚本 | 在哪里跑（内存上限） | 产出（`outputs/locoman/round<k>/` 下） |
|---|---|---|---|
| 1 学生的推理服务 | `1_serve.sh` | `locoman-serve`（14G） | 第 2 轮起先写 `locoman.json`：第 1 轮的配置，checkpoint 换成上一轮的候选 |
| 1b 失败池（严格判定，每个接管点重跑 2 次） | `1b_pools.sh` | `locoman-pools`（32G） | 这一轮学生的 9 个池：第 1 轮在 `outputs/locoman_bench_pools_placed/`，第 2 轮起在 `outputs/locoman_bench_pools_round<k>/` |
| 2 沙盒 | `2_sandbox.sh` | 前台 | 沙盒 `~/workspace/code/rsi-scene/locoman-bc-round<k>` |
| 3 Teacher 的 RSI 内环 | `3_loop.sh` | `locoman-loop`（24G） | 沙盒里的账本和封存集结果 |
| 4 导出最终技能包、采数据（每个场景 4 个种子） | `4_harvest.sh` | `locoman-harvest`（16G） | `teacher_final/skills`、`harvest/` |
| 5 严格复核、纠正数据集 | `5_dataset.sh` | 前台 | `harvest_placed/`、`corr/`（第 1 到 k 轮合并）、`corr_third_person/`（第三视角视频）、`learnability.json` |
| 6 训练学生 | `6_train.sh` | `locoman-train`（56G） | `train/checkpoint-1200` |
| 6b 合并权重 | `6b_export.sh` | 前台（56G） | `candidate_runtime.txt` |
| 7a 候选的推理服务 | `7a_serve_candidate.sh` | `locoman-serve-cand`（14G） | |
| 7b 评测候选 | `7b_eval.sh` | `locoman-eval`（36G） | `eval_cand_pilot/`、`eval_cand_retention/` |
| 7c 报告 | `7c_report.sh` | 前台 | `report.md`；第 2 轮起还有对 70k 的 `report_vs_70k.md` |

#### 第 1 轮：逐步运行

下面的命令按顺序在仓库根目录执行，上一步跑完再跑下一步，每行都可以直接复制。第 1 轮的 70k 基线已经有了（3.2）。失败池、内环和采集都按严格判定（`env.sh` 的 `JUDGE=placed`，3.4、3.6）。第 1b、3、4、6、7b 步放进 systemd 用户单元，脚本立刻返回；接着的 `while` 行一直等到单元停下。按 Ctrl-C 只退出等待，单元照跑，之后用 `scripts/locoman/status.sh 1` 一次看全部单元和产出。下面的路径除非注明，都在 `outputs/locoman/round1/` 下。

**开始前**

```bash
echo "$LOCOMANI_WORKSPACE"                  # 要打印工作区路径；空的话先 export LOCOMANI_WORKSPACE=$HOME/workspace
scripts/locoman/status.sh 1                 # 一次看全部单元和产出；池子建满后三个任务的 P、A、S 各 60 条
```

**第 1 轮在 2026-12-18 到 19 日按官方判定跑过一遍**（旧池 `outputs/locoman_bench_pools`，3 轮内环，36 局救回，严格复核后剩 13 局）。按严格判定重跑第 1 轮之前，把那一遍的沙盒和产出改名留档，否则第 2 步会因为沙盒已存在而拒绝，第 4 步会因为 `teacher_final` 不是这次内环的最终包而拒绝。改名的目标名不能已经存在；`-official` 这几个名字只是建议：

```bash
mv ~/workspace/code/rsi-scene/locoman-bc-round1 ~/workspace/code/rsi-scene/locoman-bc-round1-official
mv $LOCOMANI_WORKSPACE/tmp/rsi_scene_locoman-bc-round1 $LOCOMANI_WORKSPACE/tmp/rsi_scene_locoman-bc-round1-official
cd outputs/locoman/round1
for d in teacher_final harvest harvest_placed corr corr_third_person; do [ -e $d ] && mv $d $d-official; done
cd -
```

`eval_70k_*`（70k 基线）留着不动，第 7c 步还要用。

单元不读 `~/.bashrc`，脚本把这个 shell 里的 `PATH`、`LOCOMANI_WORKSPACE`、`LOCOMANI_TMP` 传进去。少了 `LOCOMANI_WORKSPACE`，第 3 步会在第一个角色处失败（2026-12-18 遇到过），所以 `3_loop.sh` 启动前会检查。

**第 1 步：学生推理服务**

```bash
scripts/locoman/1_serve.sh 1                # 等到打印 serving 那一行才返回，最多 10 分钟
```

服务一直开到第 6 步，第 1b、3、4 步都要用它。`locoman-serve` 已经是 active 时，脚本会报端口被占用，跳过这一步就行。更新过代码的话，先停掉它再重跑这一步，服务才会用上新代码（3.1 节）。

**第 1b 步：失败池**

```bash
scripts/locoman/1b_pools.sh 1               # 立即返回，要 locoman-serve 开着
while systemctl --user is-active -q locoman-pools; do sleep 300; done
scripts/locoman/status.sh 1                 # 9 个池各 60 条才能进第 2 步
```

9 个池建到 `outputs/locoman_bench_pools_placed/`，估计 2.5 到 3 小时（3.4 的试建数字）。每个池的日志在 `pools/pool_<任务>_<池>.log`：`student ok` 是学生自己成功的候选，`flaky` 是重跑时学生自己成功、被丢掉的接管点。中断后重跑同一条命令，会从上次走到的候选接着建。

**第 2 步：沙盒**

```bash
scripts/locoman/2_sandbox.sh 1              # 前台，最后打印沙盒路径和 ready
```

沙盒是 `~/workspace/code/rsi-scene/locoman-bc-round1`（`LOCOMAN_SANDBOXES` 可改），从当前提交导出，所以改过的代码要先提交。族配置里带着 `lock_wait_s`，值是 6 小时：内环的仿真一次只跑一个回合，其余的排队等锁，默认只等 1 小时（2026-12-22 之前建的沙盒没有这一项）。沙盒已存在时脚本拒绝。要换一个新沙盒从头跑第 3 步，先把旧沙盒和角色的临时目录改名留档，再重跑这一步；改名的目标名不能已经存在：

```bash
mv ~/workspace/code/rsi-scene/locoman-bc-round1 ~/workspace/code/rsi-scene/locoman-bc-round1-old
mv $LOCOMANI_WORKSPACE/tmp/rsi_scene_locoman-bc-round1 $LOCOMANI_WORKSPACE/tmp/rsi_scene_locoman-bc-round1-old
```

**第 3 步：Teacher 的 RSI 内环**（只有这一步花 LLM 费用）

```bash
scripts/locoman/3_loop.sh 1 100             # 花费上限 100 USD，立即返回
scripts/locoman/status.sh 1                 # 随时看进度：末尾是账本的最后几行和命中率
while systemctl --user is-active -q locoman-loop; do sleep 600; done
systemctl --user is-active locoman-loop     # inactive 是正常停下；failed 看沙盒里的 loop.log
```

内环在下面任一条成立时停下（常见的四条）：
- 花费到上限（第二个参数，USD）；
- 连续两轮没有进展（Composer 选的候选内环找不到、没有送去检查的那一轮不算）；
- 验收池上的救回率到 70 %；
- 时钟到上限。脚本默认 48 小时（`scripts/locoman/env.sh` 的 `LOOP_WALL_H`）；换一个值就在命令前加 `RSI_MAX_WALL_H`，比如 `RSI_MAX_WALL_H=72 scripts/locoman/3_loop.sh 1 100`。停着的时间不算；到上限时正在跑的一轮会跑完（2026-12-21 那次是这样）。2026-12-22 之前脚本不传这个变量，用的是 loop 自己的默认值 6 小时。

一轮里几个 Engineer 同时写草稿。半数（向上取整）交稿后（会话出错的不算交稿），其余的再给 30 分钟，到点停掉，草稿作废（`scripts/locoman/env.sh` 的 `LOOP_LATE_MIN`；0 是一直等）。换一个值：`LOOP_LATE_MIN=45 scripts/locoman/3_loop.sh 1 100`。2026-12-22 那次用的是 loop 自己的默认值 10 分钟，两轮里 bc3 的草稿都因此作废：bc3 单局最长，而所有草稿共用一个仿真。

内环停下时自动在封存集上跑最终包。看结果：

```bash
H=~/workspace/code/rsi-scene/locoman-bc-round1/outputs/scene_rsi_20261016_hidden/locoman_bc
python3 -c "import json,sys; s=json.load(open(sys.argv[1])); f=s['final']; v=s['versions'][f]; print(f, v['ok'], v['n'], v['per_task'])" $H/sealed/summary.json
```

打印最终包、封存集救回数、局数和每个任务的救回。2026-12-18 那次跑了约 7 小时、3 轮、41.6 USD，打印 `01_f8adda681dff 20 60 {'bc1': '5/20', 'bc3': '10/20', 'bc6': '5/20'}`。

2026-12-21 到 22 日按严格判定跑的那次：17:57 开始，一轮用了 7 小时 40 分，超过当时 6 小时的时钟上限后停下，14.96 USD。三份候选（三个任务各一份整段流程）合并后在检查池上 0 胜 0 负，没有送验收门；最终包是 `seed`。这一轮的时间：调用模型约 50 分钟，诊断回合约 54 分钟，三份候选的参数扫描约 233 分钟；有两组扫描等锁超过 1 小时，各丢了 4 局。

- 最终包是 `seed` 时，说明一份包都没被接受，先停下复盘。
- 中途失败或被停掉，或者撞上时钟上限：在同一个沙盒里重跑 `scripts/locoman/3_loop.sh 1 100`，loop 从账本续跑，下一轮的角色看得到前面各轮的记录。`loop.log` 会被清空重写，旧日志要留就先复制出来。

**第 4 步：导出最终包，采纠正数据**

```bash
scripts/locoman/4_harvest.sh 1              # 立即返回，要 locoman-serve 开着
while systemctl --user is-active -q locoman-harvest; do sleep 300; done
tail -n 1 outputs/locoman/round1/harvest.log   # verified rescues: 救回局数
```

- 做什么：先把最终包复制到 `teacher_final/skills`；然后每个 train_raw 场景跑 4 个种子（`scripts/locoman/env.sh` 的 `HARVEST_REPS`），三个任务共 452 局，一次一局（BC1 39 个场景，BC3、BC6 各 37 个）。学生失败的局由 Teacher 接管，救回的局重放核对后存进 `harvest/<任务>/rescues/`，一个 pkl 加一个 mp4。
- 判定：`PlacedJudge`（`env.sh` 的 `JUDGE`，见 3.6 节），箱子放稳 1 秒才算救回。
- 条数：按节奏 40 下的失败率，约 90 局要 Teacher 接管，这是本轮纠正数据条数的上限。
- 耗时：没实测，粗估 2–3 小时。
  - 按 70k 试点评测里每局的实测时长：成功的局 BC1 约 9 秒、BC3 约 16 秒、BC6 约 8 秒；跑满时限的失败局约 20、36、15 秒。
  - 下限只算学生的部分；上限假定每个接管局的接管、交还和带相机重放再花两倍时间。
- 救回局数为 0 时，先停下复盘，不要训练。
- 采集不能续跑：中途停掉要先执行 `mv outputs/locoman/round1/harvest outputs/locoman/round1/harvest-old`，再重跑这一步。

**第 5 步：纠正数据集和可学性检查**

```bash
scripts/locoman/5_dataset.sh 1              # 前台，先打印每轮的救回局数
```

脚本先看每一轮有没有 `harvest_placed/`，没有就先用 `placed.py` 复核那一轮的 `harvest/`（3.7 节的“严格复核”），再打印 `round k: m of n verified rescues placed`；数据集只读 `harvest_placed/`。得到 `harvest_placed/`、`corr/`（LeRobot 格式，第 1 到 k 轮合并）、`corr_third_person/`（每个纠正局一段第三视角视频，右下角小窗是第一视角，见 3.7 节）和 `learnability.json`。`corr/` 或 `corr_third_person/` 已存在时脚本拒绝，要先移走。

第 1 轮在 2026-12-20 按严格复核重建过：
- 旧的产出改名保留：`corr-lenient/`（36 局，19643 帧）、`corr_third_person-lenient/`、`learnability-lenient.json`；中途被杀的半成品在 `corr-killed-20261220/`；按旧的“没有歪着”条件建的那一份（12 局，6222 帧）在 `corr-12of36-20261220/`、`corr_third_person-12of36-20261220/`、`learnability-12of36-20261220.json`；
- 新的 `corr/`：13 局（BC1 12，BC3 1），14 个 episode（BC3 只有 1 局，按任务平衡复制了一份），7020 帧；`corr_third_person/` 有 13 段预览，116–320 KB；
- 可学性：到演示集的最近邻距离中位数 0.454（36 局那份 0.456），落在 FSQ 网格上的比例 0.40（36 局那份 0.37），没有演示集里没见过的取值。

**第 6 步：训练学生**

```bash
free -g                                     # available 一列要 ≥ 55（学生服务约占 3 GB，脚本会先停掉它）
scripts/locoman/6_train.sh 1                # 停掉学生服务，写 train_plan.json，开始训练，立即返回
while systemctl --user is-active -q locoman-train; do sleep 300; done
ls outputs/locoman/round1/train/checkpoint-1200
```

1200 步，热身后每步约 3 秒，约 1 小时；进度看 `train.log`。仿真单元（loop、harvest、pools、eval）在跑时脚本直接拒绝。可用内存不足 55 GB 时它也拒绝，但学生服务这时已经停了：关掉浏览器之类的大程序后，重跑 `scripts/locoman/6_train.sh 1` 即可，服务不用再起。

**第 6b 步：合并权重**

```bash
scripts/locoman/6b_export.sh 1              # 前台，最后打印 candidate runtime 那一行
```

按 WiSE 把训好的权重合回基座，得到 `export/` 和 `candidate_runtime.txt`（候选学生运行时目录的路径）。

**第 7a 步：候选学生的推理服务**

```bash
scripts/locoman/7a_serve_candidate.sh 1     # 等到打印 serving 那一行才返回
```

和第 1 步的服务用同一个端口，两个不能同时开；第 6 步已经停掉了第 1 步的服务。

**第 7b 步：评测候选**

```bash
scripts/locoman/7b_eval.sh 1                # 立即返回
while systemctl --user is-active -q locoman-eval; do sleep 300; done
scripts/locoman/status.sh 1                 # eval_cand_pilot、eval_cand_retention 两行都是 merged yes
```

试点 180 局、保留集 300 局，各分 4 个进程，约 1 小时，得到 `eval_cand_pilot/` 和 `eval_cand_retention/`。

**第 7c 步：报告**

```bash
scripts/locoman/7c_report.sh 1              # 前台，和 3.2 的 70k 基线逐局配对
cat outputs/locoman/round1/report.md
systemctl --user stop locoman-serve-cand    # 看完报告后停掉候选服务
```

判过的条件见 3.9：BC1、BC3、BC6 合起来，候选减 70k 的成功率配对 bootstrap 95 % 区间下界大于 0。判过才开始第 2 轮；没过就停下复盘（Q12）。

#### 可选：第 3 步前的假迭代

第 2 步之后、第 3 步之前可以跑一次假迭代：角色的回答写死、不调用模型，现任在诊断池上真实跑一遍（30 个回合，约 8 分钟）。它会在沙盒里留下账本，而 `2_sandbox.sh` 不覆盖已有的沙盒，所以先把它改名留作记录，再重建。改名的目标名不能已经存在；沙盒路径换成 `LOCOMAN_SANDBOXES` 下的那个时也一样。

```bash
scripts/locoman/3_loop.sh 1 --stub
while systemctl --user is-active -q locoman-loop; do sleep 60; done
mv ~/workspace/code/rsi-scene/locoman-bc-round1 ~/workspace/code/rsi-scene/locoman-bc-round1-stub
scripts/locoman/2_sandbox.sh 1              # 重建，然后回到第 3 步
```

多轮怎么接起来（2026-12-17）：
- Teacher：第 k 轮的族配置写着 `bench.seed`，指向第 k-1 轮 `4_harvest.sh` 导出的最终技能包。loop 从它开始改，它也是验收门的第一个现任；沙盒里给角色看的只读副本也换成它。第 1 轮从空种子开始（Q23 A）。
- 学生：每轮都从 checkpoint-70000 开始训练，纠正数据用第 1 到 k 轮全部的救回局（3.7 节）。
- 第 k 轮的学生是第 k-1 轮的候选。它要有自己的失败池：池子记着是哪个学生建的，换了学生旧池会被拒绝。它的基线就是第 k-1 轮 7b 的评测结果，不用重测。
- 第 k-1 轮的报告判学生过了，才开始第 k 轮（Q12）。

#### 第 2 轮起：逐步运行

第 1 轮的 7c 报告判过之后，按顺序执行：

```bash
systemctl --user stop locoman-serve-cand    # 若第 1 轮的候选服务还开着，先让出端口
scripts/locoman/1_serve.sh 2                # 第 1 轮的候选学生服务，写本轮的 locoman.json，等到 serving 才返回
scripts/locoman/1b_pools.sh 2               # 新学生的 9 个池，立即返回
systemctl --user is-active locoman-pools    # 等到 inactive；严格判定加重跑，估计 2.5 到 3 小时（3.4）
scripts/locoman/status.sh 2                 # 三个池各 60 条才能继续
scripts/locoman/2_sandbox.sh 2              # 沙盒，种子是第 1 轮的最终包
```

之后从第 3 步起与第 1 轮相同，把轮次换成 2（`3_loop.sh 2 100`、`4_harvest.sh 2`，直到 `7c_report.sh 2`）。差别只有三处：
- 第 5 步：数据集合并第 1、2 轮的救回局（`--harvest-roots` 给两个目录），两轮在同一场景上的救回都保留。
- 第 6 步：训练仍从 checkpoint-70000 开始，只是数据换成两轮合起来的。
- 第 7c 步：出两份报告。`report.md` 是和第 1 轮候选比较的，判过没过看这一份；`report_vs_70k.md` 是和 70k 比较的，只作参考。

## 4 没验证过的和已知问题

本机做过的（2026-12-16、17）：
- 第 1.2 到 1.4 节的全部步骤；
- 第 1.5 节建环境，以及那里的三项检查：显卡、CPU Adam、推理服务在 BC1 一个评测场景上跑 200 tick；
- 3.1 节的推理服务；3.2 节的节奏对比和 70k 基线（节奏 40：试点 143/180 = 79.4 %，保留集 260/300 = 86.7 %，在 `$R/eval_70k_pilot/` 和 `$R/eval_70k_retention/`；保留集的进程更占内存，6 个进程撞上了 32G 的单元上限，改成 4 个在 36G 内跑完）；
- 3.4 节的失败池，三个任务各 180 个条目；
- 3.5 节的 `scripts/rsi/loop.py run locoman_bc --stub --max-iters 1`：诊断池 30 个真实回合（另外 30 个按设计留作检查）、探测、各角色的提示词、候选补丁和验收门的静态检查都正常，没有报错，约 8 分钟；
- 3.8 节训练的 `--dry-run`；训练的内存实测：按配方跑了 4 步，显存峰值 17.7 GB，主机内存约 54 GB（其中约 26 GB 是锁在内存里的 CPU 优化器状态），单元上限 50G 时在保存检查点那一步被杀，56G 能跑完；
- 3.10 节的脚本（2026-12-17）：第 1 轮的 `1_serve.sh`、`2_sandbox.sh`、`3_loop.sh --stub` 实际跑通，沙盒在临时目录里；另用一个测试包当 `bench.seed` 跑了一次 stub，现任和工作包都是这个测试包，30 个诊断回合没有报错。其余脚本只做了语法检查和单元测试。

在本机都没跑过：
- 3.3 节的风险模型（第一轮可以跳过）；
- 3.5 节的真实内环；
- 3.6–3.9 节：采纠正数据、数据集、训练、评测候选学生。

`BASE` 指向的 `sonic_six_mujoco_left` 是 LeRobot v2.1 的根目录：4549 条演示，50 fps，36 个任务都有，`dataset.py` 要读的 meta 文件也都有。上游 `locoman` 分支的 README 说，集群训练用的 `locoman_36tasks_base` 就是这 4549 条演示转成 LeRobot v2.1 的结果；HF 上这份本来就是 v2.1，两边的文件是否逐个相同没有核对。

已知问题：
- 风险模型没接上：`find_root` 能接收风险模型，但失败池、`run` 和 `harvest` 都传 `risk=None`，接管点只按物理告警和停滞规则选。
- 救回的判定可以被钻空子（2026-12-20 已按下面的做法 A 修：建池时每个接管点让学生自己重跑 2 次，3.4；采集不重跑）。旧池 `outputs/locoman_bench_pools` 和第 1 轮 2026-12-18 的内环仍有这个问题：救回只要求官方判成功、Teacher 至少动过 1 tick。2026-12-17 的 `--stub` 实测：诊断池 30 个接管点里有 8 个（BC1 2/10，BC3 5/10，BC6 1/10），Teacher 0 tick 立刻交还，学生自己就做成了。原因是学生每次重新推理时渲染有微小抖动，动作跟着变，这些失败本来就时好时坏。后果：
  - 第一次验收几乎必然通过：种子技能包立刻交还，0 tick，永远 0 个救回；任何动过 1 tick 再交还的候选都能白拿约 27 %，哪怕什么也没修；
  - 第一次通过以后两边都会动 Teacher，白拿的部分大体抵消，但这些回合每次结果随机，配对比较的噪声变大，验收门的灵敏度变低；
  - 报告里的救回率偏高约 27 个百分点；采到的纠正数据里也有学生本来就能做成的回合。

  第一轮试点先不修（用户 2026-12-17 决定）：看结果时扣掉这个底数。以后要修，有两种做法：A，建池时让学生从接管点自己续跑 2 次，都失败才收进池子（现有条目可以补查，BC3 会少近一半，要补建）；B，验收门里每个回合多跑一次学生自己续跑作对照，对照失败、Teacher 成功才算救回（池子不动，每次迭代的验收时间约翻倍）。
- 显著性阈值不一致：族配置里 `p_max` 是 0.05，`teacher/gate.py` 的符号检验用的是 0.10。循环用的是 `verdict.py`。
- Q20 的学生过线规则只在 `evaluate report` 里，循环不看。
- 每次接管的预算原来是 600 tick，偏紧：替身上整段抬盒子要 560 tick 左右，真实场景的 BC1 要 603–806 tick。2026-12-21 改成 2000 tick（3.5 节“验收门和接管预算”）。BC3 和 BC6 的整段流程要多少 tick 还没有测过。
- 替身上手写的抬盒子包对种子很敏感：池里第 0 个 id 能救回，第 1 个和新种子都救不回。
- 小步移动不准：走路最低速度是 0.3 m/s。2026-12-20 改过一部分（3.5 节“走路和伸手的原子技能”）：侧向小步不再走过头，但 8–13 cm 的侧向余差仍然走不掉。2026-12-21 查过规划器：里面没有侧向小步，慢速规划和指定目标输入，跟踪器都不执行。`walk_to` 现在分开报前后和侧向的余差，原地踏步 2 s 就结束（3.5 节“走路的余差”）。要走掉这段余差，得另写一个不经过规划器的迈步原子技能，没有做。
- `intent_tol`（0.03）要用真实学生重新调；替身上学生的采样从来没有被选中过，Teacher 的 tick 全部是兜底。
- `prolonged_stall` 会在交还后约 120 tick 停掉一个站着不动的学生。
- 学生节奏已改成配置项 `LocomanConfig.exec_steps`，这一轮用 40（3.2 节）。Teacher 的决策间隔 `decide_every`（10 tick）没有变。
- 3.6 节的 `harvest` 仍然从普通站位开局。节奏 40 下 BC6 从普通站位很少失败，所以 BC6 能采到的纠正数据会很少。要不要也改成扰动开局还没定；改的话，数据集里的 `suite` 和 `pert_seed` 也要跟着改。
- `src/locomani/locoman/train.py` 有 777 行，超过了文件大小检查的 600 行上限。
- 内环的仿真慢（2026-12-22）。回合一次只跑一个（一把锁，学生服务只有一个）。3.1 节那处改动之前，Teacher 控制的每个 tick 平均约 76 毫秒，学生控制的约 8 毫秒（2026-12-21 那次内环的 254 个回合）。改动之后，8 个样本的一次决策 0.24 秒里约 0.20 秒是动作头的 8 遍；样本数随后改成 4，一次决策 0.13 秒。把几份噪声合成一批送进动作头更快（8 份只要 0.04 秒），但样本会变：令牌平均差 0.0006，两个样本之间的平均差是 0.0057。这一步没有做。参数扫描的预算（族配置的 `sweep_rounds`，480 局）也没有动。
- `judge=placed` 在真实场景上只跑过建池和 `run`（2026-12-20：先试建了 BC1、BC3 两个小池，当天又把 9 个正式的池全部重建，3.4；BC1 池上的接管回合，行里的 `judge` 一项正常），内环在 2026-12-21 真跑了一次（3.10 第 3 步），采集（`harvest`）还没真跑过。“没有歪着”这一条在 2026-12-20 改过：原来只认“z 轴和开局时相差不超过约 45°”，BC6 的 58 个候选因此全被判失败（箱子其实端正地放在桌上，只是换了一个面），改成也认“换一个面平放”以后，BC6 试建的池里 17 个候选有 9 个学生自己成功。第 1 轮的 36 局当天按新条件重新复核过，多通过 1 局（13/36，3.7）。第 1 轮的复核用“松手”代替“控制者继续操作 1 秒”，比让学生继续做更苛刻，两种做法得到的结果不一定相同。
- 第 1 轮（2026-12-18，官方判定）的最终包只在抓取前调整站位，然后交还；抓、抬、搬、放都是学生自己做的，包里没有调用过 `env.me` 的原子技能。严格复核下 BC3 几乎全不通过（1/18）：官方判成功时箱子还在学生手里、悬在货架边上，这一局就结束了；复核时一松手，箱子掉到地上。内环当时按官方判定优化，不会去学“推进去再松手”。2026-12-20 起内环也按严格判定（3.4、3.6）。
- 手写完整流程的探测（2026-12-20，只跑仿真，没有调用 LLM）。用 `env.me` 的原子技能手写了一个 BC1 包：接管后走到箱子前，双手夹住，抬起，转身走到手推车前，放下，松手，站住。在 3.4 节试建的 BC1 严格池的 20 个接管点上各跑 1 次（70k 学生，`judge=placed`）：
  - 整段都由 Teacher 做（预算放宽到 840 tick）：救回 7/20，全是 B 类。Teacher 段 589–748 tick，只有 1 局在当时默认的 600 tick 以内。
  - 抬起并搬到手推车前就交还，让学生自己放（当时的默认 600 tick）：在能搬到位的 10 个接管点上救回 7/10，全是 A 类，Teacher 段 407–600 tick。另有 2 局官方判成功、严格判定不通过（学生放歪或放倒）。其余 10 个接管点没有跑这一组，它们在上一组里都没走到搬运。
  - 兜底占 100 %：两组里学生的采样一次也没被选中。上一组 1574 次决策里，最近的采样和 Teacher 意图的令牌距离最小 0.038，中位 0.22，`intent_tol` 是 0.03。当时验收门的上限是 B 类不超过救回数的 30 %、兜底不超过 Teacher tick 的 20 %，按这两条，这些救回都不算数；2026-12-21 两个上限都取消了（3.5 节“验收门和接管预算”）。
  - 接管时学生双臂已经伸向箱子的 11 个接管点，整段流程全部失败。先用 `reach` 把手收回身前，11 局都收不到位（手掌差 4–32 cm）；之后 8 局 `walk_to` 超时，其中 2 局倒着走出约 3 m 和 4 m；2 局够不到箱子；1 局搬运途中超时。其余 9 个接管点成功 7 个。前一版不收手直接走，跑到的 5 个这类接管点也都失败。原因在原子技能里，当天已改，改后这 11 个点救回 3 个，全部 20 个点救回 12 个（3.5 节“走路和伸手的原子技能”）。2026-12-21 加了 `arms_home`，这 11 个点救回 6 个，全部 20 个点救回 15 个（3.5 节“第十个原子技能”）。
  - 其他限制：箱子离桌边最远的那个场景（中心 x 约 0.88 m）够不着；门面里看不到手推车和桌子，探测用了场景常数，并越过门面读了一次手推车板的位置（当天已补上 `env.view.region()` 和 `support()`，3.5 节）。
  - 包、脚本、试建的池和逐局结果在 `outputs/locoman/probe_bc1_flow_20261220/`。包是 `probe/flow/skill.py`，整段流程的结果在 `probe/batch/T2/`，搬到位后交还的在 `probe/batch/A1/`；改完原子技能和门面以后的结果也在这里（3.5 节）。
