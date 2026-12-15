# LocoMan｜36 任务人形机器人 Agent-RSI

本分支研究一个问题：如何把失败后的纠错经验训练进**同一个通用策略**，让 Unitree G1 在测试时只运行 GR00T-N1.7？策略以 50 Hz 输出 64 维 SONIC FSQ 量化运动令牌和左右手闭合量。视觉诊断、分支搜索与仿真回退只用于训练数据采集，盲测没有这些额外推理开销。

**Step 4C** 在 1,080 回合中成功 493 次，较 R2 少 6 次，差异的配对 95% 区间跨零。上肢操作任务 5 从 1/30 回升到 6/30。锚点整体仍比 Step 3 低 5.00 个百分点（95% 区间 −9.00 至 −1.33），其中扰动场景从 84/100 降至 72/100。见[四方配对报告](locoman_70k_step4c_clean_report.md)、[逐回合记录](locoman_70k_step4c_clean_eval_1080.jsonl)和[统计摘要](locoman_70k_step4c_clean_summary.json)。

| 官方成功率 | 70k | Step 3 | Step 4 R2 | Step 4C | 4C 相对 R2（百分点，95% 区间） |
|---|---:|---:|---:|---:|---:|
| 23 项目标 · 690 回合 | 32.61% | 34.35% | 34.78% | 33.77% | −1.01 [−4.64, +2.61] |
| 10 项锚点 · 300 回合 | 88.67% | 90.67% | 86.00% | 85.67% | −0.33 [−5.00, +4.33] |
| 全部 36 项 · 1,080 回合 | 45.56% | 47.13% | 46.20% | 45.65% | −0.56 [−3.15, +2.04] |

仅复核统计需要 Python 3.10+ 和 NumPy。在仓库根目录执行以下命令，无需 GPU 或远端数据。

```bash
python3 build_step4c_clean_report.py
git diff --exit-code -- locoman_70k_step4c_clean_summary.json locoman_70k_step4c_clean_report.md
```

## Step 3 纠错如何进入策略

1. **保留可学习的动作。** 程序化步态可以在仿真中把人移到目标旁，却可能锁住双臂、打断抓取。在 50 Hz 令牌序列中，交接时的姿态与手部状态突变会成为错误监督。采集器从同一快照重新采样策略流，用 SAM3 定位、Cosmos 诊断偏差，在 $\mathcal{T}_\perp \oplus \Psi_{\mathrm{WB}}$ 中组合语义位姿修正与真实示范提取的弯腰、伸手、推和踢的残差，再投影到 FSQ 网格。
2. **保住已完成的阶段。** `OfficialJudge` 独立记录官方子阶段。进度提高时同步保存环境、判分器与轨迹长度，失败后从已达里程碑附近重试，截断旧分支。只有干预后成功、50 Hz 重放仍成功、去停滞检查通过的轨迹才进入候选池。
3. **控制监督分布。** 按 `(task_id, scene_idx, suite)` 去重，先过滤规划器帧，再选剩余长度较短的轨迹。全量基座演示各挂载一次，避免小规模救援集挤掉原能力。每项抽取最多 24 条等间距基座演示，以两手平均闭合量之差超过 0.08 区分 L、R，其余记 Bi。若 L、R 各占至少 20%，而救援全为单侧，则只保留该项基座。其余任务以基座条数的 28% 为目标副本数，每条 1–6 份，满足双侧条件时按侧分配。
4. **保持输入输出尺度。** 固定预训练归一化统计，训练投影层与扩散动作模型，再做 WiSE-FT。Step 3 运行时权重为 $0.45 W_{70k}+0.55 W_{1200}$。训练阶段的纠错动作由独立 VLA 学习，测试时关闭 Agent、Critic、SAM3、VLM 和回退。

## 结果与可比范围

早期 6.4k 基座的 R0 → R3 在 V5 旧判分器下从 18.33% 提升至 24.03%。Step 1 改用官方 `checkpoint-70000`，在同一条轨迹上分别锁存官方和 V5 结果。跨代比较须同时对齐判分器与场景。下表全部用官方判分器，pp 表示百分点。

| Step 2 六项对照 | 全量 180 回合 | 标称 120 回合 | R0–R3 同口径 120 回合 |
|---|---:|---:|---:|
| 70k 基座 | 32.22% | 40.00% | 27.50% |
| 2A，未锁统计量、含步态桥接 | −5.00 pp | −10.00 pp | −2.50 pp |
| 2C，锁统计量、零规划器、40 条目标锚点、近端融合 | +2.22 pp | +3.33 pp | +4.17 pp |

Step 2B 的交接估计为 +0.83 pp。核查 `eval_step2b_wise50` 时只有 154/180 条目标回合，且 `vla_70k_step2b_clean/experiment_cfg/conf.yaml` 中 `override_pretraining_statistics` 为 true，统计文件哈希也不同。因此该估计未列入完整配对结果。2A 与 2C 同时改变多个因素，不能单独归因于某一项。

Step 3 合并两轮共 157 条去重救援，148 条通过零规划器筛选，覆盖 **23/23 项 Tier-B**。其中 `Postural-Adaptation/task6` 基座样本为左 13、右 11，救援全为右手 5 条，触发门控。最终 22 项的 143 条轨迹产生 603 份训练样本，与 4,549 条原始演示合计 **5,152 条、2,958,204 帧**。

| Step 3 配对范围 | 回合 | 70k → Step 3 | Δ pp | 胜 / 负 | 95% CI（pp） |
|---|---:|---:|---:|---:|---:|
| 官方 20 场景标称 | 720 | 49.86% → 51.67% | +1.81 | 74 / 61 | [−1.39, +5.00] |
| R0–R3 同口径 | 720 | 43.06% → 45.56% | +2.50 | 73 / 55 | [−0.56, +5.56] |
| 同口径 ID | 360 | 49.17% → 53.06% | +3.89 | 40 / 26 | [−0.56, +8.33] |
| 同口径 OOD | 360 | 36.94% → 38.06% | +1.11 | 33 / 29 | [−3.06, +5.56] |
| 全部 | 1,080 | 45.56% → 47.13% | +1.57 | 107 / 90 | [−1.02, +4.17] |
| Bimanual-Coordination | 180 | 52.22% → 61.11% | +8.89 | 27 / 11 | [+2.22, +15.56] |
| 10 项 Tier-A 锚点 | 300 | 88.67% → 90.67% | +2.00 | 19 / 13 | [−1.67, +5.67] |

两次全量官方跌倒率均为 **0.00%**。Tier-A 整体保持，但 `Lower-Body-Control/task5`、`task6` 和 `Postural-Adaptation/task4` 下降。全量 V5 成功率从 47.31% 变为 46.85%。各行有重叠，不能相加。区间按回合配对差重采样 10,000 次，种子 20261214，未校正多重比较。官方标称为场景 0–19，同口径为 0–9 的标称和扰动，全量为全部标称加 360 个扰动回合。

## 文件地图

| 位置 | 内容与入口 |
|---|---|
| [code/](code/) | 双任务原型，数据、SONIC 环境、可行性判别器、闭环测试与可视化 |
| [code_v2/](code_v2/) | `sonic_latent_manifold.py`、流引导、可微判别器与无脚本迭代 |
| [code_v3/](code_v3/) | 六类环境、`flow_steerer_6cat.py`、`scriptfree_6cat_runner.py`、数据与展示工具，`train_disjoint_scenes_6cat.json` 记录训练场景 |
| [code_v4/](code_v4/) | 语义标定、姿态桥接、清洗与反思。见 `semantic_manifold_report.json`、`round3_agent_plan.json`、`round3_reflection_report.md` |
| [code_v5_36tasks/](code_v5_36tasks/) | `locoman_36tasks_env.py`、`agent_guided_36tasks_runner.py`、视觉救援、Cosmos 服务、历史分片与物理审计。场景和任务见 `train_disjoint_scenes_36tasks.json`、`task_index_map_36tasks.json`、`raw_36task_physics_audit.json`；`round{2,3}_agent_plan_36tasks.json`、`round{2,3}_reflection_36tasks.md` 为历史迭代 |
| [basis/](basis/) 与 `build_wholebody_basis.py` | SONIC 流形基、语义映射和经验全身基，后者由脚本提取 |
| [env_70k/](env_70k/) | `env.sh`、`pyproject.toml`、`base.py`、`base.json`、`SHA256SUMS`、`g1_sonic_config.py`、`finetune.py` 及早期检查和运行包装器 |
| `mac_ssh_preflight.py` | 可选只读盘点。先在本地设置 `RSI_4090A_HOST`、`RSI_4090A_PORT` 和对应的 `RSI_4090B_*`，与 SSH 别名核对 |
| [step1_baseline/](step1_baseline/) | `launch_13shards.sh` 与 `run_70k_eval_official.py` 定义基座盲测；`build_70k_eval_official_report.py` 汇总 |
| Step 2 | `launch_step2_harvest.sh`、`harvest_70k_step2.py` 采集；`build_step2_dataset_and_ckpt.py` 构建与融合；`launch_step2_finetune.sh` 为历史入口；`launch_step2_eval.sh`、`eval_step2_70k.py`、`build_step2_report.py` 评测汇总 |
| Step 3 | `launch_step3_harvest.sh`、`harvest_70k_step3.py` 采集；`build_step3_fullbase_dataset.py` 混合；`launch_step3_train_and_eval36.sh` 调用 `finetune_70k_pinned.py` 和 Step 2 融合器；`run_step3_full36_eval.py`、`build_step3_full36_report.py` 配对盲测 |
| 早期记录 | [实验计划](LocoMan_RSI_experiment_plan_v1.md)、[研究综述](LocoMan_RSI_research_review.md)、[实验总览](LocoMan_RSI_接管以来实验总览_20261214.md)、[历史交接](HANDOFF_LOCOMAN_AGENT_RSI_FULL_RECORD.md)、[三轮报告](locoman_36tasks_3round_report.md) 与 `locoman_36tasks_3round_summary.json` |
| Step 1 结果 | `locoman_70k_eval_official_1080.jsonl`、`locoman_70k_eval_official_36tasks_summary.json`、[报告](locoman_70k_eval_official_36tasks_report.md) |
| Step 2 结果 | `locoman_70k_step2_harvest.jsonl`、`locoman_70k_step2_eval_ckpt800.jsonl`、`locoman_70k_step2c_pinned_eval.jsonl`、`locoman_70k_step2_rsi_summary.json`、[报告](locoman_70k_step2_rsi_report.md) |
| Step 3 结果 | `locoman_70k_step3_harvest_summary.json`、`locoman_70k_step3_dataset_summary.json`、`locoman_70k_step3_full36_eval_1080.jsonl`、`locoman_70k_step3_full36_summary.json`、[报告](locoman_70k_step3_full36_report.md) |
| Step 4 & 通俗网页报告 | `locoman_70k_step4_r2_*`、`locoman_70k_step4c_clean_*`、[通俗交互网页报告](locoman_experiment_report.html)（由 `build_experiment_web_report.py` 生成） |

## 环境配置与从零搭建指南

仓库包含全部源码、小型流形基文件与统计复核输入；大体积权重、数据集、MuJoCo 缓存和 Python 虚拟环境不在 Git 中。下面给出完整复现所需的软硬件环境、依赖版本、模型下载与服务启动方式。

### 1 · 硬件、系统与基础工具
- **操作系统与显卡**：Ubuntu 22.04（x86_64），NVIDIA RTX 4090 D 24 GiB（实测驱动 `550.127.05`，CUDA `12.8`）。单机至少 3 张空闲 24 GiB GPU 用于三卡 DeepSpeed 微调，双机共 5 张 GPU 并行采集与盲测。
- **系统依赖**：安装无头 EGL 渲染库与 FFmpeg（支持 `libx264` 与 `ffprobe`，实测 `ffmpeg 4.4.2`）：
  ```bash
  sudo apt-get update && sudo apt-get install -y ffmpeg libegl1-mesa libgl1 libosmesa6 git-lfs
  ```
- **本机 SSH 别名配置**：在发起任务的本机 `~/.ssh/config` 中定义 `4090a` 和 `4090b`（真实地址与端口仅保存在本机，不写入仓库）：
  ```sshconfig
  Host 4090a
      HostName <4090A_HOST>
      Port <4090A_PORT>
      User root
      ServerAliveInterval 30

  Host 4090b
      HostName <4090B_HOST>
      Port <4090B_PORT>
      User root
      ServerAliveInterval 30
  ```

### 2 · Python 主虚拟环境（`$H/.venv`）
主环境基于 **Python 3.10**（实测 `3.10.22`）与 `uv` 管理，完整依赖清单已同步至 [env_70k/pyproject.toml](env_70k/pyproject.toml)。

**实测锁定的核心包版本**：

| 类别 | 关键包与实测版本 |
|---|---|
| 深度学习与分布式训练 | `torch==2.7.0+cu128`、`torchvision==0.22.0+cu128`、`deepspeed==0.20.2`、`accelerate==1.15.0`、`transformers==4.57.3`、`diffusers==0.37.1`、`safetensors==0.7.0` |
| 仿真与全身控制 | `mujoco==3.3.6`、`dm-control==1.0.21`、`gear_sonic[sim]`、`decoupled_wbc[full]`、`unitree-sdk2py`、`onnxruntime-gpu==1.17.1` |
| 数据、视频与配置 | `lerobot`（`github.com/songlin/lerobot@09929d80`）、`pyarrow==24.0.0`、`pandas==2.3.3`、`numpy==1.26.4`、`opencv-python==4.11.0`、`imageio==2.37.3`、`albumentations==1.4.18`、`tyro==1.0.13` |
| 备注（当前未预装） | `peft`、`flash_attn`、`timm`、`qwen_vl_utils` 当前不在 `$H/.venv` 中；若下一阶段为 VLM 骨干引入 LoRA，需先执行 `uv pip install peft` |

```bash
# 在共享目录 $H（默认 /wuji-vefps-D/wuji-il/yijie/code/HUMANO）下使用 uv 创建环境
# 注：pyproject.toml 依赖 PyTorch cu128、NVIDIA PyPI、onnxruntime-cuda-12 源及 third_party 本地源码包
uv venv --python 3.10 .venv
uv sync
uv pip install "deepspeed==0.20.2" "accelerate==1.15.0" "pyarrow==24.0.0" "pandas==2.3.3" "imageio[ffmpeg]==2.37.3"
```

### 3 · 上游代码、官方权重与数据集准备
1. **官方判分器与训练版 GR00T-N1.7**：
   - 将 LocoMan 官方仓库提交 `1ccfddefc6e1a3cb90c7016808731ee90525fcf4` 放到 `$REF/official`（提供 `eval.sync_eval_mujoco_gr00t.scoring.checker_for` 与 `checkpoint.prepare`）；
   - 将同一提交对应的训练版 GR00T-N1.7（支持 `strict_action_padding_mask` 与本地离线 `Cosmos-Reason2-2B` 路径）放到 `$REF/upstream`；
   - 激活环境时必须 `cd "$REF" && source env.sh`（见 [env_70k/env.sh](env_70k/env.sh)），确保 `$REF/upstream` 位于 `PYTHONPATH` 最前，并始终使用 `"$PY"`（即 `$H/.venv/bin/python`）与 `"$H/.venv/bin/torchrun"`，勿直接调用系统 `python`。
2. **下载官方预训练权重与 VLM 骨干**：
   - **官方 `checkpoint-70000`**：从 Hugging Face [`Zhutengjie/LocoMan`](https://huggingface.co/datasets/Zhutengjie/LocoMan/tree/48eb3836d72805bb2c672001401f668afb06c928/models/gr00t/checkpoint-70000)（固定 revision `48eb3836d72805bb2c672001401f668afb06c928`，完整来源见 [env_70k/base.json](env_70k/base.json)）下载至 `$MVP/checkpoints/locoman_official/checkpoint-70000`，并对照 [env_70k/SHA256SUMS](env_70k/SHA256SUMS) 核验哈希；
   - **`nvidia/Cosmos-Reason2-2B`**：下载并缓存至 `$MVP/checkpoints/locoman_official/nvidia/Cosmos-Reason2-2B`（供 `HF_HUB_OFFLINE=1` 离线训练/推理使用；采集时的视觉诊断服务同时支持读取本地 Cosmos 路径）；
   - 运行一次官方准备脚本生成离线运行时目录（自动校验 `unitree_g1_sonic` 槽位 `11` 与哈希）：
     ```bash
     cd "$REF" && source env.sh
     "$PY" "$REF/base.py"
     ```
3. **准备官方 36 任务基座数据集与 MuJoCo 场景资产**：
   - 从同一 Hugging Face 仓库下载官方 36 任务演示集（`sonic_six_mujoco_left`，共 4,549 条轨迹）放置/转换为 LeRobot v2.1 格式至 `$MVP/datasets/locoman_36tasks_base`；
   - 将 36 任务场景 XML 资产放至 `$MVP/LocoMan_fast/data`，运行 `code_v5_36tasks/stage_locoman_fast_and_disjoint.py` 与 `code_v5_36tasks/precompile_mjb_and_audit_disjoint36.py` 生成训练/评测零重叠场景清单与 `.mjb` 模型缓存。

### 4 · 感知与视觉诊断常驻服务（仅数据采集阶段需要）
- **SAM 3 目标定位服务（端口 `18832`，独立 Python 3.10 环境 `venv_sam3`）**：采集前须在每台采集主机本机启动并保持监听：
  ```bash
  # 在 SAM 3 服务目录（如 $MVP/../ws/code/loco）使用独立虚拟环境启动：
  CUDA_VISIBLE_DEVICES=0 /path/to/venv_sam3/bin/python -s scripts/rsi/sam3_server.py --port 18832
  # 确认健康：
  curl -sf http://127.0.0.1:18832/health
  ```
- **Cosmos-Reason2-2B 视觉诊断服务（端口 `18833`）**：由各采集启动脚本（`launch_step{2,3,4a}_*.sh`）自动调用 `code_v5_36tasks/cosmos_vlm_server.py --port 18833` 并在采集结束后自动关闭；盲测阶段完全不需要 SAM 3 与 Cosmos 服务。

### 5 · 环境配置一键自检
在远端主机完成上述配置后，运行以下命令确认 Python 环境、GPU CUDA、无头 EGL 渲染、GR00T 导入路径与统计文件全部就绪：
```bash
cd /wuji-vefps-D/wuji-il/yijie/locoman_mvp/evals_v5_36tasks/e1e_70000_20261212
source env.sh
CUDA_VISIBLE_DEVICES=1 MUJOCO_EGL_DEVICE_ID=1 "$PY" - <<'PY'
import torch, mujoco, deepspeed, gr00t
import g1_sonic_config
from eval.sync_eval_mujoco_gr00t.scoring import checker_for
print("OK:", torch.__version__, "CUDA:", torch.cuda.is_available(), "MuJoCo:", mujoco.__version__, "GR00T:", gr00t.__file__)
PY
"$PY" "$REF/check_config.py"
```

## 远端环境与复现

仓库包含源码、小型基文件和统计复核输入。训练与仿真需要已配置的共享 vePFS、LocoMan 数据与模型、MuJoCo/EGL、FFmpeg、CUDA、DeepSpeed、GR00T 上游代码和官方判分器。大文件、视频、仿真缓存和虚拟环境不在 Git 中。在两台机器的 SSH 配置中分别定义 `4090a`、`4090b`，连接信息只保存在本机。

**硬件约束**：始终设置 `CUDA_DEVICE_ORDER=PCI_BUS_ID`。**4090a 禁用物理 GPU 0**，只用 1、2、3；4090b 可用 0、1。单卡进程的 `cuda:0` 指掩码内第一张卡，MuJoCo 另设 `MUJOCO_EGL_DEVICE_ID`。两机采集前须有独立部署的 SAM3 服务监听本机 18832。不能停止 SAM3、`gpu_keepalive_gpus.py` 或 keepalive 会话，禁止通过 SSH 执行 `pkill -f`。VLM 所在卡最多一个策略进程。训练、采集、盲测分阶段串行，阶段内按下表并行。

| 主机 | 采集队列数 | 训练 | 盲测分片 |
|---|---|---|---|
| 4090a | GPU 1、2 各 3，GPU 3 为 VLM 加 1 | GPU 1、2、3 | 1 → 0/1/2，2 → 3/4/5，3 → 6/7/12 |
| 4090b | GPU 0 为 SAM3 加 2，GPU 1 为 VLM 加 1 | 无 | 0 → 8/9，1 → 10/11 |

### 目录与依赖

以下变量在两台远端的 Bash 会话中设置，后续命令沿用。共享目录只需部署一次。先在独立复现环境准备相同目录结构，保留历史运行目录的只读副本。脚本含绝对路径，迁移时需要一起调整。

```bash
set -euo pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID
MVP=/wuji-vefps-D/wuji-il/yijie/locoman_mvp
REF="$MVP/evals_v5_36tasks/e1e_70000_20261212"
S2="$MVP/rsi_70k_step2_20261214"
S3="$MVP/rsi_70k_step3_full_20261214"
S4="$MVP/rsi_70k_step4_20261214"
cd "$REF"
source env.sh
```

| 仓库或外部资源 | 远端位置 |
|---|---|
| `code/` 到 `code_v5_36tasks/` | 原名放在 `$MVP/` 下 |
| `env_70k/` 中的文件 | `$REF/`。另备 `$REF/official`、`$REF/upstream`、`$MVP/../ws/code/loco/src` 与 `$H/.venv`，其中 `H=$MVP/../code/HUMANO` |
| `step1_baseline/` | `$MVP/evals_v5_36tasks/eval_official_70k_full36_20261214/` |
| Step 2 脚本、`finetune_70k_pinned.py`、`build_wholebody_basis.py`、`basis/wholebody_empirical_basis.npz` | `$S2/`，保留 `harvest_*/rescued/` 下配对的 PKL、MP4 与原路径 |
| Step 3 两个启动脚本与采集、构建、评测 Python 文件 | `$S3/`。所有报告生成器在本地运行 |
| `basis/sonic_manifold_basis.npz`、`basis/semantic_manifold_map.npz` | `$MVP/checkpoints/` |
| 仿真与数据 | `$MVP/LocoMan_fast/{data,mjb_cache_36tasks}`、`$MVP/datasets/locoman_36tasks_base`、`$MVP/datasets/locoman_70k_step3_fullbase_zeroplanner` |
| 官方模型 | `$MVP/checkpoints/locoman_official/checkpoint-70000`，运行时 `$MVP/checkpoints/locoman_official/runtime/locoman/gr00t/166cd28a293f5ce8`。来源和版本见 [base.json](env_70k/base.json) |
| Cosmos | 训练使用 `$GROOT_COSMOS`，采集服务另读 `/wuji-vefps-D/wuji-il/lzicong/checkpoints/Cosmos-Reason2-2B` |
| Step 3 权重 | `$MVP/checkpoints/vla_70k_step3_full36_pinned/checkpoint-1200`，融合运行时路径见 `$S3/runtime_step3_ckpt1200_wise55.txt` |

### 1 · 只在 train_raw 采集

先在 4090a 准备双手任务 1 的私有模型。共享旧缓存缺少判分器所需的手推车顶板。下例使用训练场景 1 编译模型，每个场景继续读取各自的 `init_qpos`。原始场景 0 的车体几何不同。不要替换共享缓存。

```bash
CUDA_VISIBLE_DEVICES=1 "$PY" - "$S3" <<'PY'
import sys
from pathlib import Path
import mujoco
from locoman_36tasks_env import FAST_LOCOMAN_REPO, get_disjoint_36_manifest
from eval.sync_eval_mujoco_gr00t.scoring import checker_for
tid = "Bimanual-Coordination/task1"
entry = get_disjoint_36_manifest()[tid][1]
model = mujoco.MjModel.from_xml_path(str(FAST_LOCOMAN_REPO / "data" / entry["xml_rel_to_data"]))
checker_for(tid)(model, hold_seconds=0.0)
mujoco.mj_saveModel(model, str(Path(sys.argv[1]) / "raw__Bimanual-Coordination__task1.mjb"))
PY
```

两台主机各运行对应的一行。启动器管理端口 18833 的临时 Cosmos 服务。10 个队列、20 个任务批次共 376 回合。检查各目录的 `metrics.jsonl` 和 `rescued/`，两机均退出成功后再构建。原实验还使用 Step 2 采集池；仅重跑 Step 3 无法还原全部训练样本。

```bash
bash "$S3/launch_step3_harvest.sh" 4090a  # 仅在 4090a
bash "$S3/launch_step3_harvest.sh" 4090b  # 仅在 4090b
```

### 2 · 全基座挂载与训练（仅 4090a）

`build` 会重建目标数据集。基座前四个分块按目录链接，最后一个分块逐文件链接，新增回合从 4549 开始。先检查数据摘要，再启动三卡训练。采集按已记录场景和套件续跑，评测按 job_id 续跑；切换模型时务必隔离旧输出目录，以免复用旧回合。

```bash
bash "$S3/launch_step3_train_and_eval36.sh" build
cat "$MVP/datasets/locoman_70k_step3_fullbase_zeroplanner/step3_dataset_summary.json"
bash "$S3/launch_step3_train_and_eval36.sh" train
cmp "$GROOT_CHECKPOINT/statistics.json" "$(cat "$S3/runtime_step3_ckpt1200_wise55.txt")/statistics.json"
```

`train` 调用 `"$H/.venv/bin/torchrun"`，3 个进程，DeepSpeed ZeRO-2，全局批量 48，学习率 2e-5，共 1,200 步，每 600 步保存。看到 `STATS_PINNED_BIT_EXACT_OK` 后，`build_step2_dataset_and_ckpt.py --mode prepare_ckpt --wise-alpha 0.55` 生成运行时。

### 3 · 纯策略盲测与本地统计

```bash
# 两台主机各运行对应的一行
bash "$S3/launch_step3_train_and_eval36.sh" 4090a
bash "$S3/launch_step3_train_and_eval36.sh" 4090b
# 等两台全部分片结束，仅在 4090a 执行
bash "$S3/launch_step3_train_and_eval36.sh" merge
```

`run_step3_full36_eval.py --runtime-ckpt` 沿用 Step 1 的种子、扰动和双判分逻辑。所有环境固定 `eval_official`、`mode="baseline"`、`agent=None`、`critic=None`。在本地仓库根目录取回结果。以下命令会覆盖同名结果，建议在新工作副本运行。

```bash
MVP=/wuji-vefps-D/wuji-il/yijie/locoman_mvp
S3="$MVP/rsi_70k_step3_full_20261214"
scp "4090a:$S3/eval_full36/all_1080_results.jsonl" locoman_70k_step3_full36_eval_1080.jsonl
scp "4090a:$S3/step3_harvest_summary.json" locoman_70k_step3_harvest_summary.json
scp "4090a:$MVP/datasets/locoman_70k_step3_fullbase_zeroplanner/step3_dataset_summary.json" locoman_70k_step3_dataset_summary.json
python3 build_step3_full36_report.py
```

上述采集摘要来自已归档运行。新采集后须先合并两轮的指标与救援文件，按任务、场景和套件去重，优先保留通过严格筛选的短轨迹。仓库中的摘要可直接用于原实验复核。若更换数据或模型，请重新核对报告生成器中针对本次实验的文字解读。

## Step 3 工程约束

1. **锁定统计量。** `config.data.override_pretraining_statistics = False`。训练器把处理器文件复制到检查点根目录，所以分别对 `processor/statistics.json` 和 `checkpoint-1200/statistics.json` 与官方文件执行 `cmp`。统计漂移会改变相同令牌的归一化含义。
2. **导入顺序。** 从 `$REF` 加载 `env.sh`，始终使用 `"$PY"`。救援模块可能把 `loco/src` 放到前面，须让 `$REF/upstream` 下的 gr00t 优先，否则训练与推理可能加载不同实现。
3. **快照内存。** `OfficialJudge.clone()` 对 `checker.ctx` 使用 deepcopy memo，共享只读上下文并复制可变进度。每个锚点都复制大上下文曾造成约 100 GiB 级内存耗尽。
4. **动作与用手筛选。** 一般操作在 `anc_step >= 20` 禁止锁臂平移桥。纯下肢与特定抽屉关闭分支有例外。构建器按获胜标签检查规划器轨迹，若有引导帧，仅在末帧索引小于 55 且总长度减该索引至少 60 时切掉整个前缀，其余拒绝。用手统计必须在切片之后计算。
5. **模型和通信。** 双手任务 1 使用上面的私有 MJB。首次训练在第 600 步保存前卡在 NCCL 集合通信。保留 `NCCL_COMM_BLOCKING=1` 和 `TORCH_NCCL_USE_COMM_NONBLOCKING=0`，已验证两次保存和完整训练。

## Step 4 第二轮训练与盲测

1. **训练场景采集。** `build_wholebody_basis_v2.py` 在原有五个模式上增加前后、左右和双向转身六个示范残差。`distill_manifold_prior.py` 从 Step 2、3 同锚点的分支胜负与用手缺口提取先验。第一轮从 70k 训练 1,200 步，三路比例 50/25/25，融合系数 0.80/0.45。`harvest_70k_step4.py` 用该策略在 552 个新训练回合中保留 [157 条救援](locoman_70k_step4_r2_harvest_summary.json)，其中 40 条使用 SONIC 步态对齐。
2. **三路监督。** `build_step4_driftfree_streams.py` 按任务、场景、扰动类型和种子合并两轮。普通续段从首次干预前最多 3 帧开始，另切每次干预和交接窗口。旧规划器仅保留早期干预结束后的续段。视频按帧号裁切并检查长度。全量基座外有 [299 条续段和 333 个窗口](locoman_70k_step4_r2_streams_summary.json)，覆盖全部 23 项，19 项仍少于 20 条续段。姿态任务 6 的 2 左、8 右续段复制至 8 左、8 右。任务 5 基座仅 3/24 左手，未达双侧阈值。
3. **独立训练。** `finetune_70k_step4_mixture.py` 从官方 70k 重新开始，基座、续段、窗口按 55/22/23 混合，批量 48，学习率 2e-5，共 1,600 步。基座元数据单独复制，归一化统计与官方逐字节一致。动作头中 `vlln`、`vl_self_attention`、`state_encoder` 的微调权重占 0.78，其余浮点动作头参数占 0.45，其他参数沿用 70k。
4. **配对盲测。** 复用 Step 3 的纯策略评测器，按任务、场景、套件、作业编号、策略种子和站姿偏移核对三次运行。仅采集时启用视觉诊断与回退。

在独立复现环境将 Step 4 两个启动器、上述五个 Python 文件、`locoman_70k_step3_dataset_summary.json` 和 `locoman_70k_eval_official_1080.jsonl` 放到共享的 `$S4`。保留 Step 2、3 的采集日志和原始救援文件。下列各阶段依次执行，双机阶段同时启动并等待两机结束。

```bash
cd "$S4"
# 4090a
for phase in basis prior streams train; do bash launch_step4a_pipeline.sh "$phase"; done
# 每台分别将 HOST 设为 4090a 或 4090b
bash launch_step4a_pipeline.sh "$HOST"
# 4090a，init 仅执行一次，会清空 eval_r2_full36
bash launch_step4a_pipeline.sh summary
for phase in build train init; do bash launch_step4b_train_and_eval36.sh "$phase"; done
# 双机
bash launch_step4b_train_and_eval36.sh "$HOST"
# 4090a
bash launch_step4b_train_and_eval36.sh merge
```

将 `streams_r2.json` 和 `eval_r2_full36/all_1080_results.jsonl` 分别取回为 `locoman_70k_step4_r2_streams_summary.json` 与 `locoman_70k_step4_r2_eval_1080.jsonl`，运行 `python3 build_step4_r2_report.py` 复核[第二轮结果](locoman_70k_step4_r2_report.md)。

## Step 4C 步态过滤实验

复用两轮采集数据。步态干预末帧索引达到 55 时淘汰整条，否则只保留其后的原生续段。去重优先选择无步态干预的轨迹，再选较短续段。[292 条续段](locoman_70k_step4c_clean_streams_summary.json)中 44 条来自步态交接，其余 248 条提供 284 个纠错窗口。每个切片最多复制三份。从 70k 按 70/15/15 训练 1,200 步，融合系数为 0.58/0.45。多项设置同时改变，无法分离步态过滤的效果。

在 `$S4` 更新构建器并部署 `launch_step4c_clean_train_and_eval36.sh`。沿用上节流程，从 `build`、`train`、`init` 开始，再运行双机盲测和 `merge`。`init` 只清空 `eval_r2c_full36`。取回 `streams_r2c_clean.json`、`eval_r2c_full36/all_1080_results.jsonl` 为 `locoman_70k_step4c_clean_streams_summary.json`、`locoman_70k_step4c_clean_eval_1080.jsonl`，按页首命令复核。
