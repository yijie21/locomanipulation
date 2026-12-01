# 交接：在另一台机器上采 SONIC 的 Dex1 数据并训练 D_Sx（2026-12-01）

写给接手的 agent。你没有 vastgpu 那边的记忆和实验笔记，需要的都在这份文档和它引用的文件里。**照顺序做，每一步都有"应该看到什么"和"不对怎么办"。**

## 1. 一句话任务

在一台挂了 `/wuji-vefps-D` 的机器（4090、4090b、H20、H20b 之一，用户会告诉你用哪台）上，用仓库里的脚本：

1. 采 SONIC 控制器在 **Dex1 手**上的自身模型训练数据（45 000 次重置，只用 CPU）；
2. 用采到的数据训练自身模型 **D_Sx**（一张显卡，约 10 分钟）；
3. 把数据和模型交回 vastgpu。

定靶场景的对比测试**不在你这边做**，由 vastgpu 的会话做（冻结的测试代码、测试局和旧记录都在那边）。

## 2. 背景和目前进度（12-01 14:10 UTC）

- **为什么做**：自身模型（预测"发这个伸手命令，手实际落在哪"的小网络）以前都在 SIMPLE 的 Dex3 手上采数据训练，而定靶场景用的是 Dex1 手，轻 150 g。ScaleBFM 上已确认这会让指尖系统偏高 1–1.6 cm（实验 `dex1_mass_20261201`）。用户 12-01 决定：两个控制器都在 Dex1 手上重采、重训。
- **ScaleBFM 那份**（`selfmodel_dex1data_20261201`）：vastgpu 上正在跑，14:06 UTC 采到 58 725 / 90 000，预计 18:00 UTC 采完，20:00 UTC 前后出定靶结果。不用你管。
- **SONIC 这份**（`selfmodel_sonicdex1data_20261201`，就是你的任务）：
  - 预注册已写好并锁定，副本在 `docs/handoff/notebook-20261120/selfmodel_sonicdex1data_20261201.md`（假设、预测、判据都在里面，**不要改**）。
  - vastgpu 上有一份排在 ScaleBFM 后面的同样采集（12 个进程，要 15–25 小时），留作备份。用户要你在核数多的机器上现在就开跑，以你这份为准。
  - 冒烟已在 vastgpu 上做过：Dex1 场景能采，不摔。
- **配方**（和旧模型 D_S 完全相同，脚本里已写死，不要改）：SONIC 原地不走路，停稳阈值 5 cm/s，最多等 6 s，参考保持 7.5 s；data3 式 30 000 次重置（种子 142000000，编号 140000000），data3b 式 15 000 次（143000000 / 141000000）。每次重置的命令只由"种子 + 重置序号"决定，和分成多少片无关。
- **参考耗时**：11-26 在 H20b 上采过同样规模的 Dex3 数据（`selfmodel_simplesonicdata_20261126`），90 个进程（54 + 36）用了 11.3 小时；每个进程约 1 核、约 2.85 GB 内存；每次重置中位 64.7 s（data3）、85.2 s（data3b）。

## 3. 你要做的事

下面的命令都在**目标机器上**执行（你在 Mac 上就先 `ssh` 进去，长命令放 tmux 里）。约定：

```bash
Y=/wuji-vefps-D/wuji-il/yijie
O=$Y/loco_outputs/selfmodel_sonicdex1data_20261201      # 本次所有输出都在这里，别处不写
RM=$O/asrun/code/scripts/experiments/selfmodel_sonicdex1data_20261201/remote
```

### 第 0 步：看机器

```bash
grep -c ^processor /proc/cpuinfo     # 这台容器实际能用的核数（nproc 显示的是宿主机，不能信）
uptime; free -g | head -2; df -h $Y | tail -1; nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv
tmux ls
```

- **磁盘**：`$Y` 所在的盘至少要有 30 GB 空闲（采集约 12 GB，训练中间文件约 10 GB）。
- **内存**：进程数 × 3 GB 要放得下。
- **keepalive**：这几台容器的显卡空闲太久会被平台重启，tmux 和所有进程都会死（vePFS 上的文件不丢）。采集只用 CPU，所以开跑前确认 `tmux ls` 里有 `keepalive`，`nvidia-smi` 里每张卡上有它的进程。没在跑就**先告诉用户**（用户此前批准过在这四台上开：脚本是 `$Y/tools/gpu_keepalive_gpus.py`，4090 上是 `$Y/tools/gpu_keepalive.py`，放在 tmux `keepalive` 里；4090 的 0 号卡常有别人的任务，不要占；H20b 每张卡显存上限 80 GB）。
- **别人的进程一律不碰**（4090 上有 tmux `sam3` 等服务）。

### 第 1 步：拿代码（分支 `selfwm` 的最新提交）

```bash
mkdir -p $O && cd $O
git clone --depth 1 --filter=blob:none --sparse --branch selfwm https://github.com/yijie21/locomanipulation.git git
cd git && git sparse-checkout set src scripts configs docs && git log --oneline -1
```

- 这样只下约 30 MB（整仓 600 MB）。
- 机器连不上 GitHub 时，在能连的机器（比如 Mac 的 `~/loco`）上执行，把代码直接送过去：

  ```bash
  git fetch origin selfwm
  git archive --prefix=git/ origin/selfwm src scripts configs pyproject.toml docs/handoff | ssh -p <端口> root@<主机> "mkdir -p $O && tar -x -C $O"
  ```

### 第 2 步：建冻结代码树

（脚本更新过的话先更新代码：`cd $O/git && git pull --ff-only`，再执行下面这条。）

```bash
bash $O/git/scripts/experiments/selfmodel_sonicdex1data_20261201/remote/sdr_setup.sh $O/git
```

- 应该看到：`set up: .../asrun/code`，以及提交号、文件数、链接数。
- 它做了什么：把代码复制到 `$O/asrun/code`（之后所有命令都从这份运行，**不要再改它**）；核对采集和训练要用到的 807 个文件的 md5；按 11-26 在 H20b 上跑通的方式建好链接和 python 启动器（`/usr/bin/python3.10 -S py4090b.py`）；装好 Dex1 空地场景（它引用的 55 个网格文件，按 vastgpu 的 md5 从这台机器的几个目录里找齐、复制进代码树）。
- 上一次 setup 中途失败留下的半成品（没有 `asrun/CODE_MD5`）会被自动重建，不用手工删。
- `FAIL: no mesh file with vastgpu's md5 ...`：这台机器上找不到内容相同的网格文件。把这一行和 `looked in` 那一行原样报给用户。
- `FAIL: ... is missing on this machine`：这台机器缺那个路径。把这一行原样报给用户，不要自己找替代品。
- `FAIL: the copied code is not the pinned code`：代码不是分支 `selfwm` 的最新提交，重新拿代码（先 `rm -rf $O/asrun $O/git`，这两个目录只有你刚建的东西）。

### 第 3 步：环境检查（约 1 分钟）

```bash
bash $RM/sdr_run.sh env
```

- 最后一行必须是 `ENV OK`。
- `WARN` 行（多半是库版本和 vastgpu 不同）：继续做，但把这些行原样写进最后的汇报。
- `ENV FAIL`：停下，把输出（`$O/logs/env.txt`）报给用户。常见的是 SONIC 模型文件 md5 不同（不是同一个 SONIC 版本），这种情况采出来的数据不能用。

### 第 4 步：冒烟（2 个进程，约 3–5 分钟）

```bash
# notebook: selfmodel_sonicdex1data_20261201
bash $RM/sdr_run.sh smoke
```

- 最后一行必须是 `SMOKE OK`。它采 8 + 4 次重置，和 vastgpu 的同一批重置对比：data3 的命令相差必须小于 1e-6（命令按 float32 存，不同 numpy 版本最后一位舍入可能不同，约 6e-8；种子或运动学模型不对时相差在 1e-3 以上）；落点只报差多少（不同机器上 SONIC 的落点不保证逐位相同，`WARN ... landed points differ` 可以继续，写进汇报）。
- 目录里留有上一次的冒烟（`$O/smoke_try1` 之类）时，还会打印 `INFO` 行：这台机器两次冒烟之间是否逐位相同。只是记录，不影响通过，写进汇报。
- 记下它打印的 `s/reset`（每次重置秒数），第 5 步估时间用。
- `SMOKE FAIL` 或进程退出码非 0：停下，把 `$O/smoke/smoke.txt` 和 `$O/smoke/data3.log` 末尾 30 行报给用户。
- 你的环境里有"实验笔记"拦截钩子、并且它说找不到条目时：`cp $O/git/docs/handoff/notebook-20261120/selfmodel_sonicdex1data_20261201.md ~/research-notebook/experiments/` 后重试。

### 第 5 步：定片数，启动采集

总进程数 P 按这台机器定，data3 和 data3b 按 3 : 2 分（两边差不多同时采完）：

| 机器 | 可用核数 | 建议 data3 片数 N3 | 建议 data3b 片数 N3B | 预计 |
|---|---|---|---|---|
| H20b | 171（我们最多用 160） | 78 | 52 | 8–11 小时 |
| 4090 | 87 | 45 | 30 | 没测过，估 8–14 小时 |
| H20 | 85 | 45 | 30 | 没测过，估 8–14 小时 |
| 4090b | 41 | 21 | 14 | 约 20 小时以上，不建议 |

- 机器上已有别的负载时，P 取"核数 − 现有负载 − 10"，不要超卖：11-25 在 4090b 上 85 个进程抢 41 核，每步慢了 15 倍。H20b 上超过 130 个进程吞吐不再增加。
- **片数一旦启动就不能改**（脚本会拒绝）。

```bash
# notebook: selfmodel_sonicdex1data_20261201
bash $RM/sdr_run.sh collect data3 78 0 77
bash $RM/sdr_run.sh collect data3b 52 0 51
```

- 进程是脱离终端的后台进程（`setsid nohup`），退出登录不影响。
- **两台机器都空闲时可以分着跑**（它们写同一个 vePFS 目录）：比如 H20b 上 `collect data3 110 0 109`，另一台上 `collect data3b 70 0 69`。同一个部分也可以拆：两台机器用同一个 N，各取一段片号。

### 第 6 步：启动后续流程（等采完 → 合并检查 → 训练 → 评估 → 列回传清单）

在**其中一台**机器上（要有空闲显卡），放 tmux 或后台：

```bash
# notebook: selfmodel_sonicdex1data_20261201
setsid nohup bash $RM/sdr_run.sh chain > $O/logs/chain.out 2>&1 < /dev/null &
```

- 它每 5 分钟看一次所有片是否都以 0 退出，全部结束后自动往下做，最后在 `$O/logs/run.log` 写 `DONE`。
- 训练用空闲显存最多的那张卡（要有 8 GB 空闲）；想指定就在命令前加 `SDR_GPU=<卡号>`。

### 第 7 步：盯进度，处理意外

```bash
bash $RM/sdr_run.sh status          # 第一行 "<已采重置数> 45000"，后面是各部分的片状态
tail -n 5 $O/logs/run.log
```

- 启动 20 分钟后看一次：每片日志（`$O/logs/data3_w0.log`）应有 `k/n resets ... s/reset` 的行，摔倒（falls）很少，跟丢（lost）约一成。用"每次重置秒数 × 剩余重置数 ÷ 进程数"估结束时间，报给用户。
- **容器被重启、进程全没了**：`status` 里出现 `not running`，或 run.log 出现 `NOTHING IS RUNNING`。先恢复 keepalive，然后**原样重跑第 5 步的 collect 命令**（同样的片数）——已采完的重置会跳过；再重跑第 6 步的 chain。
- **某片退出码非 0**：chain 会写 `FAIL ... shards exited nonzero` 并列出是哪几片。看 `$O/logs/<部分>_w<片号>.log` 末尾，是偶发问题（内存、被杀）就重跑同一条 collect 命令（只会重启没完成的片），再重跑 chain；同一片反复失败就停下报告。
- **FAIL check / gate 1**：数据检查没过，或摔倒加跟丢超过 20 %。**不要训练，不要改阈值**，把 `$O/data3/check.txt`、`summary.txt` 报给用户。
- 其他 `FAIL`：run.log 那一行里写了看哪个日志，把那个日志末尾 30 行报给用户。chain 可以原样重跑，做完的阶段会跳过。

### 第 8 步：结束后核对

run.log 出现 `DONE` 后：

```bash
grep -E "checks passed|best val|offline|return:|DONE" $O/logs/run.log
grep -v Warn $O/train/eval_dex1.txt | head -n 20
```

对照预注册的预测（只核对，不要因为不符就重跑）：

| 量 | 预测 | 判据 |
|---|---|---|
| data3 摔倒加跟丢 | 8–13 % | > 20 % 停（chain 已拦） |
| data3b 摔倒加跟丢 | 10–15 % | > 20 % 停（chain 已拦） |
| D_Sx 在自己验证集上的落点误差中位数（`SIMPLE val` 那一行） | 3.3–3.8 cm | > 4.5 cm：模型没学好，照样回传，但在汇报里标出来 |

### 第 9 步：回传到 vastgpu

要回传的文件列在 `$O/return.list`（约 2.1 GB：两个 `all.npz`、模型、日志），md5 在 `$O/return.md5`。目的地是 vastgpu 的

```
/workspace/code/locomanipulation-selfwm/outputs/selfmodel_sonicdex1data_20261201/incoming/
```

（保持相对路径；`incoming/` 是新目录，不会覆盖那边已有的东西）。vastgpu 连不到这几台机器，反过来的网络是通的，所以按下面顺序选一条：

1. **经 Mac 中转**（Mac 两边都能连，vastgpu 的地址在用户 Mac 的 ssh 配置里）：

   ```bash
   # 在 Mac 上
   mkdir -p ~/sonicdex1_return && cd ~/sonicdex1_return
   rsync -a --files-from=<(ssh -p <端口> root@<主机> cat $O/return.list) -e "ssh -p <端口>" root@<主机>:$O/ ./
   scp -P <端口> root@<主机>:$O/return.md5 ./
   rsync -a ./ <vastgpu>:/workspace/code/locomanipulation-selfwm/outputs/selfmodel_sonicdex1data_20261201/incoming/
   ```

2. **直接从这台机器推到 vastgpu**：需要这台机器的公钥（`cat ~/.ssh/id_*.pub`）加进 vastgpu 的 `authorized_keys`。把公钥交给用户，由用户决定并转给 vastgpu 的会话。
3. 两条都走不通：文件留在 `$O` 不动，把路径告诉用户。

传完在 vastgpu 那边核对：`cd .../incoming && md5sum -c --quiet return.md5`（由 vastgpu 的会话或用户做）。

### 第 10 步：汇报

把下面这些写成 `docs/handoff/selfmodel-sonicdex1-remote-result.md` 推到分支 `selfwm`（没有推送权限就把内容直接发给用户）：

- 用的机器、N3 / N3B、起止时间（UTC）、中途有没有重启；
- `$O/asrun/COMMIT`、`$O/logs/env.txt`、`$O/smoke/smoke.txt` 的全文（包括所有 WARN 行）；
- `$O/logs/run.log` 全文；
- `$O/data3/summary.txt`、`$O/data3b/summary.txt` 的前 12 行，两个 `check.txt` 里含 `PASSED` 或 `FAIL` 的行；
- `$O/train/eval_dex1.txt` 全文；
- `$O/return.md5` 全文，以及回传走的哪条路、是否传完。

只贴原始输出，不要转述，不要下"D_Sx 更好 / 更差"的结论——对比要等 vastgpu 的定靶测试。

## 4. 不要做的事

- 不要改配方（种子、编号、停稳规则、重置次数）、不要改冻结代码树、不要在启动后改片数。
- 不要写 `$O` 以外的任何地方。尤其不要写共享树 `$Y/ws/code/loco` 和别人的 `$Y/loco_outputs/*`。
- 不要删任何东西（唯一例外见第 2 步）。
- 不要跑定靶测试，不要拿这份模型去和别的结果比，不要更新报告或论文里的数字。
- 不要碰别人的进程和别人占用的显卡。
- 检查没过时不要绕过检查继续。

## 5. 交回之后 vastgpu 那边做什么（不是你的任务，供了解）

1. 核对 md5，把 `incoming/` 里的数据和模型放到登记的位置，停掉本机那份备份采集。
2. 续跑 `scripts/experiments/selfmodel_sonicdex1data_20261201/sdx_run.sh`（已完成的阶段会跳过）：D_Sx 和旧模型 D_S 在 Dex1、Dex3 两份数据上的离线对比；定靶测试（钢琴、按钮、书架各 60 局，旧模型 D_S 和 D_Sx 逐局配对）。
3. 按预注册的判据下结论，开独立复核，更新报告。

## 6. 更新记录

- 12-01 14:40 UTC：4090 上 setup 报 `FAIL: no G1 meshes`。原因：vePFS 上没有一个目录同时有 Dex1 的 5 个和标准 G1 的 50 个网格文件（vastgpu 上它们在同一个目录）。改法：`MESHES.md5` 记下 vastgpu 上 55 个文件的 md5，setup 从几个候选目录里按 md5 找齐并复制进代码树。本机把文件拆成两处模拟过：编译出的场景和 vastgpu 的逐项相同。
- 12-01 15:10 UTC：4090 上冒烟报 `SMOKE FAIL`，data3 命令最大相差 5.96e-08。原因：检查脚本的门槛 1e-9 比 float32 的分辨率还细（命令按 float32 存，0.5–1 之间的最小间隔正好是 5.96e-08），只有逐位相同才能过；那边 numpy 是 2.2.6，vastgpu 是 1.26.4，最后一位舍入不同。改法：门槛改为 1e-6，并打印有多少个数不同。这是检查脚本定错了，配方和数据不受影响。
  - 已经建过代码树、想换成新脚本时（只在正式采集开始之前可以这样做）：`cd $O && git -C git pull --ff-only && mv asrun asrun_try1 && mv smoke smoke_try1 && mv logs logs_try1`，然后从第 2 步重做。不要删，改名留着。

## 7. 文件索引

| 文件 | 内容 |
|---|---|
| `scripts/experiments/selfmodel_sonicdex1data_20261201/remote/sdr_setup.sh` | 建冻结代码树 |
| `.../remote/sdr_run.sh` | `env`、`smoke`、`collect`、`chain`、`status` 五个子命令（文件头有完整说明） |
| `.../remote/sdr_check.py`、`ref.json` | 和 vastgpu 的参考值对比（库版本、SONIC 模型 md5、Dex1 场景、冒烟段） |
| `.../remote/PINS.md5` | 采集和训练用到的代码文件的 md5 |
| `.../remote/MESHES.md5` | Dex1 空地场景引用的 55 个网格文件在 vastgpu 上的 md5 |
| `.../remote/scene/` | Dex1 空地场景和规划器用的运动学模型 |
| `.../sdx_run.sh`、`sdx_eval.py` | vastgpu 上的完整流程和定靶评估（你不用跑） |
| `docs/handoff/notebook-20261120/selfmodel_sonicdex1data_20261201.md` | 预注册（假设、预测、判据） |
| `docs/handoff/notebook-20261120/selfmodel_dex1data_20261201.md` | ScaleBFM 那份的预注册 |
| `docs/handoff/notebook-20261120/selfmodel_simplesonicdata_20261126.md` | 11-26 在 H20b 上采同类数据的完整记录（遇到环境问题先查这里） |
| `STATE.md`、`TODO.md` 第 39.12.5 节 | 本线整体状态和待办 |
