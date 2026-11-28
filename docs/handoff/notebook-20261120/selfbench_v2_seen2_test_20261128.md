# selfbench_v2_seen2_test_20261128：自建基准测试局，真实感知第二轮（分割规则 v3）——自身模型 D2 对直接发命令

> 预注册（2026-11-28 写，第二轮测试运行之前提交）。**这是同一批测试局在真实感知下的第二次查看。**第一轮：`selfbench_v2_seen_test_20261128`（规则 v2：A 33 / 120，RD2 43 / 120，+10，McNemar p 0.064，没证明；感知找对 80 / 120）。两轮都报告、并排列出、写明先后；第二轮不替换第一轮。

## 为什么有第二轮

- 第一轮没证明，卡在感知：30 局没找到目标，10 局挑到干扰物；伸手精度（手的中位误差 5.48 → 1.85 cm）和格子档（12 比 0）都和完美的一眼一致。
- 用户 11-28 同意：改进感知再测。改进只用开发局（dev，60 局）和新造的感知开发局（pdev，120 局，种子 976000 起，同样的生成和筛选，只渲染开局一眼、不跑机器人）上的图和真值分割；第一轮里我看过测试局的目标类型名并据此写了几条短语（已在第一轮条目里写明），v3 把这几条删了。

## 改了什么（只有分割，`sb_look_seg.py` v3）

- 短语表只留 dev、pdev 里出现的类型（删掉 7 条只为测试局类型写的），加 4 条在 pdev 图上选的叫法（small can、plastic bottle、spray can、bottle）。
- 没有表项时按类型名生成：去掉类别词、驼峰拆开；罐头（canned / can）写成 "can of …"；容器词在前的挪到最后。
- 只在找不到时退让：(1) 原短语 → (2) 原短语加一个容器词（bottle、jar、box、can、cup、carton、bag、tube，原短语里没有容器词时） → (3) 最后一个词；门槛仍是 0.1。
- dev + pdev 180 张图上（真值分割 IoU > 0.5 算找对）：v2 找对 136、挑错 16；v3 找对 150、挑错 24（dev 52 / 60，pdev 98 / 120）。v3 的退让规则写于看到 pdev 之前；最后 4 条叫法是看了 pdev 才加的。
- 开发局上 v3 的两组：A 18 / 60，RD2 37 / 60，RD2 多 20、少 1。

## 做法

- 同一批 120 个测试局（test.jsonl md5 13f640064d63639aa6ef476ed2064d91）。开局图沿用第一轮的（`bench_test_seen/look_isaac`：生成它的 sb_lookstate.py、sb_look_isaac.py、sb_isaac.py、sb_bench.py、sb_scene.py 和现在逐字节相同），所以两轮之间唯一的变化是分割规则。
- 分割 v3 → GraspGen-X → A 和 RD2（同第一轮的运行设置与 D2），输出 `bench_test_seen2/`。冻结代码副本 `asrun_seen2`（md5 见"冻结"）。

## 预测

- 感知：找到 100–118 / 120，找对 82–100。（v2 在测试局上的找对率 67 % 低于它在 dev + pdev 上的 76 %，按同样的落差推 v3 约 73 %。）
- A 30–44 / 120，RD2 40–58 / 120，RD2 − A +5 到 +20。主判据是否成立不确定：第一轮的不一致对是 17 / 7，找对的局多了以后预计在 19–24 / 7–9 左右，p 在 0.01–0.08 之间。

## 判据（同第一轮）

1. 主判据（合计，按局配对）：RD2 − A ≥ +10 局，并且精确 McNemar p < 0.05 → "真实感知（第二轮，看过第一轮结果后改了分割）下自身模型胜过直接发命令"。
2. +1 到 +9，或 p ≥ 0.05 → 没证明；≤ 0 → 有害。
3. 分档、感知成败只描述；两轮并排报告。
4. 有效性：两组各 120 行，每局两组用同一个抓取文件。

## 冻结

- 2026-11-28，第二轮测试的分割、抓取和运行都还没开始。
- 代码：`outputs/selfbench_20261127/asrun_seen2/repo`，CODE_MD5 md5 a8a82b2cdc2d1fac0e8c5cdd3a4343b5；`sb_look_seg.py`（v3）md5 75cb7959318a8233ceb2b52db0eb18ae。运行前核对。
- D2 model.pt md5 7f5af904c3160e113e948071f5b1532c；模板 96fd12bf…；test.jsonl 13f640064d63639aa6ef476ed2064d91；开局图 `bench_test_seen/look_isaac`（第一轮生成，120 张）。
- 命令：`sb_look_seg.py <bench_test_seen/look_isaac> <bench_test_seen2/cloud_seen>`、`grasps_graspgen.py <bench_test_seen2/cloud_seen>`（都从冻结副本），然后 `SB_REPO=<asrun_seen2/repo> SB_EPISODES=<test.jsonl> SB_BENCH_OUT=<bench_test_seen2> SB_LAST=119 SB_CLOUD=cloud_seen sb_dev.sh A 4 --method direct` 和 RD2（加 D2 的 --correct 参数），并行各 4 路；`sb_eval.py <bench_test_seen2>/rows A RD2`。

## 运行

## 结果（贴原始输出，不转述）

## 意外

## 结论与下一步

## 独立复核
