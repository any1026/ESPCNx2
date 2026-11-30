# A · B0 短跑与续训交接

B0 至 B3 的最新结果和逐图对照见 [阶段汇总](阶段汇总.md)。

张润申 · 2026-11-29

## 结果

两组均在 AutoDL 的 RTX 4080 上运行。训练采用 L1、Adam、batch 16、种子 100，学习率按 20,000 步余弦计划从 0.001 降至 0.00001。连续训练运行 520 步，并另起进程从第 500 步断点跑到第 520 步。

| 运行 | 数据 | 第 1 步 L1 | 第 520 步 L1 | 训练循环用时 | CUDA 峰值分配 |
|---|---|---:|---:|---:|---:|
| [B 首轮样例](b0_startup/) | B 清单的 2 对干净图 | 0.71512 | 0.01491 | 1.790 s | 55.15 MiB |
| [正式 DIV2K 短跑](b0_div2k/) | 训练集 `0001–0800` 共 800 张原图 | 0.60671 | 0.02462 | 68.594 s | 55.15 MiB |

两组第 501–520 步的逐步 L1 完全一致。最终模型、Adam、调度器、采样状态和 CPU/CUDA 随机状态也逐项一致。正式短跑启用了主机内存 HR 解码缓存，计时包含初次解码。结果用于验证训练与恢复流程，报告数值均为训练 L1。

## 产物

- 每组的 `continuous.json` 和 `resumed.json` 记录逐步损失、耗时、显存和配置，`verification.json` 记录精确续训比对。
- `continuous.step000500.pt` 是续训起点，`continuous.pt` 和 `resumed.pt` 是第 520 步的两个检查点。
- [正式短跑曲线](b0_div2k/l1_curve.png)、[样例短跑曲线](b0_startup/l1_curve.png)及各目录的 `environment.txt` 可用于组内复核。
- [正式数据指纹](b0_div2k/data_fingerprints.json)记录 800 张训练原图的 SHA256。全部原图按名称、长度和 CRC32 与 ETH 官方归档目录核对，`0001.png` 另与 B 的 SHA256 核对。B 分区表和运行源代码在 [运行脚本目录](运行脚本/)。

## 云端复现

以下命令从本页所在目录执行。样例脚本附有来自 B 提交 `3efdbf5` 的两个实际训练对，B0 从清单里筛选 `clean`。正式脚本需要包含 `0001.png` 至 `0800.png` 的 DIV2K HR 目录。

```bash
bash 运行脚本/run_short.sh /root/miniconda3/bin/python startup
bash 运行脚本/run_formal.sh /root/miniconda3/bin/python div2k /path/to/DIV2K_train_HR
```

复现会在脚本目录的 `results/` 内生成新断点。原断点校验配置中保存了训练时的数据绝对路径，跨目录复现时先用同一命令生成第 500 步检查点。`verify_resume.py` 也可以单独打开本页发布的两条日志和检查点做一致性核对。

数据和接口来自 [B 的交接提交 3efdbf5](https://github.com/any1026/ESPCNx2/commit/3efdbf55406d224a9ca8956deea1993095e0bae2)。
