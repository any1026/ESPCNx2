# ESPCN ×2 B0–B3 训练结果

## 正式训练

2026-12-02 在 AutoDL RTX 5090 上完成首轮正式训练。四组使用种子 100，各训练 20,000 步。以下为 DIV2K 0801–0820 开发集结果，按四类平均 PSNR-Y 选择断点。

| 组别 | 最佳步 | 干净 PSNR-Y | 混合 PSNR-Y | 四类平均 PSNR-Y |
| --- | ---: | ---: | ---: | ---: |
| [B0](正式训练/results/runs/B0/) | 20,000 | 36.328 | 31.225 | 33.461 |
| [B1](正式训练/results/runs/B1/) | 17,000 | 35.791 | 31.593 | 33.520 |
| [B2](正式训练/results/runs/B2/) | 20,000 | 35.759 | 31.579 | 33.502 |
| [B3](正式训练/results/runs/B3/) | 20,000 | 35.755 | 31.588 | 33.515 |

PSNR-Y 单位为 dB。B1 相对 B0 在混合组提高 0.368 dB，干净组下降 0.537 dB。B3 相对 B2 在混合组提高 0.009 dB。这些结果对应种子 100 和开发集。

[正式训练说明](正式训练/README.md) · [训练与开发集曲线](正式训练/formal_curves.png) · [完整指标汇总](正式训练/results/runs/formal_summary.json) · [权重及文件校验值](正式训练/SHA256SUMS)

## JPEG 前处理验证

BSDS500 的 100 张验证图共完成 9,000 条配对测量，覆盖冻结权重种子 100、101、102。查看编号 ②–⑤ 与直接 ESPCN 的 [实验报告、逐图指标和示例](前处理验证/BSDS500_20261203/README.md)。

## 短跑与断点续训

本分支汇总四组在 AutoDL 上的短跑和断点续训。每组在 B 的联调样例和正式 DIV2K 训练集上分别跑了 520 步，并从第 500 步另起进程续跑 20 步。四组的逐步损失和最终检查点均与连续训练一致。

### 分组结果

| 组别 | 训练输入与模型 | 参数量 | 联调样例 | 正式 DIV2K |
|---|---|---:|---|---|
| B0 | 干净下采样，ESPCN 基座 | 58,212 | [日志与断点](B0/startup/) | [日志与断点](B0/div2k/) |
| B1 | 四类混合退化，ESPCN 基座 | 58,212 | [日志与断点](B1/startup/) | [日志与断点](B1/div2k/) |
| B2 | 同 B1 的退化，固定条件 (0.5, 0.5) | 60,422 | [日志与断点](B2/startup/) | [日志与断点](B2/div2k/) |
| B3 | 同 B1 的退化，预测概率经停止梯度后参与调制 | 60,422 | [日志与断点](B3/startup/) | [日志与断点](B3/div2k/) |

每个子目录中的 `continuous.json` 与 `resumed.json` 记录两条训练路径，`verification.json` 记录逐项一致性。 `continuous.step000500.pt` 是恢复起点，`continuous.pt` 与 `resumed.pt` 分别是两条路径的第 520 步状态。

正式训练使用 DIV2K 的 800 张 HR 图 0001–0800，输入为 48×48 Y 通道，监督图为 96×96。batch 为 16，种子为 100，Adam 学习率按 20,000 步余弦计划从 0.001 降至 0.00001。B1 至 B3 的 520 批裁剪和退化序列相同，每批四类各 4 张。B2 与 B3 的初始权重相同，均使用 L1 + 0.05 × BCE。

| 正式短跑 | 第 520 步 L1 | 末 20 步平均 L1 | 训练用时 s | CUDA 峰值分配 MiB |
|---|---:|---:|---:|---:|
| B0 | 0.02462 | 0.01987 | 68.59 | 55.15 |
| B1 | 0.02841 | 0.02327 | 75.48 | 55.15 |
| B2 | 0.02848 | 0.02391 | 77.97 | 80.84 |
| B3 | 0.02710 | 0.02256 | 74.23 | 80.84 |

用时包含 HR 解码和数据处理。B1 使用 RTX 4080 SUPER，B0、B2、B3 使用 RTX 4080。训练 L1 用于观察本阶段的训练行为。

### 对照与核验

- [启动样例逐图评测](对照与核验/startup_metrics.csv)记录四组在同一批 8 对图上的 PSNR-Y 与 SSIM-Y。用第 520 步正式权重，SR 裁剪并量化到 8 位 Y，HR 与 SR 各裁 2 像素。每类 2 对。
- B1 相对 B0 的总体差为 **+0.056 dB / +0.0085 SSIM-Y**，改善主要在 JPEG 和混合图。B3 相对 B2 的总体差为 **−0.105 dB / −0.0010 SSIM-Y**。这组对照的范围是两张原图的启动样例。
- [B2/B3 续训核验](对照与核验/paired_verification.json)、[条件打乱诊断](对照与核验/startup_condition_diagnostics.json)、[联调损失曲线](对照与核验/startup_loss_curves.png)和[正式损失曲线](对照与核验/div2k_loss_curves.png)集中保存在同一目录。
- [800 张训练图指纹](对照与核验/data_fingerprints.json)、[运行环境](对照与核验/运行环境/)和[原始代码指纹](对照与核验/原始指纹/)记录数据和执行环境。整理后的文件校验值见 [SHA256SUMS](SHA256SUMS)。

### 复现入口

[复现代码](复现代码/)保留各次训练实际使用的 A 方脚本、共用辅助代码和固定的 ESPCN 基座。 `b0_startup.py` 与 `b0_div2k.py` 对应 B0 的两套输入，`b1.py` 对应 B1，`b23.py` 对应 B2 和 B3。

1. 在 [B 的固定提交](https://github.com/any1026/ESPCNx2/tree/3efdbf55406d224a9ca8956deea1993095e0bae2/data)取得 `B_first_round_samples.zip` 或正式分区表。联调输入使用解压后的 `samples.csv`，正式输入使用 DIV2K `DIV2K_train_HR` 目录。
2. 运行 B2/B3 前，从 [C 的固定提交](https://github.com/any1026/ESPCNx2/tree/3e2d26433b081385e805f3d9c309a55d47100527)取得 `condition.py` 和 `variants.json`，放到本地 `复现代码/vendor/`。
3. 在 AutoDL 上运行相应的 `train-b0`、`train-b1`、`train-b2` 或 `train-b3`。正式短跑使用 `--hr-dir` 和 `--cache-hr`，联调样例使用 `--pairs-csv`。先连续训练 520 步，再复制第 500 步断点并续跑 20 步。

以下以正式 B3 为例，在仓库根目录执行。

```bash
PY=/root/miniconda3/bin/python
HR=/path/to/DIV2K_train_HR
mkdir -p b3_replay
"$PY" -B 复现代码/b23.py train-b3 --hr-dir "$HR" --cache-hr --device cuda \
  --seed 100 --batch-size 16 --schedule-steps 20000 --steps 520 \
  --keep-checkpoints --checkpoint b3_replay/continuous.pt > b3_replay/continuous.json
cp b3_replay/continuous.step000500.pt b3_replay/resumed.pt
"$PY" -B 复现代码/b23.py train-b3 --hr-dir "$HR" --cache-hr --device cuda \
  --seed 100 --batch-size 16 --schedule-steps 20000 --steps 20 \
  --resume --checkpoint b3_replay/resumed.pt > b3_replay/resumed.json
```

[早期 A 交接](https://github.com/any1026/ESPCNx2/tree/15b59c85d0abf5e4f244ec1ad05bf3f308869876)和[整理前的完整交接快照](https://github.com/any1026/ESPCNx2/tree/7eae5b94729c62bef76eba293dc19e7d5a84fa5d)保留在原提交，可查当时的复现包和路径。
