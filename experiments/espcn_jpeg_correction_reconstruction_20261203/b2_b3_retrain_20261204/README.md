# ESPCN ×2 的 B2、B3 JPEG 校正器重训

本轮延续依据 Ylixe7 公开方法做的独立重建。2026 年 12 月 4 日在 AutoDL RTX 4080 SUPER 上，分别为 B2、B3 从头训练 JPEG 校正器。每个校正器有 10,873 个可训练参数。卷积特征层按种子 100 初始化，输出层初始残差为零。两套 ESPCN 基座都是项目首轮正式训练的 20,000 步权重，在本轮保持冻结。B2 使用常数条件，B3 按校正后的输入预测条件，计算整图指标时采用原生整图推理。[B1 独立重建结果](../README.md)

## 完成情况

两组各完成 20,000 次 Adam 更新。核对优化器状态中的更新次数和两份训练日志后，确认均跑满。按训练索引逐项复算，两组各使用 320,000 个裁块样本，覆盖全部 800 张训练原图和 9,600 个缓存上下文。

| 基座 | 开发集最佳步 | 最佳步 JPEG 四组平均增益 | 第 20,000 步平均增益 | 权重 |
|---|---:|---:|---:|---|
| B2 | 13,500 | +0.31387 dB | +0.30627 dB | [最佳](runs/B2/best.pt) · [最终断点](runs/B2/latest.pt) |
| B3 | 13,500 | +0.32376 dB | +0.31942 dB | [最佳](runs/B3/best.pt) · [最终断点](runs/B3/latest.pt) |

## 80 张留出整图结果

使用第 13,500 步的开发集最佳权重评测。表中均为 PSNR-Y 配对增量。

| 退化 | B2 相对直接推理 | B3 相对直接推理 | B2 相对迁移 B1 校正器 | B3 相对迁移 B1 校正器 |
|---|---:|---:|---:|---:|
| 干净 | 0.000 dB | 0.000 dB | 0.000 dB | 0.000 dB |
| 仅 JPEG，Q45–85 | +0.218 dB | +0.214 dB | +0.045 dB | +0.054 dB |
| 仅 JPEG，Q25 | +0.449 dB | +0.466 dB | +0.051 dB | +0.070 dB |
| 模糊加 JPEG，Q45–85 | +0.147 dB | +0.154 dB | +0.019 dB | +0.021 dB |
| 模糊加 JPEG，Q25 | +0.377 dB | +0.399 dB | +0.029 dB | +0.039 dB |
| 裁剪后混合，Q25 | +0.378 dB | +0.400 dB | +0.029 dB | +0.039 dB |

完整混合 Q25 组在两个基座上相对直接推理均有 80/80 张图改善。相对直接迁移 B1 校正器，B2 的增量为 +0.02862 dB，95% 原图配对区间为 [+0.02309, +0.03467] dB。B3 的增量为 +0.03920 dB，区间为 [+0.03157, +0.04761] dB。B2 和 B3 的重训后平均 PSNR-Y 分别为 27.70780 和 27.71526 dB。

完整混合 Q25 组中，最强跨块真边缘的误差相对直接迁移 B1 校正器分别增加 0.476 和 0.643 灰度级。两个基座在 80 张干净图上都自动跳过了校正。逐图复算重现了上轮直接推理、手工自适应和 B1 校正迁移的 PSNR-Y。此处结果来自同一训练种子和合成退化。[960 条逐图记录](results/measurements.csv) · [统计汇总](results/summary.json) · [评测环境及权重指纹](results/context.json)

## 训练协议

- DIV2K 0001–0800 共 800 张原图，每张固定 12 个 128×128 上下文。训练时从中构造 48×48 的 LR 亮度块、压缩前亮度目标和对应的 96×96 HR。采样由种子和索引确定，B2 与 B3 使用同一顺序。
- 校正器用四层卷积、LeakyReLU(0.1) 和残差缩放。训练只用仅 JPEG 与模糊加 JPEG 的配对，覆盖 Q25、Q45–85 和不同的块网格相位。每组 20,000 次 Adam 更新，批量 16，学习率 0.001。
- 损失沿用 B1 校正器入选配置。主项为有符号 LR 残差 L1，HR 亮度 L1 权重为 0.25。从第 501 步加入权重为 0.10 的跨块真边缘保护，对亮度差档位赋权 0、1、2、4。
- 0801–0820 是开发集，20 张原图共 560 个固定样本。每 500 步评测，并按四个未裁剪 JPEG 开发组相对直接推理的平均 PSNR-Y 增量选出 `best.pt`。`latest.pt` 记录最后一步及 Adam 状态，每 250 步保存一次。
- 0821–0900 是整图留出集。以相同的基座、退化、像素置信度和指标，对比直接推理、手工自适应、原 B1 校正器直接迁移和本轮重训的校正器。每图每个退化和基座构成一行，8 位 Y 输出评测时四边各裁 2 像素。[迁移对照所用的 B1 校正器](../runs/jpeg_pairs_scaled_seed100/best.pt)

## 复跑

在本目录执行。使用 Python 3.12、PyTorch 2.5.1（CUDA 12.4）、Pillow 11.0.0 和 NumPy 2.1.3。将训练与验证 HR 归档解压到 `data`，保留 `DIV2K_train_HR`、`DIV2K_valid_HR` 以及编号 PNG。准备缓存时，脚本会逐图核对 SHA-256。训练脚本从各自目录的断点恢复。整图评测从验证集 ZIP 读取并验证留出图像。[DIV2K 数据源](https://data.vision.ee.ethz.ch/cvl/DIV2K/)

```bash
python code/data_pipeline.py prepare --images data --cache cache \
  --split train --crops 12 --reference code/train_fingerprints.json
python code/data_pipeline.py prepare --images data --cache cache \
  --split dev --reference code/dev_manifest.json
bash code/run_training.sh
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python code/evaluate_transfer.py \
  --archive "$DIV2K_VALID_HR_ZIP" --manifest code/holdout_hashes.json \
  --train-manifest cache/train.json --b2 weights/B2.pt --b3 weights/B3.pt \
  --corrector weights/jpeg_corrector_b1.pt --selection weights/selection.json \
  --retrained-b2 runs/B2 --retrained-b3 runs/B3 --output results_recomputed
```
