# ESPCN ×2 学习型 JPEG 校正器独立重建结果

**这是依据 Ylixe7 公开方法重建的独立训练结果。** 本次在 AutoDL 的 RTX 4080 SUPER 上加载项目既有 B1 并冻结其权重，从随机初始化的卷积特征层和零初始化的输出层开始训练低分辨率亮度校正器。实验沿用了有符号残差监督、纯像素网格置信度和 HR 跨块真边缘保护。卷积实现、超参数和训练得到的校正器权重均来自本次重建。[Ylixe7 原实验与 BSDS500 结果](https://github.com/any1026/ESPCNx2/blob/87fa3b02d6b6a4e776ac2bed7f55189b130b0fd4/experiments/espcn_jpeg_correction_blind/README.md)

## 本轮结果

三个候选各完成 5,000 步。开发集四个 JPEG 条件的最佳平均增量分别为 −0.00004 dB（四类输入）、+0.00002 dB（仅压缩配对，ReLU）和 **+0.28242 dB**（仅压缩配对，LeakyReLU 与残差缩放）。第三组在第 5,000 步入选，`best.pt` 与 `latest.pt` 字节相同。GPU 两步断点试验核对了校正器参数、Adam 状态与开发记录。两个 ReLU 对照接近原 B1，第二组第 1,750 步抽检发现第三层激活几乎全为零。

以下为 DIV2K 0821–0900 的 80 张留出整图，每种条件对应 80 组配对，共 480 行。三个方法共用同一冻结 B1，推理只用解码像素。表中 PSNR-Y 与增量均以 dB 计。

| 条件 | B1 | 学习型校正 + B1 | 相对 B1 | 相对手工自适应 |
|---|---:|---:|---:|---:|
| 干净 | 32.529 | 32.529 | 0.000 | 0.000 |
| 仅 JPEG，Q45–85 | 29.720 | 29.901 | +0.181 | +0.154 |
| 仅 JPEG，Q25 | 27.578 | 27.988 | +0.410 | +0.356 |
| 模糊加 JPEG，Q45–85 | 29.133 | 29.256 | +0.123 | +0.107 |
| 模糊加 JPEG，Q25 | 27.340 | 27.692 | +0.353 | +0.307 |
| 裁剪后混合，Q25 | 27.319 | 27.672 | +0.353 | +0.307 |

混合 Q25 组 80 张全有提升，相对 B1 的按原图配对 95% 区间为 [+0.302, +0.408] dB。80 张干净整图的门控值均为零。开发集干净小块的平均 PSNR-Y 下降了 0.053 dB。在混合 Q25 的最高对比度跨块真边缘处，学习型和手工自适应的误差分别为 43.249 和 43.039 灰度级。本轮为单训练种子，使用了与作者 BSDS500 盲测不同的数据和 B1。[逐图记录](holdout/measurements.csv) · [统计汇总](holdout/summary.json) · [选模记录](runs/selection.json)

## B2、B3 重训与迁移对照

在同一套独立重建方法下，B2、B3 各自冻结基座，用 DIV2K 的 800 张训练原图从零训练校正器，各完成 20,000 步。留出评测沿用这里的 80 张 DIV2K 整图，并将各自重训的校正器与直接迁移 B1 校正器配对比较。[B2、B3 结果与检查点](b2_b3_retrain_20261204/)

## 数据与训练

- 基座取自项目 AutoDL 正式训练的 B1，种子 100，开发集最佳步为 17,000。B1 有 58,212 个冻结参数，前端有 10,873 个可训练参数。输入亮度为 0 至 1，模型对 48×48 LR 块输出修正量，再由 B1 放大到 96×96。
- DIV2K 0001–0800 用于训练，每图固定 12 个上下文，共 9,600 个。0801–0820 用于开发，每图 4 个裁块，各生成 7 种退化，共 560 个样本。0821–0900 用作独立整图留出。三个分区都核对原图 SHA-256。
- 各组均为种子 100、5,000 步、批量 16、Adam 学习率 0.001。LR 监督目标为压缩前亮度减去解码亮度，SR L1 权重为 0.25。从第 501 步开始，对 JPEG 样本加入权重 0.10 的 HR 边缘项。真实跨块亮度跳变按 16、32、64 灰度级分档，保护权重依次为 0、1、2、4。
- 四类输入对照使用干净、模糊、JPEG、模糊加 JPEG。第二组只使用后两类压缩配对。第三组使用同样的压缩配对，卷积通道均为 1→24→24→24→1，将激活改为 LeakyReLU(0.1)，输入亮度映射到 −1 至 1，网络的残差输出除以 32。三组校正器初始输出都为零。
- 每 250 步保存断点，每 500 步在开发集评测。按仅 JPEG 与混合 JPEG 的 Q45–85、Q25 四组等权平均 PSNR-Y 增量选步数和模型。正式留出评测只加载已选定的权重。模型只接收解码像素，实际 JPEG 相位用于计算边缘指标。整图输出量化至 8 位，HR 四边各裁 2 像素。

## 使用权重

`runs/selection.json` 记录入选的实验名、训练步和 SHA-256。其目录里的 `best.pt` 用于推理，`latest.pt` 保存最终步模型和 Adam 状态。两个校正器权重均搭配同一份冻结 B1 使用。[最佳校正器](runs/jpeg_pairs_scaled_seed100/best.pt) · [续训断点](runs/jpeg_pairs_scaled_seed100/latest.pt) · [冻结 B1](weights/b1_s100_best17000.pt)

```python
import json
import sys
from pathlib import Path
import torch

sys.path.insert(0, "code")
from correction import Corrector, apply_correction, load_backbone, pixel_confidence

run = json.loads(Path("runs/selection.json").read_text())["selected"]
ckpt = torch.load(Path("runs") / run / "best.pt", map_location="cpu", weights_only=True)
corrector = Corrector(ckpt["config"].get("corrector_variant", "relu")).cuda().eval()
corrector.load_state_dict(ckpt["corrector"])
b1 = load_backbone("weights/b1_s100_best17000.pt", "cuda")
@torch.inference_mode()
def super_resolve(x):
    # x 为已解码的亮度，形状 [B, 1, H, W]，浮点 0 至 1，与模型在同一 GPU。
    return b1(apply_correction(x, corrector(x), pixel_confidence(x))).clamp(0, 1)
```

## 复跑与续训

在本目录执行以下命令。实验使用 Python 3.12、PyTorch 2.5.1（CUDA 12.4）、Pillow 11.0.0 和 NumPy 2.1.3。将两份公开 HR 归档解压到 `data/DIV2K_train_HR` 和 `data/DIV2K_valid_HR`，保留编号 PNG。缓存入口会核对训练和开发图像的 SHA-256。归档中的 `code/train_four_views.py` 保留了四类输入对照当轮使用的训练入口。[DIV2K 数据源](https://data.vision.ee.ethz.ch/cvl/DIV2K/)

```bash
python code/data_pipeline.py prepare --images data --cache cache \
  --split train --crops 12 --reference code/train_fingerprints.json
python code/data_pipeline.py prepare --images data --cache cache \
  --split dev --reference code/dev_manifest.json
```

要复算 80 张留出整图，可将 `$DIV2K_VALID_HR_ZIP` 设为 DIV2K 验证集 HR 归档的路径，再运行以下命令。留出入口会逐一核对图像指纹，输出逐图记录及配对区间。

```bash
python code/evaluate_whole.py --archive "$DIV2K_VALID_HR_ZIP" \
  --manifest code/holdout_hashes.json --backbone weights/b1_s100_best17000.pt \
  --checkpoint runs/jpeg_pairs_scaled_seed100/best.pt \
  --operators code/operators.py --output holdout_recomputed
```

续训时用 `--steps` 指定目标总步数。保留训练视图、校正器类型、种子、批量、损失权重和开发集评测间隔，从 `latest.pt` 恢复。下面的命令把入选实验复制到一个新的输出目录并续到 10,000 步，本轮发布的结果截止在 5,000 步。

```bash
[ -d runs/jpeg_pairs_scaled_seed100_to10000 ] || cp -a runs/jpeg_pairs_scaled_seed100 runs/jpeg_pairs_scaled_seed100_to10000
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -u code/train.py \
  --cache cache --backbone weights/b1_s100_best17000.pt \
  --output runs/jpeg_pairs_scaled_seed100_to10000 --resume \
  --jpeg-pairs-only --corrector-variant scaled_leaky --device cuda \
  --seed 100 --batch-size 16 --workers 6 --steps 10000 \
  --eval-every 500 --save-every 250 --log-every 100
```
