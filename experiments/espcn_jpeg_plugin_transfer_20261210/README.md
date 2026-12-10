# 冻结 JPEG 校正器的跨底座验证

2026 年 12 月 10 日，在 RTX 4080 SUPER 上用一个 **10,873 参数的 JPEG 亮度校正器**测试三种冻结 ×2 超分底座。校正器使用原盲测的 `binned_strong.pt`（种子 100）。目标是检验无需针对底座重新训练的迁移效果。每种底座在相同输入上独立比较直接推理和插件推理。

## 配对结果

每格是插件相对该底座直接推理的平均 PSNR-Y 增量，单位为 dB。每组 24 张图。

| 输入条件 | ESPCN B1 | SwinIR-S ×2 | EDSR-baseline ×2 |
| --- | ---: | ---: | ---: |
| 干净双三次缩小 | −0.0003 | +0.0003 | +0.0001 |
| 模糊＋JPEG Q25 | +0.2524 | +0.4309 | +0.3878 |
| Q25 后错位裁剪 | +0.2567 | +0.4376 | +0.3999 |
| 错位二次压缩 Q25→Q75 | +0.1499 | +0.2081 | +0.2083 |
| 模糊＋JPEG Q80 | −0.0417 | +0.0351 | +0.0333 |

混合 Q25 的图像配对 95% 区间依次为 `[+0.1977, +0.3028]`、`[+0.3522, +0.5124]` 和 `[+0.3135, +0.4605]` dB。Q25 和错位裁剪两组中三种底座均有 24/24 张图提升。混合 Q80 上两种新底座的区间均跨零，B1 的区间完全低于零。混合 Q25 最强跨块真边缘的梯度 MAE 平均增加约 3.26、5.69、5.40 个灰度级。 [逐图配对 CSV](results/paired_psnr_y.csv) · [区间及汇总](results/summary.json)

**结论。** 当前验证支持在这三种冻结底座间复用同一个插件，并在所测的合成重压缩、错位和二次压缩上提高平均 PSNR-Y。适用范围为一份校正器权重、Kodak 24 张原图的中心裁块、固定的 ×2 和合成退化配方。Kodak 曾用于原方案的外部实验。本轮新增的是同权重迁移对照。轻压缩过修、最强跨块真边缘的误差，以及真实来源和其他编码设置下的表现，需要进一步验证。

## 实验口径

- 使用 Kodak 24 张图，每图取中心 256×256 HR 上下文。退化基于双三次 ×2、高斯模糊（半径 0.8）和 Pillow JPEG 4:2:0。错位偏移由固定的图像编号决定，HR 目标按对应坐标裁剪。最终输入为 112×112 LR，输出为 224×224。二次压缩组的块界误差用末次网格计分。 [图像来源](https://github.com/MohamedBakrAli/Kodak-Lossless-True-Color-Image-Suite/tree/master/PhotoCD_PCD0992)
- 校正器读解码亮度，用横纵 8 像素周期置信度缩放有符号残差。RGB 模型在裁剪到合法取值前把同一个亮度增量加到三个通道。零置信度时走原输入。真实相位仅用于评测边缘。
- 使用 Y 通道计算 PSNR，输出量化到 8 位口径，HR 四边各裁 2 像素。强边缘指标选择 HR 真值亮度跳变至少为 64 灰度级的块界位置。按原图做 5,000 次配对 bootstrap，随机种子 100。
- ESPCN B1、SwinIR-S、EDSR-baseline 分别有 58,212、910,152、1,369,883 个参数。SwinIR 使用作者的轻量 ×2 权重。EDSR 使用 MMEditing 的 DIV2K ×2 权重，将检查点键映射到等价的官方 EDSR 网络，并使用原检查点的 `[0,1]` 输入范围。 [SwinIR 官方权重](https://github.com/JingyunLiang/SwinIR/releases/tag/v0.0) · [EDSR 检查点](https://edit.readthedocs.io/en/latest/restorers_models.html#edsr-enhanced-deep-residual-networks-for-single-image-super-resolution)

## 复算和重跑

无需 GPU 即可用 `python recompute.py` 核对 360 条配对记录、均值、区间和强边缘指标。`context.json` 保留底座、校正器、源码与 24 张图的 SHA-256。 [复算脚本](recompute.py) · [运行指纹](results/context.json)

重跑使用 Python 3.10、PyTorch 2.1.2+cu118、Pillow、NumPy 和 timm 0.4.12。在本目录配置 `assets/b1.pt` 和 `assets/corrector.pt` 为项目原盲测的种子 100 权重，按 `context.json` 核对。原权重不在此目录重复存放。图像文件整理为 `data/kodak/kodim01.png` 至 `kodim24.png`。按队列中的来源准备其余底座源码和检查点，并复制本仓库的 `experiments/espcn_jpeg_correction_reconstruction_20261203/code/correction.py` 到本目录。校正器网络在 `verify.py` 按原版结构实例化，导入的文件提供置信度、亮度残差相加和边缘计分等共用函数。 [原版网络结构](../../docs/research/07_final_architecture.md) · [下载入口与队列](prepare.sh) · [推理代码](verify.py)

在空结果目录先运行 `python -B verify.py smoke swinir edsr`，通过后运行 `python -B verify.py pilot swinir edsr`。推理按图原子写入 `results/by_image/`，重跑同一配置会跳过已有记录。结果已同时保存原始汇总和 CSV，无需重跑即可复核结论。
