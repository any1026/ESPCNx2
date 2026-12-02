# ESPCN ×2 的 JPEG 接缝前处理对照

固定混合退化训练的 ESPCN 及每张图的解码亮度。五组输出都用同一权重，PNG 保存的是 ×2 重建亮度。

| 编号 | `--method` | 处理 |
|---|---|---|
| ① | `base` | 直接 ESPCN |
| ② | `jump` | 在正确网格压低跨界跳变，沿用③的幅度上限和梯度衰减 |
| ③ | `slope` | 复用归档的四像素斜率校正 |
| ④ | `shifted` | 水平与垂直各错开 4 个 LR 像素，再运行③ |
| ⑤ | `adaptive` | 用亮度量化表调强度，或在解码像素上按各轴网格置信度调强度 |

⑤ 的验证版本在低频量化步长均值 ≤6 时旁路，≥24 时用完整强度，中间线性插值。只有像素时，从八个相位的边界斜率残差估计网格，使用 0.5 的先验强度乘各轴置信度。网格证据弱时可减弱校正或旁路。

## 验证结果与使用建议

2026-12-02 在 BSDS500 `images/val` 的 100 张图上冻结三份 ESPCN 权重，完成 9,000 条配对测量并通过验收。数值为相对①的 PSNR-Y 变化，单位为 dB。

| 前处理 | 干净 | 仅 JPEG Q45–85 | 仅 JPEG Q25 | 混合 Q45–85 | 混合 Q25 | 裁剪混合 Q25 |
|---|---:|---:|---:|---:|---:|---:|
| ② `jump` | −0.037 | +0.036 | +0.064 | +0.011 | +0.050 | +0.050 |
| ③ `slope` | −0.042 | +0.038 | +0.066 | +0.011 | +0.051 | +0.051 |
| ④ `shifted` | −0.043 | +0.016 | +0.012 | −0.003 | +0.004 | +0.004 |
| ⑤ `adaptive` | 0.000 | +0.011 | +0.066 | +0.006 | +0.051 | +0.030 |

- **日常推理用 `--method adaptive`。** 完整混合 Q25 上获得 +0.051 dB，95% 图像配对区间为 [0.045, 0.058] dB，与③持平。干净组与①一致。轻压缩的改善较小，也会低于固定强度校正。
- **已知是重压缩、网格已对齐时，②是简单可用的对照。** 完整混合 Q25 上，③仅比②多 0.0009 dB。③比④高 0.047 dB，95% 配对区间为 [0.041, 0.053] dB，说明在这组对照中块位置的贡献更大。
- **裁剪后的解码像素先用⑤自动估计。** 本轮固定偏移的模拟裁剪中，100 张图的双轴相位均估对，99 张的双轴置信度均达到上限。缺量化表时的半强度限制了恢复。下一轮可在独立开发集比较 `0.5 / 0.75 / 1.0` 三档，兼顾裁剪组收益与干净图表现，锁定后再用新留出数据复核。

当前结果适用于本轮合成退化、单次 JPEG 或指定偏移裁剪，以及亮度 ×2。真实多次转码和缩放后的块位置仍需独立测试。RTX 5090 上直接 ESPCN 和⑤的前处理加模型中位耗时分别约为 0.327 ms、0.874 ms，计时范围是算子与模型，端到端耗时需另外测量。

服务器实测使用代码提交 `d2bdd9078b929a57dbe52da7fa2ee58078ae90ed`。汇总位于实验目录的 `full/summary.json`，SHA256 为 `548acd092833c2510b1e6b3e0857b0c22a45c148271f31fbf6ec6fcbbb80adac`。

## 单图推理

在本目录运行，依赖 PyTorch（支持 `weights_only`）、Pillow 与 NumPy。

```bash
python -B infer.py --input image.jpg --weights /path/to/100/weights.pt --output outputs --device cuda
python -B infer.py --input image.jpg --weights /path/to/100/weights.pt --output adaptive --device cuda --method adaptive
python -B smoke.py --weights /path/to/100/weights.pt
```

默认输出五组 PNG 和 `inference.json`，记录文件指纹、×2 形状、网格、强度和算子用时。可用 `--device cpu` 或 `--method adaptive`。整张 JPEG 使用码流当前网格 `(0,0)`，依照原始解码像素坐标。已知裁剪相位时可以传 `--phase 5,3`。对于未知来源的 PNG，②–④以 `(0,0)` 为诊断参考，⑤自动估计。这里用的是亮度恢复，输出没有色度通道。

## 成对评价与恢复

冻结权重 [来自已有三种子归档](https://github.com/any1026/ESPCNx2/tree/b351f6431dfd5e15e21c56e74439f7e9b16698bf/experiments/espcn_server_20261201/results/runs)，每份放在 `weights/100`、`weights/101` 或 `weights/102`。对照使用归档的基础 ESPCN，独立于概率调制。四张 DIV2K 开发图用于短流和恢复检查。完整验证使用 [固定版本的 BSDS500 验证集](https://github.com/BIDS/BSDS500/tree/a04b7c6c3a9f0ace74bf205c72a43d32e1c72722)，其中 `images/val` 有 100 张图，与前期用过的 `images/test` 分开。

```bash
screen -dmS espcn_c_prefilter bash run_queue.sh /path/to/work /path/to/DIV2K_valid_HR /path/to/python
```

工作目录需放入 BSDS500 的 `bsds500.tar.gz` 及三个冻结权重。队列执行输入检查、CUDA 冒烟、四图短流、审计、完整验证和验收。短流暂停后从图像级记录继续，重新启动使用同一条命令。`status/` 和 `evaluation.log` 记录状态和日志。单图推理或评测不更新模型。

每张图生成干净缩小、仅 JPEG 的 Q45–85/Q25、混合退化的 Q45–85/Q25，并另设裁剪后的混合 Q25。裁剪组只把真实相位给固定网格对照，⑤仅看解码像素。这一组检验估计网格的损失与收益。PSNR-Y、SSIM-Y 裁 2 像素，块界和强边缘分别度量梯度 MAE。汇总以图为单位，先平均同图三个种子再成对重采样。`summary.json` 记录的计时是前处理加模型，单图日志另给解码及路由时间。
