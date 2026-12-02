# ESPCN ×2 的 JPEG 接缝前处理对照

固定混合退化训练的 ESPCN 及每张图的解码亮度。五组输出都用同一权重，PNG 保存的是 ×2 重建亮度。

| 编号 | `--method` | 处理 |
|---|---|---|
| ① | `base` | 直接 ESPCN |
| ② | `jump` | 在正确网格压低跨界跳变，沿用③的幅度上限和梯度衰减 |
| ③ | `slope` | 复用归档的四像素斜率校正 |
| ④ | `shifted` | 水平与垂直各错开 4 个 LR 像素，再运行③ |
| ⑤ | `adaptive` | 用亮度量化表调强度，或在解码像素上按各轴网格置信度调强度 |

⑤ 是待验证的规则。低频量化步长均值 ≤6 时旁路，≥24 时用完整强度，中间线性插值。只有像素时，从八个相位的边界斜率残差估计网格，使用 0.5 的先验强度乘各轴置信度。它对弱网格可以旁路。滤波阈值先冻结，外部集首次结果出来后才决定是否需要另一轮开发。

## 单图推理

在本目录运行，依赖 PyTorch（支持 `weights_only`）、Pillow 与 NumPy。

```bash
python -B infer.py --input image.jpg --weights /path/to/100/weights.pt --output outputs --device cuda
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
