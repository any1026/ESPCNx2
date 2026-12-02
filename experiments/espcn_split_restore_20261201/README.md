# ESPCN 分项恢复实验

同一共享 ESPCN 主干在第 3 层卷积后接轻量的空间残差修正。训练使用生成时已知的模糊、JPEG 标签，先检验分项修正的结构收益。

| 变体 | 结构 | 推理参数 |
|---|---|---:|
| base | 混合训练，基础 ESPCN | 58,212 |
| joint | 一个联合残差模块，看到两个标签 | 63,636 |
| parallel | 去 JPEG 和去模糊支路并行，按通道拼接后用 1×1 卷积融合 | 63,636 |
| split | 先去 JPEG 的门控残差，再去模糊的门控残差，两个模块均看到标签 | 63,636 |
| split_aux | split 加 JPEG 中间监督，训练多 32 个读出参数 | 63,636 |

训练每批 16 张小图，来自 4 个 HR 裁块的干净、模糊、JPEG、混合四联样本。每个四联样本共享裁剪坐标、原图和 HR 目标，模糊强度与 JPEG 质量在对应变体之间对齐。JPEG 中间输出监督只用于实际执行过 JPEG 的图。其目标是压缩前的小图，混合组保留同一种模糊。重建采用 L1，辅助权重为 0.25。

同预算比较 parallel 与 joint 衡量分项并行结构，比较 split 与 parallel 衡量串联次序，比较 split_aux 与 split 衡量中间监督。用混合组 PSNR-Y 和干净组变化判断收益，用禁用单支路和中间 LR 误差检验两条支路的作用。每 500 步按开发集四类等权 PSNR-Y 选点。PSNR-Y 和 SSIM-Y 在亮度量化到 8 位并裁边 2 像素后计算。中间误差按 0–1 的 LR 亮度 MAE 记录。

## AutoDL 启动

使用已经可用的 CUDA PyTorch、Pillow、NumPy 环境。数据根目录可包含官方的两个子目录 `DIV2K_train_HR`、`DIV2K_valid_HR`，也可直接包含 0001–0900 的 PNG。若服务器已有训练原图，直接复用。缺少数据时可用 [DIV2K 官方下载](https://data.vision.ee.ethz.ch/cvl/DIV2K/)；`fetch_div2k.py` 适合取少量样例，其 HTTP 范围请求由官方 ZIP 的 CRC 校验。

在项目根目录运行。示例是单种子 2,000 步，五组共用一个 GPU，顺序运行。先测开发集，获得匹配对照后才准备和评估封存集。

```bash
export PYTHON=/root/miniconda3/bin/python
HR=/path/to/DIV2K
CACHE=/path/to/cache
RUNS=/path/to/runs
"$PYTHON" -B train_split.py prepare --hr-root "$HR" --cache "$CACHE" --split train --crops 12
"$PYTHON" -B train_split.py prepare --hr-root "$HR" --cache "$CACHE" --split dev --crops 4
screen -dmS espcn_split_restore bash "$PWD/run_matrix.sh" train "$CACHE" "$RUNS" 2000 100
bash run_matrix.sh dev "$CACHE" "$RUNS" 2000 100
```

同一命令可恢复已存在的任务。恢复前会比对代码、数据裁块、环境和训练预算，确保训练样本序列延续。运行目录内有 `latest.pt`、`best.pt`、`train.log`、`progress.json` 和逐裁块评测表。同时启动相同运行目录会被锁拒绝。机器异常退出后，请在确认进程不存在的情况下清除该任务残留的 `running.lock`。

锁定各组开发权重后执行封存评测。

```bash
"$PYTHON" -B train_split.py prepare --hr-root "$HR" --cache "$CACHE" --split test --crops 4
bash run_matrix.sh test "$CACHE" "$RUNS" 2000 100
```

基础模型由课程仓库固定的 PyTorch Examples 提交引入，其许可证保存在 `vendor`。中间监督的设计参考了可控复合退化恢复的思想。[ESPCNx2 复现记录](https://github.com/any1026/ESPCNx2/tree/43b5c9bc62ca77e2c7a9d1763f312dbd1fc32750) · [CURE](https://arxiv.org/html/2607.03044v1)
