# 实验材料与复算入口

各目录保留当轮源码、报告和可核对结果。逐裁块或逐图 CSV 随对应目录的测量文件提供。权重保存各对照评测使用的检查点。训练采用公开数据的指定划分，复跑需要按下文准备原图或缓存。

## 12 月 13 日补充实验

[FourSR 正式训练总结](FourSR/formal_results/正式训练总结.md) 汇总了四组模型、三个种子和 12 份权重。在 DIV2K 80 图三档等权复评中，完整模型比普通 ESPCN 高 0.2689 dB，比去掉跨块提示后重训的模型高 0.0026 dB。Q25 下强边缘误差增加。详见[训练代码](FourSR/formal_results/server/FourSR/)和[逐种子统计](FourSR/formal_results/analysis/)。

[EdgeStudy](EdgeStudy_1213/) 和 [DIP Story](DIP_Story/) 记录两轮 AI 辅助探索。保留两个目录的相对位置，在仓库根目录运行以下命令即可复核存档数据。第三条命令会重新生成统计表和图表。

```sh
python -B experiments/EdgeStudy_1213/verify_adaptive.py
python -B experiments/DIP_Story/verify_results.py
python -B experiments/FourSR/formal_results/reproduction/audit.py
```

## 早期实验

| 阶段 | 入口 | 可核对材料 |
|---|---|---|
| 开题与启动 | [开题与文献](setup/references.md) · [启动记录](setup/startup-checks.md) · [固定上游冒烟](setup/upstream-smoke.json) · [D 评测代码与用例](setup/evaluation/) | 固定小批、断点、配对、裁边、PSNR-Y 与 SSIM-Y |
| B0–B3 短跑 | [A 交接](https://github.com/any1026/ESPCNx2/tree/43b5c9bc62ca77e2c7a9d1763f312dbd1fc32750) | 启动样例和正式数据短跑、权重与续跑核验 |
| 退化与条件接口 | [B 数据](https://github.com/any1026/ESPCNx2/tree/3efdbf55406d224a9ca8956deea1993095e0bae2/data) · [C 模块](https://github.com/any1026/ESPCNx2/tree/3e2d26433b081385e805f3d9c309a55d47100527) | 四类样例、分区、固定条件与预测条件 |
| 已知标签的分项恢复 | [训练方案](espcn_split_restore_20261201/README.md) · [服务器报告](espcn_split_restore_20261201/record/report.md) | 联合、并行、串联与中间监督，禁用支路与逐裁块结果 |
| B3 空间条件改版 | [训练方案](espcn_condition_branches_20261201/README.md) · [本机报告](espcn_condition_branches_20261201/record/local_report.md) | 基座、原 B3、共享条件与双支路的权重、消融和结果 |
| 网格和梯度损失 | [本机短训](espcn_jpeg_grid_20261201/) · [服务器正式汇总](espcn_server_20261201/results/summary.json) | 真实、随机、错位网格与两种梯度损失实验 |
| JPEG 量化约束与接缝 | [实验报告](espcn_quantization_20261201/实验报告.md) · [接缝前处理](espcn_quantization_20261201/seam_filter.py) | DIV2K、BSDS500 裁块和整图，量化、模糊估计、接缝、计时 |
| 傅里叶截止点 | [方案](espcn_fourier_training_20261202/protocol.md) · [复算](espcn_fourier_training_20261202/results/verified_summary.json) | 纯 L1 与 0.25、0.40、0.55，开发选档与留出对照 |
| 渐进频率加权 | [方案](espcn_fourier_ramp_20261202/protocol.md) · [复算](espcn_fourier_ramp_20261202/results/verified_summary.json) | 同中心窄过渡与宽斜率，DIV2K 和 BSDS500 外部验证 |
| 学习型 JPEG 校正与纯像素盲测 | [整图对照与结果](espcn_jpeg_correction_blind/) | GitHub 自适应前处理同口径比较、逐图盲测、路由记录与 Pareto 图 |
| 学习型 JPEG 校正器独立重建 | [B1 重建结果](espcn_jpeg_correction_reconstruction_20261203/) · [B2、B3 重训与迁移对照](espcn_jpeg_correction_reconstruction_20261203/b2_b3_retrain_20261204/) | 独立训练代码、检查点和同一批 80 张 DIV2K 留出整图记录 |
| 冻结 JPEG 插件跨底座 | [同权重迁移](espcn_jpeg_plugin_transfer_20261210/) | ESPCN、SwinIR-S 与 EDSR-baseline 的 Kodak 配对结果、边缘代价与复算 |

## 复算已有结果

在各实验目录运行下列命令。先解压对应的 `measurements.zip` 到它所在目录，保留压缩包内的相对路径。复算新训练的频域结果时，`audit.py` 会重写 `verified_summary.json`，可把结果目录复制到临时目录后运行。

| 实验目录 | 压缩包位置 | 命令 |
|---|---|---|
| `setup` | — | `python evaluation/evaluate_samples.py --output /path/to/startup-metrics.csv` |
| `espcn_split_restore_20261201` | `record/runs/` | `python audit_results.py record/runs/100 test /path/to/split-audit.json` |
| `espcn_condition_branches_20261201` | `record/runs/` | `python audit_results.py record/runs/100 test /path/to/condition-audit.json` |
| `espcn_server_20261201` | `results/runs/` | `python audit.py results/runs /path/to/grid-audit.json` |
| `espcn_quantization_20261201` | `results/` | `python analyze.py results` |
| `espcn_quantization_20261201` | `results/` | `python verify_followups.py results manifests/train.json manifests/dev.json manifests/test.json` |
| `espcn_fourier_training_20261202` 和 `espcn_fourier_ramp_20261202` | 各自的 `results/` | `python src/audit.py results audit` |

## 重新训练或推理

训练使用 CUDA PyTorch、Pillow 和 NumPy。完整划分为 DIV2K 0001–0800 训练、0801–0820 开发、0821–0900 留出。训练每图取 12 个上下文，开发和留出每图取 4 个。可从仓库根目录用通用缓存入口准备数据。源图根目录可含 `DIV2K_train_HR` 与 `DIV2K_valid_HR`，也可直接含编号 PNG。 [DIV2K 官方入口](https://data.vision.ee.ethz.ch/cvl/DIV2K/)

```bash
HR=/path/to/DIV2K
CACHE=/path/to/cache
PREP=experiments/espcn_server_20261201/src/reference/train_condition.py
python "$PREP" prepare --hr-root "$HR" --cache "$CACHE" --split train --crops 12
python "$PREP" prepare --hr-root "$HR" --cache "$CACHE" --split dev --crops 4
python "$PREP" prepare --hr-root "$HR" --cache "$CACHE" --split test --crops 4
```

- **正式网格与梯度对照**在对应目录用 `python src/server_experiment.py train --cache "$CACHE" --output "$RUNS"` 训练，再以同参数依次执行 `dev` 与 `test`。
- **JPEG 量化与接缝**使用 [正式网格实验的 runs](espcn_server_20261201/results/runs/) 作为 `--weights`，三组权重文件分别位于 100、101、102。传入 `--cache` 与 `--output` 后，先运行 `experiment.py dev` 和 `experiment.py test`，再运行 `diagnose.py` 与 `seam.py`。外部裁块和整图使用同一输出目录，依次执行 `external.py` 和 `full_image.py`，两者都传入包含 `images/test/` 的 BSDS500 压缩包 `--archive`。量化实验还使用 `jpeglib`，绘图使用 Matplotlib。 [BSDS500 原始说明](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html) · [实验使用的 BIDS 镜像](https://github.com/BIDS/BSDS500)
- **两轮频域训练**在各自目录以 `python src/fourier_experiment.py train --cache "$CACHE" --output "$RUNS"` 开始，随后执行 `dev`。截止点实验用 `python src/audit.py "$RUNS" select` 锁定开发集选择，宽斜率实验用 `python src/audit.py "$RUNS" lock` 锁定权重。之后运行 `test`，宽斜率外部测试运行 `bsds` 并传 `--bsds-archive`。
- **本机短训与侧路对照**用训练原图 0001–0064 的缓存和对应的 20 张开发、80 张留出图。准备训练缓存时，给入口提供只含前 64 张训练原图的目录，指定 `--crops 32 --allow-subset`。缓存指纹和裁块清单在条件分支实验的 `record/manifests`。本机网格试验的入口支持显式传入 `--cache`，留出评测直接读取保存的短训权重。
