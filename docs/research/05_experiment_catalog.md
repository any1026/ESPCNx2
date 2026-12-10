# 05 实验目录

[研究档案首页](README.md) · [实验目录](05_experiment_catalog.md) · [证据索引](10_references_and_evidence.md)

实验编号按问题簇编制。同一训练问题的短跑、等预算消融或独立验证在同条记录标注子实验。带本地来源的材料在索引中保留相对原路径、SHA-256 及主要数据摘录。


<a name="e01"></a>

## E01 四人启动与 B0–B3 短跑

**目的、原理及假设。** 核对四类样例、指标、520 步及断点续训。

**条件、控制和对照。** 两张联调原图、相同配对、重载及错配用例。

**实测、解释及适用范围。** 确认管线可跑，条件头仅为早期诊断。

**证据。** [startup-checks.md](../../experiments/setup/startup-checks.md) · [evaluation](../../experiments/setup/evaluation/) · [固定提交](https://github.com/any1026/ESPCNx2/blob/43b5c9bc62ca77e2c7a9d1763f312dbd1fc32750)。

<a name="e02"></a>

## E02 B0–B3 正式基线

**目的、原理及假设。** 用同结构比数据、用等参条件比信息。

**条件、控制和对照。** DIV2K 800 训练、20 开发、单种子 20,000 步。

**实测、解释及适用范围。** B1 对 B0 混合 +0.368、干净 −0.537 dB；完整正式多种子验收待补。

**证据。** [README.md](https://github.com/any1026/ESPCNx2/blob/9956705cc6aa210ae41e313df36a4fc23527452c/%E6%AD%A3%E5%BC%8F%E8%AE%AD%E7%BB%83/README.md) · [formal_summary.json](https://github.com/any1026/ESPCNx2/blob/9956705cc6aa210ae41e313df36a4fc23527452c/%E6%AD%A3%E5%BC%8F%E8%AE%AD%E7%BB%83/results/runs/formal_summary.json)。

<a name="e03"></a>

## E03 已知标签的联合、并联、串联

**目的、原理及假设。** 中间图配对检验去模糊与去 JPEG 分工。

**条件、控制和对照。** 服务器同预算，固定数据与基座对照，关闭各支路。

**实测、解释及适用范围。** 完整结构接近基座；关闭去模糊/去 JPEG 约 −0.052/−0.004 dB。

**证据。** [report.md](../../experiments/espcn_split_restore_20261201/record/report.md) · [audit_results.py](../../experiments/espcn_split_restore_20261201/audit_results.py)。

<a name="e04"></a>

## E04 空间双条件侧路

**目的、原理及假设。** 全图概率换为空间特征，核查专属性。

**条件、控制和对照。** 单种子 2,000 步，原 B3、等参共享侧路和 B1。

**实测、解释及适用范围。** 对 B1 混合 +0.012 dB，区间跨零；关 JPEG 侧路也伤干净图。

**证据。** [condition_model.py](../../experiments/espcn_condition_branches_20261201/condition_model.py) · [local_report.md](../../experiments/espcn_condition_branches_20261201/record/local_report.md) · [local_test_audit.json](../../experiments/espcn_condition_branches_20261201/record/local_test_audit.json)。

<a name="e05"></a>

## E05 网格提示和梯度损失

**目的、原理及假设。** 验证正确位置及局部导数监督。

**条件、控制和对照。** 服务器 800 张训练、10,000 步，多种子；真、错相位及损失替换。

**实测、解释及适用范围。** 正确网格混合平均 +0.016 dB，仅一个种子为正；两种梯度损失近零。

**证据。** [espcn_jpeg_grid_20261201](../../experiments/espcn_jpeg_grid_20261201/) · [server_experiment.py](../../experiments/espcn_server_20261201/src/server_experiment.py) · [summary.json](../../experiments/espcn_server_20261201/results/summary.json)。

<a name="e06"></a>

## E06 JPEG 量化区间回投

**目的、原理及假设。** 量化区间约束频率候选。

**条件、控制和对照。** DIV2K 基准退化，真实模糊参数与估计参数，中心/区间对照。

**实测、解释及适用范围。** 常规混合 +0.056→+0.002 dB；退化估计误差会限制效果。

**证据。** [protocol.md](../../experiments/espcn_quantization_20261201/protocol.md) · [实验报告.md](../../experiments/espcn_quantization_20261201/%E5%AE%9E%E9%AA%8C%E6%8A%A5%E5%91%8A.md)。

<a name="e07"></a>

## E07 规则接缝前处理

**目的、原理及假设。** 区分位置线索与压制真实边缘的代价。

**条件、控制和对照。** 冻结 ESPCN，BSDS500 test 200 及 val 100 分别复跑。

**实测、解释及适用范围。** 200 整图混合 Q25 +0.054 dB；另 100 整图来源信息版 +0.051 dB。

**证据。** [seam_filter.py](../../experiments/espcn_quantization_20261201/seam_filter.py) · [full_image.json](../../experiments/espcn_quantization_20261201/results/full_image.json) · [README.md](https://github.com/any1026/ESPCNx2/blob/a14c24f99620e8846d9a8674f0cbde9de40bd329/%E5%89%8D%E5%A4%84%E7%90%86%E9%AA%8C%E8%AF%81/BSDS500_20261203/README.md)。

<a name="e08"></a>

## E08 傅里叶截止点

**目的、原理及假设。** 频率监督能否补高频。

**条件、控制和对照。** 共享 L1 预热，DIV2K 开发选档、80 图留出。

**实测、解释及适用范围。** 选 0.55，混合常规/Q25 +0.010/+0.006 dB。

**证据。** [protocol.md](../../experiments/espcn_fourier_training_20261202/protocol.md) · [fourier_experiment.py](../../experiments/espcn_fourier_training_20261202/src/fourier_experiment.py) · [verified_summary.json](../../experiments/espcn_fourier_training_20261202/results/verified_summary.json)。

<a name="e09"></a>

## E09 渐进频率加权

**目的、原理及假设。** 同中心比较频带过渡宽窄。

**条件、控制和对照。** 三种子，同预算，DIV2K 80 与 BSDS500 200。

**实测、解释及适用范围。** 宽对窄在 DIV2K 常规混合 +0.0147 dB、区间跨零；外部为 −0.0020 dB。

**证据。** [protocol.md](../../experiments/espcn_fourier_ramp_20261202/protocol.md) · [verified_summary.json](../../experiments/espcn_fourier_ramp_20261202/results/verified_summary.json)。

<a name="e10"></a>

## E10 普通与膨胀残差块

**目的、原理及假设。** 检验容量和感受野。

**条件、控制和对照。** 64 张训练，三种子，同初始化和 2,000 步；DIV2K 80 图。

**实测、解释及适用范围。** 普通残差混合 Q25 +0.014 dB、区间跨零；膨胀未稳定改善。

**证据。** [experiment.py](evidence/local_sources.md#s-d86e7a2122dd) · [configuration.json](evidence/local_sources.md#s-c95517b5ddc9) · [test_summary.json](evidence/local_sources.md#s-1756b0155602)。

<a name="e11"></a>

## E11 重压缩采样比例

**目的、原理及假设。** 以训练覆盖补足 Q25。

**条件、控制和对照。** 0%、12.5%、25% JPEG 相关视图替换，固定同预算，DIV2K 80 图。

**实测、解释及适用范围。** 25% 混合 Q25 +0.021 dB，干净 −0.056 dB，12.5% 收益不明确。

**证据。** [train_quality.py](evidence/local_sources.md#s-ec5b7ce7454f) · [configuration.json](evidence/local_sources.md#s-ebe61c0af6d4) · [test_summary.json](evidence/local_sources.md#s-101aec0dcd55) · [test_summary.json](evidence/local_sources.md#s-9c5f5f20d306)。

<a name="e12"></a>

## E12 本地相位方向门控与梯度

**目的、原理及假设。** 显式匹配横纵相位和强边缘。

**条件、控制和对照。** 对齐及偏移裁块，错位/关闭门控及梯度对照，DIV2K 80 图。

**实测、解释及适用范围。** 相位开关差异小；强边缘损失有局部收益但对齐混合 Q25 −0.099 dB。

**证据。** [train_directional.py](evidence/local_sources.md#s-afc2a2859ec0) · [test_aligned_summary.json](evidence/local_sources.md#s-21cd640fe9ae) · [test_cropped_summary.json](evidence/local_sources.md#s-36ba8b3435f1)。

<a name="e13"></a>

## E13 LR 配对有符号残差

**目的、原理及假设。** 用压缩前 LR 监督，可保留原模糊。

**条件、控制和对照。** 冻结本地 B1，ReLU 到中心化 LeakyReLU，像素/梯度消融，DIV2K 80 图。

**实测、解释及适用范围。** 对齐混合 Q25 像素 +0.297，梯度后 +0.319 dB。

**证据。** [train_jpeg_supervised.py](evidence/local_sources.md#s-ae6d434250c4) · [test_aligned_summary.json](evidence/local_sources.md#s-8afd5ac52574)。

<a name="e14"></a>

## E14 均匀、LR 和 HR 分档护边

**目的、原理及假设。** 把额外误差约束放到最终 HR。

**条件、控制和对照。** 相位及真值定位，冻结 B1，1,000 步续训，BSDS500 test 200 裁块。

**实测、解释及适用范围。** HR/LR 约 +0.278/+0.276 dB；分档最高档仍比直接 B1 高约 6.0%。

**证据。** [train_jpeg_seam_protection.py](evidence/local_sources.md#s-a9ab9dbbb0f4) · [train_jpeg_binned_protection.py](evidence/local_sources.md#s-dae8fdb0f700) · [configuration.json](evidence/local_sources.md#s-bb0c1c32a232) · [bsds500_test_cropped_summary.json](evidence/local_sources.md#s-f75076b83e1d) · [bsds500_test_cropped_summary.json](evidence/local_sources.md#s-8e1cba62e548)。

<a name="e15"></a>

## E15 局部真值、收益门控和 B1 特征

**目的、原理及假设。** 学哪里减小残差可保护边缘。

**条件、控制和对照。** 同批裁块比较真值参照、标签门控和收益门控；另做等宽特征对照。

**实测、解释及适用范围。** 真值达到联合门槛，学习版未达到；Conv3 增益约 0.001 dB。

**证据。** [train_jpeg_gain_gate.py](evidence/local_sources.md#s-3fa4d827a529) · [bsds500_test_cropped_summary.json](evidence/local_sources.md#s-f04d71e9d752) · [bsds500_matched_teacher_summary.json](evidence/local_sources.md#s-7384847a3a3a) · [bsds500_val_fixed_summary.json](evidence/local_sources.md#s-1a5873c543d1)。

<a name="e16"></a>

## E16 像素置信度软路由

**目的、原理及假设。** 用部署可得的周期信号选择校正量。

**条件、控制和对照。** BSDS500 val 100 整图，同三 B1，规则版、无条件、软路由；另跑 200 张官方 train。

**实测、解释及适用范围。** 混合 Q25 +0.225 dB，干净零变化；另批 4/200 干净触发且软门控代价小。

**证据。** [evaluation.json](../../experiments/espcn_jpeg_correction_blind/evaluation.json) · [blind_summary.json](../../experiments/espcn_jpeg_correction_blind/blind_summary.json) · [matched_summary.json](../../experiments/espcn_jpeg_correction_blind/matched_summary.json) · [evaluate_jpeg_blind_comparison.py](evidence/local_sources.md#s-6be596c74019) · [summary.json](evidence/local_sources.md#s-a311aeb4a713)。

<a name="e17"></a>

## E17 公开方法独立重建

**目的、原理及假设。** 在另一 B1 权重和训练实现上检验可重复性。

**条件、控制和对照。** 800 张训练，三实验臂各 5,000 步，单种子；80 DIV2K 留出整图。

**实测、解释及适用范围。** 缩放 LeakyReLU 入选，混合 Q25 对冻结正式 B1 +0.353 dB。

**证据。** [correction.py](../../experiments/espcn_jpeg_correction_reconstruction_20261203/code/correction.py) · [train.py](../../experiments/espcn_jpeg_correction_reconstruction_20261203/code/train.py) · [summary.json](../../experiments/espcn_jpeg_correction_reconstruction_20261203/holdout/summary.json)。

<a name="e18"></a>

## E18 B2/B3 重训与迁移

**目的、原理及假设。** 测校正器是否需要适配自己的基座。

**条件、控制和对照。** 冻结各条件基座，分别 20,000 步，80 DIV2K 整图，比较迁移 B1 校正器。

**实测、解释及适用范围。** 混合 Q25 对迁移分别约 +0.029/+0.039 dB，最强边缘误差上升。

**证据。** [evaluate_transfer.py](../../experiments/espcn_jpeg_correction_reconstruction_20261203/b2_b3_retrain_20261204/code/evaluate_transfer.py) · [summary.json](../../experiments/espcn_jpeg_correction_reconstruction_20261203/b2_b3_retrain_20261204/results/summary.json)。

<a name="e19"></a>

## E19 跨图像域与 CLIC 训练对照

**目的、原理及假设。** 分离图像内容变化与合成协议。

**条件、控制和对照。** Kodak 24、Tecnick 40；CLIC 9 及 BSDS500 200，对照同预算 DIV2K-only。

**实测、解释及适用范围。** 固定模型混合 Q25 正增益；引入 CLIC 无明确同预算优势。

**证据。** [train_jpeg_clic_transfer.py](evidence/local_sources.md#s-a3b59c531311) · [clic_holdout.json](evidence/local_sources.md#s-e3973a0fb270) · [kodak.json](evidence/local_sources.md#s-d4093256ec6c) · [tecnick.json](evidence/local_sources.md#s-743a7fef3c41)。

<a name="e20"></a>

## E20 Q10–Q100 扫描

**目的、原理及假设。** 检验高置信度是否总值得校正。

**条件、控制和对照。** BSDS500 val 100，同三个基座权重，纯 JPEG/混合各档。

**实测、解释及适用范围。** 混合 Q25 +0.225，Q80 −0.065、Q90 −0.032 dB。

**证据。** [evaluate_jpeg_quality_sweep.py](evidence/local_sources.md#s-a677e672c793) · [configuration.json](evidence/local_sources.md#s-e88761f3eeb7) · [jpeg_quality_summary.csv](evidence/local_sources.md#s-8c3fabac8322)。

<a name="e21"></a>

## E21 四类规则校正

**目的、原理及假设。** 用可解释规则定位压缩伪影。

**条件、控制和对照。** 100 张整图，同冻结 B1，各规则及组合。

**实测、解释及适用范围。** 混合 Q25 四规则 HR +0.058 dB，对照 CNN +0.225 dB。

**证据。** [jpeg_artifact_rules.py](evidence/local_sources.md#s-90b5c26a9d6d) · [README.md](evidence/local_sources.md#s-d8b0d7ee4baf) · [summary.csv](evidence/local_sources.md#s-fd769c02b92a)。

<a name="e22"></a>

## E22 规则再接 CNN 及同预算微调

**目的、原理及假设。** 规则能否留下更容易学习的残差。

**条件、控制和对照。** 100 张整图，原始评分路由固定，规则后微调与直接微调。

**实测、解释及适用范围。** 混合 Q25 串联有小幅增益，Q80 退步，规则后微调未修复。

**证据。** [evaluate_jpeg_rules_cnn.py](evidence/local_sources.md#s-d5a4df82ad62) · [train_jpeg_rules_residual.py](evidence/local_sources.md#s-d2b2a627f6c0) · [summary.csv](evidence/local_sources.md#s-439e85e9a90e) · [README.md](evidence/local_sources.md#s-0a81f3a805f3)。

<a name="e23"></a>

## E23 真实亮度 DQT 条件

**目的、原理及假设。** 让网络区分频率量化步长。

**条件、控制和对照。** 三种子 1,200 步，与零条件等参，BSDS500 val 100。

**实测、解释及适用范围。** 纯 JPEG Q25 HR +0.077 dB，混合 Q50 HR −0.028 dB。

**证据。** [train_jpeg_quant_table.py](evidence/local_sources.md#s-00253de32f9d) · [configuration.json](evidence/local_sources.md#s-567991210d05) · [summary.csv](evidence/local_sources.md#s-abf4d32f8171)。

<a name="e24"></a>

## E24 DCT v1 与 v2 直接逆向

**目的、原理及假设。** 量化整数能否统计估计量化前频率。

**条件、控制和对照。** 浮点平局修复后重训，两种损失对直接反量化，100 BSDS500 图。

**实测、解释及适用范围。** v1 中止；v2 普通频率 MSE 解码端 +0.263 dB，归一化组 −0.197 dB。

**证据。** [STATUS.md](evidence/local_sources.md#s-f4432f80489e) · [coefficients.py](evidence/local_sources.md#s-193fb0ef3e14) · [config.json](evidence/local_sources.md#s-935fb7efdd20) · [summary.csv](evidence/local_sources.md#s-db2946e8111a)。

<a name="e25"></a>

## E25 DCT A 单路接入 ESPCN

**目的、原理及假设。** 频域收益能否传达最终 HR。

**条件、控制和对照。** BSDS500 val 100，Q25，直接反量化和原像素路，同 B1。

**实测、解释及适用范围。** 相对裸 B1 正增益，对像素单路落后。

**证据。** [compare.py](evidence/local_sources.md#s-26719aade7fb) · [configuration.json](evidence/local_sources.md#s-d869369de64e) · [summary.csv](evidence/local_sources.md#s-340b6d085d7f)。

<a name="e26"></a>

## E26 固定并行加权与比例细扫

**目的、原理及假设。** 检验频率路的边际互补。

**条件、控制和对照。** DIV2K 校准、BSDS500 100 整图，比较单支路和不同 α。

**实测、解释及适用范围。** 80:20 两条件平均 +0.01196 dB，混合几乎持平。

**证据。** [fusion.py](evidence/local_sources.md#s-03bf8c3355e6) · [report.md](evidence/local_sources.md#s-80095bd50d72) · [test_summary.csv](evidence/local_sources.md#s-8c23e8ac2bff)。

<a name="e27"></a>

## E27 DCT→像素

**目的、原理及假设。** 在 DCT 输出上重学剩余像素误差。

**条件、控制和对照。** 冻结前级和 B1，对比旧串联、原像素和并行，同 100 整图。

**实测、解释及适用范围。** 对单 DCT +0.1689 dB，对原像素差区间跨零。

**证据。** [serial.py](evidence/local_sources.md#s-47850cd4edd2) · [configuration.json](evidence/local_sources.md#s-9ebb4888fe4c) · [test_summary.csv](evidence/local_sources.md#s-ba6ceeafef93)。

<a name="e28"></a>

## E28 像素→DCT 与去原始系数

**目的、原理及假设。** 学习像素校正后频率残差，检验码流旁信息。

**条件、控制和对照。** 两版分别训练和校准，三种子，同 Q25、100 验证整图。

**实测、解释及适用范围。** 有系数等权 +0.01726 dB，无原系数 +0.01351 dB，均以像素单路为基线。

**证据。** [spectral.py](evidence/local_sources.md#s-f9c71630340a) · [test_summary.csv](evidence/local_sources.md#s-b37f8a6bee28) · [configuration.json](evidence/local_sources.md#s-e4efd01ae7a1) · [test_deltas.csv](evidence/local_sources.md#s-a32adc8ffd42)。

<a name="e29"></a>

## E29 可变融合与固定均值的局部融合

**目的、原理及假设。** 空间调权能否利用真值参照揭示的互补。

**条件、控制和对照。** 固定 80:20、可变权重、固定均值直接训练和真值权重监督。

**实测、解释及适用范围。** 可变权重 −0.00490 dB；固定均值真值监督 +0.001118 dB。

**证据。** [run_gate.py](evidence/local_sources.md#s-ca6ca415216c) · [test_summary.csv](evidence/local_sources.md#s-6856c450844f) · [run.py](evidence/local_sources.md#s-5f50edbc65a8) · [test_summary.csv](evidence/local_sources.md#s-45b3a5e275fd)。

<a name="e30"></a>

## E30 JPEG 与降采样换序

**目的、原理及假设。** 分离输入失真与模型适配。

**条件、控制和对照。** DIV2K 80 图 320 裁块，同 Q、近似同 LR 失真、交叉；BSDS500 100 整图再验。

**实测、解释及适用范围。** 同 Q +2.489 dB，双三次差 +2.312；近似等失真无稳定优势。

**证据。** [data.py](evidence/local_sources.md#s-16e9eb36dfe4) · [JPEG_Order_Report.md](evidence/local_sources.md#s-161485f6c663) · [test_sr_summary.csv](evidence/local_sources.md#s-b381c9886806) · [contrasts.csv](evidence/local_sources.md#s-38580a26e839)。

<a name="e31"></a>

## E31 新顺序前端恢复和初始化

**目的、原理及假设。** 比较旧权重迁移、短程随机初始化与长程训练。

**条件、控制和对照。** DIV2K 64/20/80，固定匹配 B，500/3,000/15,360 更新步按组。

**实测、解释及适用范围。** 最佳迁移并行 +0.063 dB 伴 SSIM 下降；长程 DCT 仍落后裸 B1。

**证据。** [RESULTS.md](evidence/local_sources.md#s-dbc9cfa320c8) · [README.md](evidence/local_sources.md#s-3d7dfc864592) · [train_long.py](evidence/local_sources.md#s-79d4bafb5e45) · [test_summary.csv](evidence/local_sources.md#s-6fa1d7d38ad2)。

<a name="e32"></a>

## E32 原尺寸块内、去块与跨块恢复

**目的、原理及假设。** 将块内细节和块缝一致性分开学习。

**条件、控制和对照。** 已知 Q 和原生 JPEG，DIV2K 与 Vimeo-90K 训练；40 张 DIV2K 留出，B1 后缩回原尺寸。

**实测、解释及适用范围。** Q25 +0.726、Q85 −0.117 dB；与 ×2 对 HR 评测不同。

**证据。** [restore.py](https://github.com/any1026/ESPCNx2/blob/901307f94c939c78f6dcc700b8b87c43da2d5185/experiments/jpeg_block_cross_block/restore.py) · [train_cross.py](https://github.com/any1026/ESPCNx2/blob/901307f94c939c78f6dcc700b8b87c43da2d5185/experiments/jpeg_block_cross_block/train_cross.py) · [README.md](https://github.com/any1026/ESPCNx2/blob/901307f94c939c78f6dcc700b8b87c43da2d5185/experiments/jpeg_block_cross_block/README.md) · [by_quality.csv](https://github.com/any1026/ESPCNx2/blob/901307f94c939c78f6dcc700b8b87c43da2d5185/experiments/jpeg_block_cross_block/results/by_quality.csv)。

## 结果解读和技术影响

同一个分支既可能有有效条件，也可能暴露新失败。第 6 章说明各对照如何促成下一步设计，第 8 章列出主要量化结果和同口径限制。 [方案演进](06_method_evolution.md) · [结果分析](08_results_and_analysis.md)
