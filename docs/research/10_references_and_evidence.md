# 10 参考资料与证据

[研究档案首页](README.md) · [实验目录](05_experiment_catalog.md) · [证据索引](10_references_and_evidence.md)

## 外部原始资料

| 资料 | 在本项目中的用途 |
|---|---|
| [Shi 等，ESPCN，CVPR 2016](https://www.cv-foundation.org/openaccess/content_cvpr_2016/html/Shi_Real-Time_Single_Image_CVPR_2016_paper.html) | LR 卷积和子像素重排 |
| [固定 PyTorch Examples 模型源码](https://github.com/pytorch/examples/blob/6f616144dffdc9cdee82d4690c9885070ea4e2e3/super_resolution/model.py) | 本项目采用的四层 ESPCN 基座 |
| [JPEG T.81 Annex A、F](https://www.w3.org/Graphics/JPEG/itu-t81.pdf) | DCT、量化、码流与顺序 DCT 模式 |
| [DIV2K，ETH Zürich](https://data.vision.ee.ethz.ch/cvl/DIV2K/) | HR 数据与原始分区 |
| [UC Berkeley BSDS500](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html) | 官方原图及互斥分区 |
| [BSRGAN](https://openaccess.thecvf.com/content/ICCV2021/papers/Zhang_Designing_a_Practical_Degradation_Model_for_Deep_Blind_Super-Resolution_ICCV_2021_paper.pdf) · [Real-ESRGAN](https://openaccess.thecvf.com/content/ICCV2021W/AIM/papers/Wang_Real-ESRGAN_Training_Real-World_Blind_Super-Resolution_With_Pure_Synthetic_Data_ICCVW_2021_paper.pdf) | 合成退化组合与顺序 |
| [SRMD](https://openaccess.thecvf.com/content_cvpr_2018/papers/Zhang_Learning_a_Single_CVPR_2018_paper.pdf) · [DASR](https://openaccess.thecvf.com/content/CVPR2021/papers/Wang_Unsupervised_Degradation_Representation_Learning_for_Blind_Super-Resolution_CVPR_2021_paper.pdf) · [FiLM](https://cdn.aaai.org/ojs/11671/11671-13-15199-1-2-20201228.pdf) | 退化表征、条件 SR 与仿射调制 |
| [Fourier Space Losses](https://openaccess.thecvf.com/content/ICCV2021/html/Fuoli_Fourier_Space_Losses_for_Efficient_Perceptual_Image_Super-Resolution_ICCV_2021_paper.html) · [Focal Frequency Loss](https://openaccess.thecvf.com/content/ICCV2021/html/Jiang_Focal_Frequency_Loss_for_Image_Reconstruction_and_Synthesis_ICCV_2021_paper.html) | 频谱误差、幅度/相位与频率权重 |

[仓库开题索引](../../experiments/setup/references.md) 另列分项恢复及相关频域工作。

## 原始 Git 证据

| 固定快照 | 对应内容 |
|---|---|
| [43b5c9b](https://github.com/any1026/ESPCNx2/commit/43b5c9bc62ca77e2c7a9d1763f312dbd1fc32750) · [3efdbf5](https://github.com/any1026/ESPCNx2/commit/3efdbf55406d224a9ca8956deea1993095e0bae2) · [3e2d264](https://github.com/any1026/ESPCNx2/commit/3e2d26433b081385e805f3d9c309a55d47100527) | 短跑、退化数据与条件模块 |
| [b351f64](https://github.com/any1026/ESPCNx2/commit/b351f6431dfd5e15e21c56e74439f7e9b16698bf) · [实验材料入口](../../experiments/README.md) | 分项恢复、空间条件、网格、量化和傅里叶 |
| [9956705](https://github.com/any1026/ESPCNx2/commit/9956705cc6aa210ae41e313df36a4fc23527452c) · [a14c24f](https://github.com/any1026/ESPCNx2/commit/a14c24f99620e8846d9a8674f0cbde9de40bd329) | 正式 B0–B3 与规则接缝前处理 |
| [87fa3b0](https://github.com/any1026/ESPCNx2/commit/87fa3b02d6b6a4e776ac2bed7f55189b130b0fd4) · [858589f](https://github.com/any1026/ESPCNx2/commit/858589fbac4b2a17f1fb2bc6ea674360f34f8c82) · [cc84fa1](https://github.com/any1026/ESPCNx2/commit/cc84fa1cf4ed0b03059717c38fed09440024f5b2) | 原盲测、独立重建、B2/B3 重训。研究档案以最后一个快照作父版本 |
| [901307f](https://github.com/any1026/ESPCNx2/commit/901307f94c939c78f6dcc700b8b87c43da2d5185) | 原尺寸块内、去块和跨块恢复 |

## 本地前期资料

本地底稿为《DIP课设_完整技术研究复盘》。前期另有《Multinex论文分析与改进方案》《ESPCNx2_项目交接》《ESPCNx2_JPEG校正优化复盘》、开题论文索引和四人启动包。历史讨论用于核查研究动机，实测以代码、配置与结果为准。

本地 DCT、压缩顺序、规则、DQT、结构筛选与局部护边等原实验文件尚未在本次盘点的远程分支找到等价提交。[本地证据和指标摘录](evidence/local_sources.md) 保留原相对路径、文件 SHA-256 和关键机器结果片段，原始复算仍依赖工作区材料。远程独立重建提供自带配置、逐图结果和权重的入口。后续补齐这些实验的公开复现时，应保留原始协议、明确权重身份，并用永久提交链接替换定位信息。
