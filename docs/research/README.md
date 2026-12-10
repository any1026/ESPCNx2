# ESPCN ×2 DIP 课程设计研究档案

本档案记录如何用轻量 ESPCN ×2 恢复混合退化下的亮度图。课设主方案为 **学习 LR JPEG 残差、采用 HR 分档保护训练、按像素置信度缩放残差、冻结 B1 超分**。BSDS500 val 100 张整图的混合 Q25 盲测中，相对同一冻结 B1 为 +0.225 dB；相对同权重规则盲版 +0.195 dB，最高档跨块真边缘误差约高 5.0%。 [原始盲测](../../experiments/espcn_jpeg_correction_blind/README.md)

| 章节 | 内容 |
|---|---|
| [01 项目背景](01_project_background.md) | 选题、轻量基座、配对任务与数据 |
| [02 理论基础](02_theoretical_foundation.md) | 降采样、CNN、DCT、JPEG 失真与指标 |
| [03 技术思路](03_research_ideas.md) | 27 项假设、原理、机制与实施状态 |
| [04 演进时间线](04_research_timeline.md) | 主要日期、并行尝试和调整先后 |
| [05 实验目录](05_experiment_catalog.md) | 32 条实验记录、控制、指标和源证据 |
| [06 技术决策](06_method_evolution.md) | 为什么这样监督、冻结、保护和路由 |
| [07 最终架构](07_final_architecture.md) | 四张流程图、损失、训练和推理设置 |
| [08 结果分析](08_results_and_analysis.md) | 各口径的收益、消融、失败与代价 |
| [09 不足和后续研究](09_limitations_and_future_work.md) | 已知缺点、证据缺口与可检验方案 |
| [10 参考与证据](10_references_and_evidence.md) | 原始论文、数据、提交、源码和本地摘录 |

按研究问题查第 3 章的 H 编号，沿关联 E 编号定位第 5 章的对照、配置和结果。第 6 章解释为何调整，第 8 章给出关键数字及其口径。后续新增记录沿用同一编号，把原始结果链接到实验条目。

归档截至 2026-12-10，编整人俞浩磊。采用已有训练与评测记录，本次未重训模型。
