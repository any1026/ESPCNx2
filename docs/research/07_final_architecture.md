# 07 最终技术架构

[研究档案首页](README.md) · [实验目录](05_experiment_catalog.md) · [证据索引](10_references_and_evidence.md)

本章描述课设原版 BSDS500 盲测链路。公开独立重建采用不同的输入缩放、第三层卷积、训练损失和权重，复跑时使用其自己配套的配置。 [原版报告](../../experiments/espcn_jpeg_correction_blind/README.md) · [独立重建代码与权重](../../experiments/espcn_jpeg_correction_reconstruction_20261203/README.md)

## 网络架构

```mermaid
flowchart LR
    X["解码 LR-Y，H×W"] --> R["四层校正 CNN：1→24→24→24→1"]
    X --> C["横纵 8 像素周期置信度取最大"]
    X --> A["残差相加并夹紧"]
    R --> A
    C --> A
    A --> B["冻结 B1：1→64→64→32→4"]
    B --> P["PixelShuffle ×2"]
    P --> Y["SR-Y，2H×2W"]
```

校正器使用 3×3 核，第三层 dilation=2，使用保持输出尺寸的 padding。前三层用 LeakyReLU(0.1)，输入减 0.5，输出层初始化为零。B1 的卷积核为 5、3、3、3，前三层 ReLU。参数量 10,873 + 58,212 = **69,085**。输入 Y 归一到 [0,1]。冻结 B1 权重，分档续训仍经 B1 向校正器传递梯度。 [校正器与试验来源](05_experiment_catalog.md#e13) · [分档保护源码及配置](05_experiment_catalog.md#e14)

## 数据生成

```mermaid
flowchart LR
    H["128×128 HR 上下文"] --> T["截取 96×96 HR-Y"]
    H --> G["可选高斯模糊"]
    G --> D["双三次缩至 64×64"]
    D --> L["取配对 48×48 压缩前 LR-Y"]
    D --> J["JPEG 编码并解码"]
    J --> X["按对应坐标取 48×48 输入 LR-Y"]
    X --> R["监督残差：压缩前减压缩后"]
    L --> R
```

均衡 B1 每步使用四类 × 4 个上下文，共 16 对。校正分支使用含 JPEG 的两类视图。混合组的压缩前参考保留模糊。模拟偏移实验在编解码后裁块并记录相位。 [数据与实验划分](01_project_background.md)

## 训练和边缘保护

```mermaid
flowchart TD
    I["压缩后 LR-Y"] --> R["校正器预测残差"]
    I --> B["同一冻结 B1 的直接输出"]
    T["压缩前 LR-Y"] --> L["残差 L1 + 0.25 × LR 梯度 L1"]
    R --> L
    R --> A["残差加回 LR，夹紧，再经冻结 B1"]
    I --> A
    Y["HR 真值与已知相位"] --> P["按档惩罚新增 HR 边缘梯度误差"]
    B --> P
    A --> P
    L --> U["更新校正器"]
    P --> U
```

以 $r^*=t-x$ 作为目标。边缘保护阶段采用

$$
\mathcal L = \|R(x)-r^*\|_1 + 0.25\,\mathcal L_{\nabla,\mathrm{LR}}
+ 0.02\,\frac{\sum_{p\in S} w(p)\,[e_{\mathrm{corr}}(p)-e_{\mathrm{B1}}(p)]_+}{\sum_{p\in S} w(p)} .
$$

$e$ 为预测与 HR 真值梯度的绝对差。$S$ 是由相位和真值梯度定位的真实跨块邻接对。对 16–31、32–63、≥64 灰度级三档，使用 0.55、1.0、2.2，按批内有效权重和归一。分档续训 1,000 步，初始学习率 0.0002，种子 100、101、102。 [E14 配置及结果](05_experiment_catalog.md#e14)

## 盲推理

```mermaid
flowchart TD
    X["读取解码 Y 像素"] --> C["求横纵 JPEG 网格置信度 c"]
    C --> D{"c 为 0？"}
    D -->|是| B["直接进入冻结 B1"]
    D -->|否| R["加 c 倍预测残差并夹紧"]
    R --> B
    B --> H["输出两倍尺寸亮度"]
```

纯像素协议隐藏 JPEG 标记、量化表和真实相位。评测时真实相位可用于选取接缝指标位置。输入置信度是周期证据，弱信号只作部分校正。公开独立重建提供对应的 Corrector、pixel_confidence、apply_correction 和整图评估入口。 [原盲测设置](../../experiments/espcn_jpeg_correction_blind/evaluation.json) · [独立重建实现](../../experiments/espcn_jpeg_correction_reconstruction_20261203/code/correction.py) · [评测源码](../../experiments/espcn_jpeg_correction_reconstruction_20261203/code/evaluate_whole.py)
