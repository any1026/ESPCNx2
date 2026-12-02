# ESPCN ×2 · 01C 条件模块交付

后续 JPEG 接缝前处理的五组对照、完整验证结果及使用建议见 [前处理 README](prefilter/README.md)。

本次交付包含 `ConditionBlock`、接入 A 基座的 `forward_espcn`、B2/B3 配置，以及 CPU 冒烟脚本和 [实测记录](01c_smoke.json)。测试覆盖随机张量和 A/B 两人的启动材料。

## B2/B3 接口及参数

| 部位 | 接收 | 处理 | 参数 |
|---|---|---|---:|
| 退化预测头 | A 的第二层卷积经 ReLU 后的 `N×64×H×W` | 全局均值池化，`64 → 16 → 2`，输出 `[blur, jpeg]` logits 和概率 | 1,074 |
| 通道仿射 | A 的第三层卷积经 ReLU 后的 `N×32×H×W` 和两维条件 | `2 → 16 → 64`，输出 32 个 `γ` 和 32 个 `β`，按 `(1 + γ) × feature3 + β` 调制 | 1,136 |
| 合计 | B2 和 B3 共用同一模块结构 | 仿射末层权重和偏置置零，调制后的特征继续送 `conv4` 和 `PixelShuffle(2)` | **2,210** |

A 的基座是 58,212 个参数，B2、B3 各 60,422 个参数。两组共用 `L1 + 0.05 × BCEWithLogits`，BCE 的真实目标按 `[blur, jpeg]` 提供，`float32`、`N×2`。B2 用 `(0.5, 0.5)` 调制，B3 用当前输入图的预测概率，送入调制器前停止梯度。两组的预测头都由 BCE 监督，推理只需要 LR。

## 从本目录运行

```shell
python -B run_smoke.py
python -B run_smoke.py --baseline-model <A的model.py路径> --samples <B的B_first_round_samples.zip路径> --output 01c_smoke_local.json
```

第一条只需 PyTorch。第二条还需 Pillow 和 NumPy。A 的可信源码和 B 的 ZIP 可分别从下列固定提交取出，直接传 ZIP 即可。

- A 提供 `A_基座与训练/上游/model.py` 和 `A_基座与训练/A_首轮登记与交接.md`。已核对真实特征接口是卷积 **之后** 的 ReLU 输出。 [A 的固定提交](https://github.com/any1026/ESPCNx2/tree/f44d98f33283ab313835466c5d96058faa85fc50)
- B 提供 `data/B_first_round_samples.zip`。已读取 `samples.csv` 的 8 个样本，标签是 `blur,jpeg` 两列。 [B 的固定提交](https://github.com/any1026/ESPCNx2/tree/3efdbf55406d224a9ca8956deea1993095e0bae2)

固定种子 100。随机张量检查了两组的相同参数结构、零初始化、BCE 的梯度、开启调制后两种条件是否产生差异、重建梯度的隔离与 `state_dict` 重载。A/B 启动样例实测将 `8×1×48×48` 恢复为 `8×1×96×96`。两组初始输出与原基座逐元素一致，重建和辅助损失可共同反传。JSON 记录了输入文件 SHA256 与环境。

## 给 A 和 D 的交接

**A 接训练。** 使用 `variants.json` 选模式，先把独立实验配置中的 `ConditionBlock` 注册为训练模型的子模块，确保进入优化器和模型断点。已有 `Net(2)` 时，可以通过 `forward_espcn(backbone, block, lr, mode)` 获得 `sr` 及 `auxiliary`。辅助训练读 `auxiliary.logits`，预测诊断读 `auxiliary.probabilities`，实际调制条件读 `auxiliary.condition`。

**D 核对照。** 检查 B2/B3 的总参数、标签顺序、BCE 系数及停止梯度设置。实测 JSON 给出一致的初始 SR、两项损失和 B3 的梯度验证。此次未进入联合训练入口或正式短流。联合冒烟还需将 A 的训练入口、B 的实际读取器和 D 的评测脚本接到一起，再验证完整训练断点与评测链路。
