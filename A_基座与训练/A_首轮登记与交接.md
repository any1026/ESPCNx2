# ESPCN ×2 A 岗位首轮登记与交接

## 首轮登记

| 登记项 | 记录 |
|---|---|
| 岗位及姓名 | A · 基座与训练，张润申 |
| 日期与状态 | 2026-11-29，CPU 与 AutoDL CUDA 均通过 |
| 验证行为 | ×2 输出、24 步反向传播、固定小批 MSE 下降、模型与 Adam 重载，以及续跑第 25 步的一致性 |
| 输入与配置 | 启动包 `输入/` 下 `photo01`、`photo02` 的两对干净 LR/HR，种子 `100`，固定小批 `N=2`，Adam 学习率 `0.001`，MSE 损失 |
| 固定上游提交 | `6f616144dffdc9cdee82d4690c9885070ea4e2e3` |
| 上游 `model.py` SHA256 | `02edbd87555c4a99136572cc03e27a3b73ecef09127fb00c8ac2e3ac1f6c289c` |
| `run_smoke.py` SHA256 | `1abb931cace8e2b8d6e1d0f24c40a229c1296235f7d45b654699a7f5bf47e31e` |
| 交接对象与确认 | B 核对数据接口，C 核对真实特征与插入点，D 核对运行记录与断点。接收确认待组员填写。 |

两次使用同一脚本和四张相同的输入 PNG，已核对 SHA256。逐文件指纹和实际特征尺寸保存在各运行目录的 `run_context.json`。

## 实际运行命令与环境

本机 PowerShell 在 `A_基座与训练` 目录运行。

```powershell
& 'C:\Users\26672\Desktop\数图 Final Report\实验\.venv\Scripts\python.exe' -B .\run_smoke.py --device cpu --output 输出
```

AutoDL 在上传的 A 目录运行。

```bash
cd /root/autodl-tmp/espcn-base-20261129/a-first-handoff-20261129
/root/miniconda3/bin/python -B run_smoke.py --device cuda --output 输出_cuda
```

| 运行 | 环境 | 第 1 步 MSE | 第 24 步 MSE | 断点恢复 |
|---|---|---:|---:|---|
| 本机 CPU | Windows，Python 3.10.21，PyTorch 2.5.1+cu124，Pillow 12.3.0，NumPy 1.26.4 | 0.70275962 | 0.01047096 | 重载预测逐元素一致，第 25 步 MSE 差为 0 |
| AutoDL CUDA | Linux，RTX 4080 SUPER，Python 3.12.3，PyTorch 2.5.1+cu124，CUDA 12.4，Pillow 11.0.0，NumPy 2.1.3 | 0.70275986 | 0.01051582 | 重载预测逐元素一致，第 25 步 MSE 差为 0 |

两次均为 **58,212** 个参数，输入 `2×1×48×48`，输出 `2×1×96×96`。第 25 步更新后的参数通过 `rtol=1e-5`、`atol=1e-7` 的一致性检查。两份 `fixed_batch.pt` 均保存第 24 步的 `model`、`adam` 和 `step`，可用于固定小批恢复。

| 运行 | 结果 | 可加载断点 | 环境、指纹与特征 |
|---|---|---|---|
| CPU | [smoke.json](输出/smoke.json) | [fixed_batch.pt](输出/fixed_batch.pt) | [run_context.json](输出/run_context.json) |
| CUDA | [smoke.json](输出_cuda/smoke.json) | [fixed_batch.pt](输出_cuda/fixed_batch.pt) | [run_context.json](输出_cuda/run_context.json) |

## 给 B 的数据接口

- 每行用 `sample_id` 定位样本，保留 `source_id`、`split`、`group`、`blur`、`jpeg`、`hr_path`、`lr_path` 和退化参数。按同一行路径读取 LR 和 HR，同一原图的变体沿用相同数据分区。B0 用 `clean`，标签顺序为 `[blur, jpeg]`，干净样本标签为 `[0, 0]`。
- 读入的 LR 和 HR 分别为 `48×48` 与 `96×96`。按启动约定，RGB 图转为 Pillow `YCbCr` 的 Y 通道，转成 `float32` 并除以 `255`，组成 `N×1×H×W`。联合样例使用 HR `128×128` 上下文，生成 LR `64×64` 后取中心 `48×48`，HR 对应中心 `96×96`。
- B0 联合配置沿用干净双三次下采样、L1 损失、有效 batch `16`、首个种子 `100`，Adam 学习率从 `0.001` 余弦降至 `0.00001`。本页的两次实测按固定小批冒烟配置运行。

## 给 C 的真实特征接口

| 约定 | 实测形状 | 后续接入 |
|---|---|---|
| `feature2 = ReLU(conv2(...))` | `2×64×48×48` | `N×64×48×48` 送入预测头 |
| `feature3 = ReLU(conv3(feature2))` | `2×32×48×48` | `N×32×48×48` 接通道仿射，调制结果再送 `conv4` 和 `PixelShuffle(2)` |

两套环境均用实际输入与保存权重取出特征，并确认按上述位置拆开的前向与上游 `Net(2)` 输出逐元素一致。`ConditionBlock(feature2, feature3, mode)` 可按此位置接入。B2 使用 `constant`，B3 使用 `predicted`，辅助标签顺序与 B 的 `[blur, jpeg]` 一致。

## 给 D 的验收与下一步

先核对上表 JSON、可加载断点和固定提交。`smoke.json` 给出输出尺寸、首末 MSE 和第 25 步 MSE 差，`run_context.json` 给出实际环境、两层特征尺寸及输入指纹。联合评测先依据 `sample_id`、`source_id` 和尺寸核对配对，再按 D 冻结的 Y 通道、量化、四边各裁 2 像素及 PSNR-Y、SSIM-Y 口径导出逐图结果。

联合冒烟还需要 B 的配对清单与小批、C 的模块与模式配置、D 的评测脚本与配对规则。接口联通后进入正式 DIV2K 的 B0 500–1,000 步短流。当前登记的状态覆盖两张启动照片上的首轮检查。
