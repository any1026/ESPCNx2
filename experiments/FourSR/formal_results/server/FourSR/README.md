# FourSR · JPEG 压缩图像的两倍超分辨率

本包包含四部分融合模型、配套冻结权重、64 图试训的方向分支、逐图结果、数据校验和正式实验入口。数据集原图需单独准备。先在无卡环境把数据准备好，验证通过再启动 GPU。保留同一工作目录，正式实验中断后可用原命令续跑。

## 1. 从解压到训练

适用于 Linux 单卡服务器。建议用带 CUDA 的 PyTorch 镜像、Python 3.10 以上、PyTorch 2.5 以上、Pillow 和 NumPy。本机版本为 PyTorch 2.12.0+cu126、Pillow 12.0.0、NumPy 2.3.4。不同环境可能有小量数值差异。不要在已配置的服务器上盲目重装 PyTorch。

无卡阶段，在上传 ZIP 的目录中操作。存放数据和输出的位置应能在切换到 GPU 后保留。

```bash
unzip FourSR-server.zip
cd FourSR
python -B check.py
bash server.sh prepare
```

已有数据时，先设置 `export DIV2K=/实际路径/DIV2K` 指向两个 HR 文件夹的上级，再执行 prepare。脚本检查 900 个 SHA-256，优先用本地文件或同目录原始 ZIP，补齐缺少的官方数据，保留压缩包。仅检查用 `python fetch_div2k.py --div "$DIV2K" --check-only`。若下载站不可达，可放入 DIV2K_train_HR.zip 和 DIV2K_valid_HR.zip。硬链接受限的共享盘请切换到本机数据盘。核验不通过时请先解决数据问题。

如果使用 Vimeo-90K，优先设置已有数据的路径 `export VIMEO=/实际路径/vimeo_septuplet`。没有解压目录时，以下两种方法任选一种。原始七帧版需要训练与测试两份清单，预降质测试包无法替代。

```bash
# 有本地原始 ZIP 时，按编号选择性提取中间帧
VIMEO_ZIP=/data/vimeo_septuplet.zip bash server.sh vimeo

# 无本地副本时，尝试官方 HTTPS 分段读取，若站点不支持则停止
bash server.sh vimeo
```

默认准备 800 段训练和 1000 段官方测试视频的中间帧。完整数据源和分区在 DATA.md。远程读取做过模拟验证，服务器实际网络和远端分段响应待确认。两版不能混用。自定义环境变量在新终端须重新设置。

GPU 阶段，回到 FourSR 目录。先检查设备、8 步训练、权重重载与 1 张开发图评测。出现 COMPLETE 再开始正式训练。

```bash
bash server.sh smoke
bash server.sh div --stress
```

如要直接运行 DIV2K 与 Vimeo 混合实验，可在备齐两套数据后选 `bash server.sh mix`。如要比较加入 Vimeo 训练的作用，顺序运行以下两组，保持固定的 9600 对裁块、10000 次更新、每批 16 对与相同测试清单。

```bash
bash server.sh transfer --stress
bash server.sh mix --stress
```

transfer 沿用 div 目录和已完成的训练，只把 Vimeo 测试帧作为外部评价。两者都包含复用 DIV2K 预训练及跨块权重，跨块网络原训练已经用到 Vimeo 训练序列。因此 transfer 的“仅用 DIV2K”只指方向分支的本次训练来源。仓库未提供原先 800 段的逐项 ID，本包的固定子集用清单稳定排序重取。

默认种子 100。要复验波动，在同一条训练命令后加 `--seeds 100 101 102`，已完成的种子会先校验再跳过。每 500 步保存一次优化器和模型，训练样本及批次由固定种子重建。不要把新实验写入试训的 pilot 目录。测试记录按图和条件保存，已完成的记录可续用。终端和 logs/ 下保留进度。

加 `--stress` 时另外测 Q15、Q85 和干净输入，用于检查重压缩收益和轻压缩副作用。Vimeo 默认跑 1000 个测试帧。要换成其他数量，例如 2000，请在 vimeo 准备命令后加 `--test-limit 2000`，在 mix 或 transfer 后加 `--vimeo-test 2000`，会生成独立结果目录 vimeo_2000。两处同时为 0 才表示全部测试序列。

## 2. 模型和实验口径

- 主干先用低清亮度校正器和退化条件调制的 ESPCN 预测四个子像素。另一条路在保留原网格的输入上做块内恢复、去缝、跨块修正。
- 将 32 通道主干特征、8 倍低清校正差值、(100−Q)/100、8 倍跨块差值拼成 35 通道。X 与 Y 两路各预测亮度和方向幅度，平均两路亮度估计后限幅，再把左右与上下修正加回预测并重排。没有独立的单路修正模型。
- 本轮冻结已有主干、条件模块、校正器和跨块网络，训练共享卷积与 X/Y 分支，共 4888 个可训练参数。完整网络共 85753 个参数。测试用已知 JPEG 质量、标准亮度量化表和原生网格对齐。无 JPEG 的输入令 Q=0，旁路新增分支。
- 以高清原图为目标，RGB 模糊后双三次缩小，再按 4:2:0 JPEG 编解码。评测在两倍输出上做 8 位亮度取整并裁去四周各 2 像素。不同于仓库中先放大再缩回的跨块单独实验。mixed 是每图随机 Q45–85，q25 和 q80 为两档固定压缩质量。三档同图平均为 avg3，主要看 mixed，再报告各档和 avg3。开发集只核验固定终点，不用复评集选权重。
- 正式阶段按四组各训练 10000 步。DIV2K 方案每张取 12 个上下文。混合方案 DIV2K 每张 8 个及 Vimeo 每帧 4 个，128×128 高清上下文对应 64×64 低清上下文，先计算对齐跨块提示再取 48×48 和 96×96 配对区域。本包给出的是新融合实验方案。
- 默认对主比较计算 SSIM，其余组留空。PSNR、SSIM 越高越好。edge64 是真实强边缘的亮度跳变绝对误差，weak_rate 是低反差网格处误报明显接缝的比例，两者越低越好。

|方法名|含义|
|---|---|
|direct|独立训练的普通 ESPCN 基准|
|adaptive|自适应 ESPCN 直接放大|
|base|自适应主干加原低清校正，作为新增模块的基准|
|full|质量值和跨块提示同时输入双方向模块|
|q_only|保留质量值，跨块差值通道置零并重训|
|hint|只给跨块提示，显式质量值通道置零并重训。生成提示仍用 Q|
|neither|两种额外信息均置零并重训|
|no_front|同一 full 权重，推理时绕过低清校正器|
|fixed_condition|将退化条件固定到 0.5，保留特征调制层|
|no_x / no_y|只屏蔽指定方向的细节，保留共同亮度|
|mean_only / detail_only|只保留共同亮度，或只保留 X 和 Y 细节|

## 3. 读取结果

正式输出在 runs/div 或 runs/mix 内。每个种子下的 dev、test、vimeo 分别为开发、DIV2K 复评和 Vimeo 外部评价。metrics.csv 逐图记录，summary.csv 为均值，comparisons.csv 中 delta = method − ref，lo 和 hi 为按图配对重抽 10000 次的 95% 区间。重点看 full 对 direct、base 和 q_only。均值区间跨 0 时，额外贡献还不明确。方向消融和前端开关的差值不可相加。多种子时 mean_100_101_102 先按图平均各次得分再作配对，不把同一张图的不同种子当独立观测。

本机 pilot 使用 64 张训练图、4096 对裁块、2250 步。种子 100 训练全部四组。101、102 重复 full 与 q_only，复算 direct 和 base。stress 目录为补充的 Q15、Q85 和无 JPEG 的干净输入，三档主指标不包括这些组。试训使用已反复比较过的 DIV2K 80 图，解读为探索结果。服务器正式结果需另跑。

真正输入照片时，可以运行下面的命令。请提供质量已知且亮度量化表与标准表一致的原生 JPEG。更换权重时同时匹配 --arm 和 --head。输出 RGB 图只将色度双三次放大，评价用 Y 图。

```bash
python predict.py input.jpg --q 25 --device cuda --out demo
python predict.py input.jpg --q 25 --device cuda --head runs/mix/100/full.pt --out demo_mix
```

## 4. 来源

[DIV2K 分区](https://github.com/any1026/ESPCNx2/blob/3efdbf55406d224a9ca8956deea1993095e0bae2/data/div2k_splits.json) · [正式 ESPCN](https://github.com/any1026/ESPCNx2/tree/a14c24f99620e8846d9a8674f0cbde9de40bd329) · [校正器配套训练](https://github.com/any1026/ESPCNx2/tree/cc84fa1cf4ed0b03059717c38fed09440024f5b2/experiments/espcn_jpeg_correction_reconstruction_20261203/b2_b3_retrain_20261204) · [跨块模型](https://github.com/any1026/ESPCNx2/tree/901307f94c939c78f6dcc700b8b87c43da2d5185/experiments/jpeg_block_cross_block)

随包保留上游许可与跨块代码来源。课程研究内部复核用，新增代码和试验整理使用了 AI 辅助。

