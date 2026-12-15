# 压缩照片放大两倍，怎样保住轮廓？

这是 2026 年 12 月 13 日的独立探索包。问题来自对同一块区域先提出两种修法再判断的讨论，新增代码和实验由 AI 辅助实现与运行。课程要求学生独立完成的部分应按老师要求自行实现、复核与说明。

## 从这里看

先打开《摄影师-全图对照.html》，选择“修复前后”、“对照高清原图”和“单路与双候选”。网页离线运行，图像以 PNG 原样嵌入。衣领、三脚架两个按钮放大到之前的观察位置。输入是缩小并压缩过的整图，本次没有把此前的局部图拼回去。详细比较在《ESPCN-双候选实测与同类对比.pdf》。

直接讲给同学时，可以说“低清照片里有两种线。一种是三脚架，另一种是压缩留下的方格。我们希望放大时保住第一种，减轻第二种。如果一个位置有两种可能的画法，让模型自己判断会不会更好？” 

## 复现一张图

在 DIP_Story 目录执行。测试环境为 Windows，Python 3.13.1，torch 2.12.0+cu126，Pillow 12.0.0，numpy 2.3.4，scikit-image 0.26.0。推理时无需联网、训练数据或高清原图。可在安装了这些库的 Python 环境运行，若没有 CUDA 则自动使用 CPU。不同软硬件的舍入可能略有差别。PDF 生成脚本另用 Windows 微软雅黑和 reportlab 5.0.0。

```powershell
python -B predict.py camera/input.png --out demo
python -B predict.py camera/input.png --base standard --out demo_standard
```

也可以把 camera/input.png 换成自己的小图。请使用新输出目录，程序会拒绝覆盖已有同名输出。这里只处理亮度，彩色输入会生成灰度结果。较大的图像需要更多显存。照片本身有压缩或裁切时，没有高清答案，不能凭输出自行报 PSNR。

| 对外讲法 | 默认自适应主干 | 普通主干对照 |
| --- | --- | --- |
| 直接放大 | adaptive_direct/plain.png，原 B3 | camera/plain.png，原 B1 |
| 团队版 | strong/camera/team.png，原 B3C | camera/team.png，原 B1C |
| 单路修正 | strong/camera/one.png | camera/one.png |
| 双候选融合 | strong/camera/blend.png | camera/blend.png |
| 两种候选或原样，硬选 | 未重复该路线 | camera/select.png |

主干根据输入预测模糊、压缩条件，前端的校正器用整图的 JPEG 周期置信度控制幅度。训练只更新新增的末端模块。新增的打分器为每个低分辨率位置产生三个权重。两个权重乘各自的四通道修正后加入原始四个值，第三个权重对应不改，再重排成 2 × 2。训练时按真值与局部导数的关系鼓励两路分工，推理没有真值输入。两个候选不保证分别向左右平移，也不能凭候选数量断定已恢复丢失的信息。

## 数据在哪里

- strong/summary.csv、strong/per_image.csv、strong/blend_vs_one.csv 是自适应主干的主结果。adaptive_direct/summary.csv 另含直接放大基准。重压缩下主种子增益为单路 +0.05040 dB，双候选 +0.04151 dB。两种分支在各自的主干上分别训练，权重不可互换。轻压缩增益不稳定，干净图这批输出相同。
- contours/ 记录自然照片孤立阶跃的探索性定位，geometry/ 记录合成直边和细线。带 adaptive 前缀的表来自自适应主干。几何表的 blend_single 为联合试验的单路对照。强边跳变误差和轮廓位置误差是两种测量。
- evaluation/summary.csv 是普通主干。select 是分阶段训练的硬选，direct 为该阶段单路对照。one、blend 是第二轮联合试验。uniform 为两种修法与原样各占三分之一，blend_hard 为对同一融合模型分数取最大项。oracle 和 oracle_blend 使用高清答案事后逐块挑选，仅用于诊断。external/ 使用本机 9 张照片交叉核对普通主干，其中部分材料在历史项目出现过。
- 所有无后缀结果取训练种子 100，重压缩再用 101、102 核对。80 张原图等权。最终整图为 8 位亮度，四边各去 2 像素。PSNR 和 SSIM 越高越好，edge64 和 weak_rate 越低越好。edge64 是真实 JPEG 块界上原图绝对跳变 ≥64 的有符号差分误差，weak_rate 是原图跳变 <8 而输出 ≥16 的比率，文件中是小数。CI 针对图像配对差异，不能衡量跨训练种子不确定度。
- evaluation/latency_all.csv 和 adaptive_direct/timing.csv 给出本机前向耗时。100 次交错测量，直接放大自适应版单独计时。evaluation/latency.csv 是更早的普通主干单独测试。
- assets/kodak.csv 是组员原版校正器在 Kodak 24 张图中心区域上的跨主干试验。这里只复算逐图记录。不能用这张表声称双候选迁移到外部主干，也不能把其增量加到 DIV2K 上。

## 复核与重训

仅需包内结果和 NumPy 即可核对两套逐图表。下列统计脚本会重新生成各自的 analysis 文件。另两项几何复测用包内权重和合成场景，不需要 DIV2K。

```powershell
python -B analyse.py
python -B verify_adaptive.py
python -B geometry_test.py
python -B geometry_plus.py
```

完整重训和复评依赖本机原项目数据，不包含在本压缩包中。将 DIP_ROOT 环境变量指向含 work 目录的项目根。程序从 work/espcn_condition_branches_20261201 下读取 pilot_cache 的 train.npy、dev.npy 和 train/dev/test 三份 JSON，及 heldout_sources/DIV2K_valid_HR 中 0821 至 0900 的 80 张 PNG。脚本检查数据清单、哈希及训练与评估图像分组。训练缓存来自 0001 至 0064，开发为 0801 至 0820。沿用已使用过的验证图，仅作探索。

要从头重训，另建空白实验目录，复制所有 Python 脚本、assets 及 strong/assets，保留相对层级。不要复制已有 runs 或结果缓存。若只想复评已训练权重，将两套 runs 也复制进去。从解压目录直接运行评估可能会读取 by_image 缓存。全量重训依次执行以下命令。

```powershell
python -B train.py
python -B blend.py
python -B evaluate.py
python -B strong.py train
python -B strong.py evaluate
python -B direct_check.py
python -B contour_check.py
python -B bench.py
```

普通主干硬选用 48 张原图训练生成器 1,500 步、16 张训练打分器 750 步，阈值按 20 张开发图裁块选定。第二轮改用全 64 张的 4,096 对样本，同时训练两种修法与权重，单路与双候选均为批量 16、2,250 步。双候选额外采用方向辅助约束。两轮之间损失和训练方式都改变了，不宜把全部差异归因于软权重。自适应主干在看到普通主干结果后追加，没有根据 80 张图重新调参。

## 来源

- [团队仓库与冻结快照](https://github.com/any1026/ESPCNx2/tree/999fd7cc8f0677774f42b1f40ee67845bd8eebdb)
- [普通主干与校正器](https://github.com/any1026/ESPCNx2/tree/999fd7cc8f0677774f42b1f40ee67845bd8eebdb/experiments/espcn_jpeg_correction_reconstruction_20261203)
- [自适应主干与配套前端](https://github.com/any1026/ESPCNx2/tree/999fd7cc8f0677774f42b1f40ee67845bd8eebdb/experiments/espcn_jpeg_correction_reconstruction_20261203/b2_b3_retrain_20261204)
- [跨主干原始记录](https://github.com/any1026/ESPCNx2/tree/999fd7cc8f0677774f42b1f40ee67845bd8eebdb/experiments/espcn_jpeg_plugin_transfer_20261210)
- 原有网络代码随附 PyTorch Examples 许可，见 strong/assets。论文作者与原文链接见报告第 5 页。
