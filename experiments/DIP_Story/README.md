# 压缩校正与双候选 · 本机探索和复核包

先看同层《ESPCN-研究主线与消融讨论稿.pdf》和《讲解提纲.md》。在浏览器里打开《摄影师-从输入到高清原图.html》可离线比较同一张照片。网页内的 10 张图均来自已保存的输入、参考与推理 PNG，切换视野只改变显示比例。

## 数据来源和适用范围

- [小组仓库快照](https://github.com/any1026/ESPCNx2/tree/999fd7cc8f0677774f42b1f40ee67845bd8eebdb) 记录了主干和校正器。[DCT 频域探索和融合](https://github.com/any1026/ESPCNx2/blob/999fd7cc8f0677774f42b1f40ee67845bd8eebdb/docs/research/06_method_evolution.md#L35-L59) 使用早期归档，未复跑频域训练。[外部模型迁移](https://github.com/any1026/ESPCNx2/tree/999fd7cc8f0677774f42b1f40ee67845bd8eebdb/experiments/espcn_jpeg_plugin_transfer_20261210) 只验证了原版前端。
- 本包是独立的 AI 辅助学习和复核材料。课程要求小组本人完成正式程序、思路与实验。新增脚本、探索结果与口头讲解建议和原仓库成果分列。
- EdgeStudy_1213 是上一轮探索包的内容。其旧报告和网页还包括普通主干，阅读时以顶层的本轮讲解名为准。旧目录下的 assets/kodak.csv、adaptive_direct/per_image.csv、strong/per_image.csv 对应迁移、A、B/C/原版 D。
- 本轮训练使用 0001 至 0064 的 64 张训练图产生的 4096 对小块，0801 至 0820 为开发图。评测重复使用 DIV2K 0821 至 0900。三次初始化分别为 100、101、102。重压缩三次，轻压缩和干净组只测主种子 100。按图配对，重抽 10000 次得到 95% 区间。重复种子不增加原图数量。所有 PSNR 以 8 位亮度、裁去两像素边界计算。

## 无需原始数据集的复核

在 DIP_Story 目录打开终端。运行环境为 Windows、Python 3.13、NumPy 2.3.4、PyTorch 2.12.0+cu126、Pillow 12.0、scikit-image 0.26。第一条只需 NumPy。后两条读取网络代码，需要 PyTorch、NumPy 与 Pillow。没有 CUDA 时默认走 CPU，浮点舍入可能不同。

```powershell
python -B verify_results.py
python -B diagnose_selector.py --check
python -B demo.py --dest preview
```

demo.py 默认只读小图。可在 --dest 前给自己的小图路径，输出目录必须尚不存在。只处理亮度。sample.py 用 CPU 重放第 4 页的四个像素并重写 tripod.json，建议在副本中执行。新版网页由 viewer.py 用存档生成。notes.py 在 Windows 另需 reportlab 及微软雅黑字体。

## 逐图表和符号

- results/per_image.csv 为 80 图 × 29 个条件。results/paired.csv 有 48 组比较，数字后缀代表种子，无后缀是 100。team、one、blend 分别对应 B、C、原版 D。coupled、nocue、single 分别为新版带差值双候选、等参数零差值双候选、带差值单候选。mean_only 和 detail_only 在同一新版双候选权重上分别只保留平均亮度改动、只保留零和细节。uniform 把不加和两种细节各取三分之一。mean_only_old 仅保留原版 D 的块均值改动。
- results/records 是逐图缓存。results/camera.csv 和 results/camera 仅供摄影师演示，未进入 80 张图的平均。settings.json、train.log、weights、results/protocol.json 保留训练与复核依据。
- diagnostic/selector.csv 是独立追加的 80 图事后诊断。learned 为正常融合，hold 只改亮度，hard 直接采用权重最大者。带 _hr 的列在评分时使用高清参考。oracle_hr 在每个 2 × 2 位置对不加细节、两种画法取平方误差最小的输出。best_one_hr 每次只允许一种画法和不加细节逐块比较，再为整张图选择更好的那一路。它与单独训练的单候选模型不同。该表用 8 位整数误差直接计算，和原表由归一化浮点数计算的偏差小于 0.00004 dB。

## 使用本地原数据重跑

在新目录只复制顶层 Python 文件和相邻的整个 EdgeStudy_1213 目录（保留两目录的相对位置）。不要复制 results、weights 或 diagnostic。将 DIP_ROOT 设置为含 work 的项目根。脚本会读取 work/espcn_condition_branches_20261201 中的 pilot_cache 下 train.npy、dev.npy、train.json、dev.json、test.json 及 heldout_sources/DIV2K_valid_HR 中 0821 至 0900 的原始 PNG。这些原始训练与验证数据没有随包提供。若只做复评，将本包顶层的 weights 一并复制并跳过第一条。

```powershell
python -B couple.py
python -B assess.py
python -B diagnose_selector.py
```

couple.py 对已存在的权重跳过训练。assess.py 会复用逐图缓存。只在新目录重跑，防止把缓存读取误当成独立推理。verify_results.py 核对原存档，重新训练后权重和日志哈希自然会变化。有关上轮的进一步复现和第三方许可，见 EdgeStudy_1213/README.md 和 strong/assets 中的许可文件。

