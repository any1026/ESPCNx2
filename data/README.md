# B 分支 · ESPCN ×2 数据与退化

用 DIV2K 训练集原图 `0001.png` 复现用于联调的海星样例。原图可从 [DIV2K 官方训练集 HR 下载页](https://data.vision.ee.ethz.ch/cvl/DIV2K/#data) 或 [单图镜像](https://huggingface.co/datasets/mAiello00/DIV2K/resolve/main/DIV2K_train_HR/0001.png) 获取。

在仓库根目录运行，`--output` 指向一个新目录。

```shell
python -m pip install Pillow==12.2.0
python data/generate_degradation_samples.py --source path/to/0001.png --output local_samples
```

脚本从原图截取 `128×128` 的区域，按配方先施加高斯模糊，再双三次缩小到 `64×64`。需要 JPEG 时，在缩小后的 RGB 图上压缩并解码。最后裁出对齐的 `96×96` HR 和 `48×48` LR，保存为 PNG。样例的模糊强度固定为 `σ=1.2`，JPEG 质量固定为 `Q=45`。

| 样本 | 文件 | `[has_blur, has_jpeg]` |
|---|---|---|
| 仅缩小 | `lr_clean.png` | `[0, 0]` |
| 仅模糊 | `lr_blur.png` | `[1, 0]` |
| 仅 JPEG | `lr_jpeg.png` | `[0, 1]` |
| 模糊与 JPEG | `lr_blur_jpeg.png` | `[1, 1]` |

四张小图共用 `hr.png`。标签中的 `1` 表示生成时执行了该操作，`0` 表示跳过。对接 ESPCN 时统一用 Pillow 取 YCbCr 的 Y 通道，转为 `float32`、除以 255 并添上通道维。样本的 LR 为 `[1, 48, 48]`、HR 为 `[1, 96, 96]`。标签传给二元交叉熵时保持两个分量及上述顺序，类型为 `float32`。

[样例清单](examples/starfish_manifest.json) 记录原图校验值、裁剪坐标和用到的退化参数。[正式实验分区](div2k_splits.json) 使用闭区间，同一原图的所有派生样本继承其分区。开发集用于选权重，封存集用于最终评测。生成的样例图片保存在本地或课设组的数据目录中。
