# B 分支 · ESPCN ×2 数据与退化

## 先看这里 · 宇航员和火箭的首轮联调

A、C、D 做首轮联调时，使用 [B_first_round_samples.zip](B_first_round_samples.zip)。解压后按 `samples.csv` 的相对路径读图。包中有 **2 张 HR 参考图、8 张 LR 图、4 个 JPEG 码流**，共 8 对，全部标为 `split=startup`。

| 原图 ID | 图像 | 机构 |
|---|---|---|
| `photo01` | [宇航员 Eileen Collins](https://scikit-image.org/docs/0.24.x/api/skimage.data.html#skimage.data.astronaut) | NASA |
| `photo02` | [Falcon 9 火箭](https://scikit-image.org/docs/0.24.x/api/skimage.data.html#skimage.data.rocket) | SpaceX |

两张原图取自 scikit-image v0.24.0，可下载 [astronaut.png](https://raw.githubusercontent.com/scikit-image/scikit-image/v0.24.0/skimage/data/astronaut.png) 和 [rocket.jpg](https://raw.githubusercontent.com/scikit-image/scikit-image/v0.24.0/skimage/data/rocket.jpg)。若要重生成，把两张原图放在解压后 `make_samples.py` 旁的 `原图/`，再运行 `python -B make_samples.py`。

同一 `source_id` 的四行共用一张 `96×96` HR，每行各有一张 `48×48` LR，用 `sample_id` 区分。模型输入按 Y 通道 `float32`、数值范围 `[0,1]` 组装成 `N×1×H×W`。标签列的顺序固定为 `blur,jpeg`，四类 `clean,blur,jpeg,mixed` 分别对应 `[0,0]`、`[1,0]`、`[0,1]`、`[1,1]`。对 `rocket.jpg`，JPEG 位记录本轮是否再压缩。

[对比图](B_first_round_preview.png) · [核验记录](B_first_round_verification.json)。重新生成的 16 个文件与启动包逐字节一致。4 个 JPEG 解码后取中心 `48×48`，均与对应 LR PNG 逐像素一致。A 的两对干净输入和 D 的三张评测输入也已核对。

## 海星 · 早期单图复现

海星使用 DIV2K 训练集 `0001.png`，保留为独立的退化配方示例。海星的 `[has_blur, has_jpeg]` 与首轮 CSV 的 `[blur, jpeg]` 顺序相同，海星的 `blur_jpeg` 对应首轮的 `mixed`。首轮联调固定用上面的 8 对图。正式 B1 训练按 [DIV2K 分区](div2k_splits.json) 读取数据。

海星原图可从 [DIV2K 官方训练集 HR 下载页](https://data.vision.ee.ethz.ch/cvl/DIV2K/#data) 或 [单图镜像](https://huggingface.co/datasets/mAiello00/DIV2K/resolve/main/DIV2K_train_HR/0001.png) 获取。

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

[样例清单](examples/starfish_manifest.json) 记录原图校验值、裁剪坐标和用到的退化参数。[正式实验分区](div2k_splits.json) 使用闭区间，同一原图的所有派生样本继承其分区。开发集用于选权重，封存集用于最终评测。生成的海星样例图片保存在本地或课设组的数据目录中。
