# FourSR 数据准备

使用 [DIV2K 官方站点](https://data.vision.ee.ethz.ch/cvl/DIV2K/) 的训练和验证高清原图。程序自行生成低清输入，无需下载预降采样图像。传入的 `div` 指向下列两个目录的上级。

| 相对路径 | 用途 |
| --- | --- |
| `DIV2K_train_HR/0001.png` 至 `0800.png` | 训练 800 张 |
| `DIV2K_valid_HR/0801.png` 至 `0820.png` | 开发 20 张 |
| `DIV2K_valid_HR/0821.png` 至 `0900.png` | 复评 80 张，沿用已使用的验证图片 |

## 可选的 Vimeo-90K

只跑 DIV2K 时传入 `vimeo=None`。加入视频画面时，从 [MIT TOFlow 项目页](http://toflow.csail.mit.edu/) 选择 Septuplet 的原始训练和测试集，或 Triplet 的完整训练和测试集。每段只取一张中间帧，仍是单图超分辨率。传入的 `vimeo` 指向清单和 `sequences` 所在目录。

| 版本 | 训练及测试清单 | 帧路径示例 |
| --- | --- | --- |
| 七帧版，优先 | `sep_trainlist.txt`、`sep_testlist.txt` | `sequences/00001/0001/im4.png` |
| 三帧版 | `tri_trainlist.txt`、`tri_testlist.txt` | `sequences/00001/0001/im2.png` |

清单每行写一段视频的相对编号，如 `00001/0001`。训练、测试先按编号去重并核对交集，有重叠即停止。训练序列按相对编号 UTF-8 字节的 SHA-256 摘要升序固定取 800 段，接在 DIV2K 之后。冒烟检查只需各前 4 张及完整清单。测试使用同版官方测试清单，按同一规则排序。两版不能混用。请记录实际使用的版本和清单，同一序列不重叠不能保证不同片段来自不同原视频。

## 拆分与退化

- `train_paths(div, vimeo, smoke=False)` 和 `test_paths(div, vimeo, split="dev", limit=0)` 返回路径列表。评测的 `dev`、`test`、`vimeo` 依次对应 DIV2K 开发集、DIV2K 复评集、Vimeo 官方测试帧。`limit=0` 表示全部。
- `patches(path, n, seed)` 从原图随机取 n 个 128×128 块，每个块先模糊再缩至 64×64 并压缩。Q25 和随机 Q45–85 交替出现，奇数时两类相差一块。返回对齐的低清与高清亮度张量和质量列表。两张量均为 CPU uint8，形状依次为 n×1×64×64 和 n×1×128×128。
- `full(path, group)` 将原图右侧及底部的奇数余边裁掉，返回低清输入、高清参考和质量值。张量为 CPU float32，1×1×高×宽，亮度范围 0 到 1。所有缩小均用 RGB 双三次插值，模糊使用 0.4 至 1.2 的高斯半径，压缩使用 Pillow JPEG 4:2:0，解码后取亮度。
- `clean` 仅缩小，`blur` 先模糊再缩小，二者返回质量值 0。`jpeg25` 仅缩小后做 Q25 压缩。`q15`、`q25`、`q45`、`q65`、`q80`、`q85` 在模糊和缩小后使用固定质量，`mixed` 则随机取 Q45–85。整图退化按源图编号固定随机数，便于逐图配对。
