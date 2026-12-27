# 外部棋盘图试用

使用 [13 张原图的清单](external_trial.csv)和已有权重运行两个后端。整张图直接输入，应用 EXIF 方向。
原图保存在本地 `output/external_trial/`，可按固定版本链接重新下载。
清单记录图片 SHA-256、来源分组、规范方向 FEN 和标注方式。评测前核对清单内及相对旧 25 张图片的文件哈希重复。

| 输入来源 | 张数 | cchlink L2 全对 | 原版 ONNX 全对 | cchlink 正确格 | ONNX 正确格 |
|---|---:|---:|---:|---:|---:|
| JJ 象棋完整窗口截图 | 10 | 0 | 10 | 623/900 | 900/900 |
| 桌面实拍，画面同时出现实体棋盘与平板 | 2 | 0 | 2 | 120/180 | 180/180 |
| 单张竖拍实体棋盘 | 1 | 0 | 1 | 73/90 | 90/90 |

截图来自[固定版本的公开采集目录](https://github.com/stone-brick/play-chinese-chess/tree/ca053180f0c692633b360bf12c7efe00f2646f7d/capture)。
其中 8 张采用[上游冻结标签](https://github.com/stone-brick/play-chinese-chess/blob/ca053180f0c692633b360bf12c7efe00f2646f7d/tools/freeze_eval_set.py)，上游以自动标注和模型交叉检查生成。红方在上的标签旋转至规范方向。
另两张残局和三张实拍直接目视标注。桌面图以左侧实体棋盘为目标。
首次评分前已固定标签，首次 ONNX 得分 12/13。复查 Test_IMG1 的原图格线和四角投影后，
确认黑炮的标注横向偏了一路，修订前原图方向该行是 `1c5c1`，修订后是 `1c4c2`。
复核只修改标签，模型结果相同。实拍来源见[桌面照片](https://github.com/zhwuer/Chinese-Chess/tree/834fa02e860b7ccf83232191c4d94ad942a19229/Sources)和[竖拍样图](https://github.com/atopx/xq-vision/blob/09ecadde0c68cc2de26becc2b15524fda19cd22f/examples/test.jpg)。

原版关键点预处理用 `(height/2, width/2)` 作中心。实验候选改成 `(width/2, height/2)`。
两者在这 13 张上输出一致；旧 25 张上逐格输出也一致（21 张全对）。Demo 沿用原版。
分组结果主要反映一种截图皮肤和两组实拍环境，不能推断新游戏、新皮肤或所有拍摄角度的成功率。
外部预训练图片的完整清单未知。

在项目根目录运行以下命令可重建[逐图报告](external_trial.json)。

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_trial.py --fetch
```

评测自有照片时可使用同列格式的清单并传入 `--manifest` 和 `--output`。
拒识按该盘 0 格正确计入总体；输出未知的交点单列为 unknown，计入错格。
