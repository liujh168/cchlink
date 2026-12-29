# 中国象棋棋盘 FEN 识别

从中国象棋照片或截图识别棋盘，输出红方在下的 FEN 布局。
可以直接打开[橘中识局](https://cchlink.liujh168.com/)。使用桌面 Python 版可先看[环境要求](#环境要求)和[本地识别页面](#识别棋盘)。

## 橘中识局 PWA

1. 拍照、选择文件或粘贴截图。首次识别按提示下载约 64.1 MB 的运行库与模型。也可以直接手动摆子。
2. 对照原图核对棋盘。点击交点可补子、换子或清空。原图红方位置决定 FEN 方向，翻转只改变显示。方向不明或有问号时先确认再复制。
3. 「复制 FEN」只复制布局。每次识别后手选红方走或黑方走，应用会把完整 FEN 写入目标网址的片段。[潇湘棋士棋桌](https://jqxq.liujh168.com/)会先请你确认导入，[橘中问谱](https://jqxq.liujh168.com/wenpu/)直接载入局面。

识别在浏览器的独立工作线程中执行，优先使用 WebGPU，失败时回退到单线程 WASM。照片不上传。离线缓存保存应用、示例和识别包，不保存用户的照片或棋盘草稿。看到「可离线识别」后就能断网重开，缓存被系统回收后需重新下载。棋桌、问谱分别加载。安装到主屏幕后，首次打开请联网检查离线状态。

### 构建与验收

使用 Node.js 22+、npm 和 Python 3.10+。将[四角模型](https://huggingface.co/spaces/yolo12138/Chinese_Chess_Recognition/resolve/4bcaf91777effa645040ee76d008d45c2ffc03f3/onnx/pose/4_v6-0301.onnx)和[整盘模型](https://huggingface.co/spaces/yolo12138/Chinese_Chess_Recognition/resolve/4bcaf91777effa645040ee76d008d45c2ffc03f3/onnx/layout_recognition/nano_v3-0319.onnx)按原文件名放入 `data/models/theone1006/`。构建会核验两个文件的 SHA-256。来源和许可见[第三方声明](web/notices.txt)。

```sh
npm ci --ignore-scripts
npm test
npm run build
npm run preview
```

用浏览器打开 [127.0.0.1:7861](http://127.0.0.1:7861/)。发布目录为 `dist/`，生产环境使用 HTTPS。修改静态资源后重新构建，关闭旧标签页后再打开以启用新版本。

- [浏览器验收脚本](tests/web_browser.js)供 Playwright CLI 的 `run-code --filename=tests/web_browser.js` 使用。先在独立测试会话中打开预览地址。脚本检查手机至桌面宽度、行棋方重选、两个导入地址、编辑撤销、断网重载和识别时的网络请求。
- 如有两组评估图片及已装 Python ONNX 依赖的环境，可用 `node tests/web_inference_regression.mjs dist/runtime python` 对比两端推理。最后一个参数为 Python 可执行文件路径。
- [发布与回退说明](deploy/README.md)包括独立域名的部署和[博客工具入口](https://www.liujh168.com/index.php/cavalier/)的更新。

## 真实图片识别基线

| 识别方式 | 固定真实集正确格数 | 固定真实集整盘全对 | 外部试用集整盘全对 |
|---|---:|---:|---:|
| v4 单模型 L0 | 1806/2250（80.27%） | 1/25 | 未测 |
| 四模型融合 L0 | 1835/2250（81.56%） | 1/25 | 未测 |
| 四模型融合 L2 | 2176/2250（96.71%） | 19/25 | 0/13 |
| TheOne1006 ONNX（页面默认） | 2244/2250（99.73%） | 21/25 | 13/13 |

部分 L2 先验参考了固定回归图片，外部试用集又有 10 张来自同一款客户端。
评估新场景时应单独统计整盘全对率，并检查两个后端的分歧。
详见[分档评估](evaluation/README.md)、[双模型对照](evaluation/theone_comparison.md)
和[外部试用](evaluation/external_trial.md)。

## 技术方案

cchlink 管线分五步处理图片。

1. **棋盘定位与校正** — 从轮廓和霍夫直线生成候选框，根据网格质量、长宽比和面积评分，再校正为 450×500 棋盘
2. **交点定位** — 检测 9×10 个棋盘交点，以交点为中心截取棋子区域
3. **棋子识别** — MobileNetV3-Small 区分 7 种红子、7 种黑子和空位
4. **方向与规则分析** — 自动判断红方方向，统一为红方在下，并执行保守纠错和静态合法性校验
5. **FEN 组装** — 按规则拼接成 FEN 字符串

本地页面默认使用的 [TheOne1006 后端](src/recognition/theone.py)用第一个 ONNX 模型定位四角，
再用第二个模型一次识别 90 个交点。遇到未知交点，页面会标出位置并暂停导出 FEN。

## 项目结构

| 工作 | 入口 | 相关模块 |
|---|---|---|
| 单图、批量、本地页面 | [predict](scripts/predict.py)、[batch](scripts/batch.py)、[Demo](scripts/recognition_demo.py) | [Pipeline](src/pipeline.py) 串联定位、分割、分类、方向判断和规则检查 |
| 窗口截图与走子标注 | [capture_qqchess_fen](scripts/capture_qqchess_fen.py)、[replay_game](scripts/replay_game.py) | [FEN 与走法](src/fen/) |
| 生成、审计、训练 | [generate_grouped_data](scripts/generate_grouped_data.py)、[audit_dataset](scripts/audit_dataset.py)、[train_v2](scripts/train_v2.py) | [训练集与模型](src/recognition/) |
| 分档评估与错误定位 | [evaluate_stages](scripts/evaluate_stages.py)、[diagnose_eval_errors](scripts/diagnose_eval_errors.py) | [评估清单与基线](evaluation/) |
| 两个后端的对照 | [compare_theone](scripts/compare_theone.py)、[evaluate_trial](scripts/evaluate_trial.py) | 固定真实图、手工四角标注、外部试用图 |
| 回归测试 | [tests](tests/) | [持续集成](.github/workflows/ci.yml) |

### 工作区清理

- 可直接清理项目源码和测试下的 `__pycache__/`，以及根目录的 `.pytest_cache/`、`.ruff_cache/`。
- `data/pieces/` 按 15 个类别存放基础图块。`data/pieces_grouped_*/` 的每套图块、清单与训练权重配套，当前生成器只生成 v9。保留这些目录及 `data/models/` 下的权重。
- `evaluation/real_images/`、`evaluation/generated_v2/` 和 `output/external_trial/` 分别是三份评估清单的输入。禁止将回归图片及其派生图用于训练。
- 将临时报告和调试图写到 `output/` 下的独立子目录。清理前核对原图和成稿，避免整目录删除。`output/archive/` 用于保存历史报告、截图和清单外的参考资料。

## 棋子类别映射

| 序号 | 类别 | FEN | 序号 | 类别 | FEN |
|------|------|-----|------|------|-----|
| 0 | 红帅 | K | 7 | 黑将 | k |
| 1 | 红仕 | A | 8 | 黑士 | a |
| 2 | 红相 | B | 9 | 黑象 | b |
| 3 | 红俥 | R | 10 | 黑车 | r |
| 4 | 红马 | N | 11 | 黑马 | n |
| 5 | 红炮 | C | 12 | 黑炮 | c |
| 6 | 红兵 | P | 13 | 黑卒 | p |
| — | — | — | 14 | 空 | 数字 |

## 环境要求

- Python 3.10+
- 使用 `pip install -e .` 安装基础依赖
- 使用 `pip install -e ".[dev]"` 安装开发依赖
- 开发工具和 ONNX 后端可用 `pip install -e ".[dev,onnx]"`（CPU）或 `pip install -e ".[dev,onnx-gpu]"`（CUDA 12.x、cuDNN 9）。两种运行库只装一种。

模型权重保存在本地，安装依赖不会下载权重。已有权重时可直接[识别棋盘](#识别棋盘)。

## 使用方法

### 训练模型

使用按整盘分组的数据训练，避免同一棋盘同时出现在训练集和验证集。
以下示例训练单个 `standard-v9` 候选模型。已有 v9 数据时跳过生成步骤，生成器要求输出目录为空。
每次训练请使用新的权重文件名，避免覆盖先前的模型。

```bash
python scripts/generate_grouped_data.py -o data/pieces_grouped_v9 -n 3000
python scripts/audit_dataset.py data/pieces_grouped_v9 --against-manifest evaluation/standard_manifest.csv
python -c "from pathlib import Path; Path('data/models').mkdir(parents=True, exist_ok=True)"
python scripts/train_v2.py -d data/pieces_grouped_v9 -o data/models/checkpoint_standard_v9_run01.pth
```

| `train_v2.py` 参数 | 用途 | 默认值 |
|---|---|---|
| `-d` / `--data` | 训练数据根目录 | 必填 |
| `-o` / `--output` | 模型保存路径 | 必填 |
| `-e` / `--epochs` | 训练轮数 | 40 |
| `-b` / `--batch_size` | 批次大小 | 128 |
| `--lr` | 学习率 | 0.001 |
| `--device` | 训练设备 | CUDA 可用时用 `cuda`，否则用 `cpu` |

<details>
<summary>v4 至 v9 的训练实验记录（早期真实集只有 18 张）</summary>

`standard-v4` 沿用已确认的真实棋盘模板，包括正确初始布局、
红黑九宫 X、楚河汉界，以及距交点 6px、短臂 5px 的紧凑炮兵卒定位标记。v4
还会将部分完整棋盘先放入透视、光照和噪声场景，再按已知四角矫正回标准棋盘后
切出训练图块，使训练输入更接近端到端推理。v4 在此基础上修正了 `red_top`
样本生成：先渲染正常棋盘再整图旋转 180°，让倒拍时棋子文字方向也与评测/真实照片一致。

`standard-v5` 在 v4 基础上增加真实照片风格增强（色偏、不均匀光照、轻微虚焦、
降采样和 JPEG 压缩），并针对边缘有子交点记录并生成多裁剪尺度、轻微外向偏移的
训练图块，用于补强真实照片中外圈棋子容易被判空的问题。

`standard-v6` 继续沿用不得使用真实回归照片派生样本的约束，并根据最新诊断报告
加强木质棋盘、初始布局、边缘大棋子/贴边棋子、低清晰度和压缩场景的占比。当前
诊断显示真实集主要瓶颈为 `piece_to_empty`，尤其是 `edge:piece_to_empty`，因此
v6 的目标是优先提升真实照片外圈有子召回，同时用空棋盘和困难空位样本防止误报回升。
`checkpoint_standard_v6.pth` 单模型标准集达到 5400/5400、60/60，但真实集为
1307/1620，暂不作为单模型晋级。当时的最佳候选是 v4/v5/v6 概率融合，权重为
0.55/0.05/0.40，并叠加近完整初始局模板补全与低饱和真实木盘视觉占位补全。
`standard-v7` 新增浅色木盘合成风格并训练 `checkpoint_standard_v7.pth`，单模型标准集
5400/5400、真实集 1332/1620，融合扫权重未超过当前最佳，因此暂不晋级。

`standard-v8` 继续禁止使用 `evaluation/real_images` 或派生图训练，新增布面/塑料红线、
浅色布面、屏幕截图风格、近初始开局、复杂中局和稀疏残局合成覆盖。`checkpoint_standard_v8.pth`
单模型标准集保持 5400/5400、60/60；真实集单模型不晋级，但作为小剂量融合信号配合
士/象静态点概率先验后，v4/v5/v6/v8 权重 `0.44/0.03/0.36/0.17` 成为当前最佳。

`standard-v9` 将 screen 与 sparse_endgame 占比进一步提高，并对稀疏残局棋子位置做边缘/
九宫偏置。`checkpoint_standard_v9.pth` 单模型标准集为 5393/5400、53/60，真实集为
1321/1620、5/18；小剂量融合未超过 v8 主线，因此不晋级，仅作为 screen 残局数据实验记录。

</details>

### 识别棋盘

本地页面支持按原图核对棋盘、手动改子、对照两个模型并复制布局 FEN。在项目根目录运行：

```bash
python scripts/recognition_demo.py
```

打开 [本地识别页面](http://127.0.0.1:7860)，默认使用「整盘 ONNX」（TheOne1006）。
定位和棋子识别分别优先使用 CUDA，无法启用时各自回退到 CPU。页顶显示本次识别的设备和耗时，
点「识别详情」可查看两个阶段各自使用的设备。耗时包含定位、透视校正和棋子识别，不含模型加载和页面渲染。
需要强制使用 CPU 时，运行 `python scripts/recognition_demo.py --device cpu`。
也可直接打开[四模型融合页面](http://127.0.0.1:7860/#cchlink)。服务启动时仍会加载
cchlink 的 v4/v5/v6/v8 权重，自动选择 CUDA 或 CPU。只有单个 cchlink 权重时可加 `--model data/models/checkpoint_standard_v4.pth`。
交互参考 [Chinese Chess Recognition](https://huggingface.co/spaces/yolo12138/Chinese_Chess_Recognition)。

1. **导入图片。** 页面会先识别内置的“截图中局”示例。选择、拖入或粘贴自己的棋盘图片即可替换，单张不超过 20 MB。图片在本机处理。
2. **核对朝向。** 识别棋盘默认与原图同向。“翻转”只改变查看视角，棋子文字保持正立。若判断有误，选择“原图红方”在上或在下，导出的布局 FEN 会随之校正为红方在下。
3. **修正棋子。** 点棋子或空位可换子、补子或清空。点“撤销”或按 Ctrl / ⌘ + Z 回退。放大后也能编辑。窄屏上可在原图和棋盘间切换。
4. **对照模型。** 点“模型对照”查看另一模型的判断，原有修改会保留。点高亮的交点保留当前结果或单独采纳另一模型的建议。绿色圆点标记修改或已核对的位置。
5. **复制布局。** 出现问号时，先逐个补子或确认为空位。朝向不明时需先指定原图红方位置。修改后 FEN 同步更新，仅包含棋盘布局。换图、重新识别或刷新前请复制所需结果。

在页面上方的「识别模型」菜单切换模型，会重新识别同一张图。
首次配置整盘 ONNX 时，选择一种运行库。

- NVIDIA 显卡配合 CUDA 12.x 和 cuDNN 9 时，执行 `python -m pip install -e ".[onnx-gpu]"`。
  Windows 下可直接复用 CUDA 版 PyTorch 自带的动态库。若已安装 CPU 版，先执行 `python -m pip uninstall onnxruntime`。
- 只使用 CPU 时，执行 `python -m pip install -e ".[onnx]"`。已安装 GPU 版的环境可直接用 `--device cpu`。

将 [四角模型](https://huggingface.co/spaces/yolo12138/Chinese_Chess_Recognition/resolve/main/onnx/pose/4_v6-0301.onnx)
和 [整盘模型](https://huggingface.co/spaces/yolo12138/Chinese_Chess_Recognition/resolve/main/onnx/layout_recognition/nano_v3-0319.onnx)
放入 `data/models/theone1006/`。
[模型版本、A/B/C 对照与复现命令](evaluation/theone_comparison.md) · [外部真实图对照与复现方法](evaluation/external_trial.md)

本地页面使用 `POST /recognize` 返回的 `image_symbols`，从原图左上角开始逐行排列 90 个交点。空位为 `.`，待确认为 `x`。
`orientation` 表示原图朝向，取值为 `red_top`、`red_bottom` 或 `unknown`。原有 `symbols` 和 `fen` 字段保留识别管线的结果。
可用 `python -m pytest tests/test_recognition_demo.py` 验证接口，用 `node --test tests/board_state.test.mjs` 验证编辑和导出逻辑。启动页面无需 Node.js。

```bash
python scripts/predict.py photo.jpg -m data/models/checkpoint_standard_v4.pth -v
python scripts/predict.py photo.jpg -m data/models/checkpoint_standard_v4.pth --visualize-dir output/visual
python scripts/predict.py photo.jpg -m data/models/checkpoint_standard_v4.pth --debug-dir output/debug
python scripts/predict.py photo.jpg -m data/models/checkpoint_standard_v4.pth \
  --ensemble-model data/models/checkpoint_standard_v5.pth \
  --ensemble-model data/models/checkpoint_standard_v6.pth \
  --ensemble-model data/models/checkpoint_standard_v8.pth \
  --ensemble-weight 0.44 --ensemble-weight 0.03 --ensemble-weight 0.36 --ensemble-weight 0.17
```

参数说明：
- `image`：棋盘图片路径（位置参数）
- `-m` / `--model`：模型权重路径（必填）
- `-d` / `--device`：推理设备（默认 cpu）
- `--prior-level`：0 仅空位校准，1 加通用先验和规则纠错，2 启用全部后处理（默认）
- `-v` / `--verbose`：打印详细识别结果
- `--visualize-dir`：保存原图棋盘四角和规范方向棋盘识别叠加图
- `--debug-dir`：显式保存候选棋盘、校正棋盘、网格、90 格接触表和完整分析 JSON
- `--ensemble-model` / `--ensemble-weight`：可选模型概率融合；权重数量需等于主模型加
  ensemble 模型总数

默认识别流程不会写入磁盘。最终 FEN 始终规范化为黑方在上、红方在下；异常静态棋局仍会返回结果，并在结构化警告中说明问题。

### Python 结构化分析接口

```python
from src.pipeline import Pipeline

pipeline = Pipeline("data/models/checkpoint_standard_v4.pth")
result = pipeline.analyze(image_rgb, debug_dir="output/debug/example")

print(result.fen)          # 规则修正后的规范方向 FEN
print(result.raw_fen)      # 方向规范化后、规则修正前的 FEN
print(result.orientation)  # red_bottom / red_top / unknown
print(result.warnings)
print(result.corrections)
```

如需使用当前 v8 候选融合，可传入多个模型和权重：

```python
pipeline = Pipeline(
    [
        "data/models/checkpoint_standard_v4.pth",
        "data/models/checkpoint_standard_v5.pth",
        "data/models/checkpoint_standard_v6.pth",
        "data/models/checkpoint_standard_v8.pth",
    ],
    model_weights=[0.44, 0.03, 0.36, 0.17],
)
```

`AnalysisResult` 还包含棋盘与网格置信度、90 个交点的类别/名称/置信度、棋盘角点和网格交点坐标。`Pipeline.run()` 继续只返回最终 FEN，`Pipeline.run_verbose()` 继续返回字典并包含新增分析字段。

### 批量识别

```bash
python scripts/batch.py photos --model data/models/checkpoint_standard_v4.pth --output output/results.csv
python scripts/batch.py photos --model data/models/checkpoint_standard_v4.pth --output output/results.csv \
  --visualize-dir output/visual --debug-dir output/debug
python scripts/batch.py photos --model data/models/checkpoint_standard_v4.pth \
  --ensemble-model data/models/checkpoint_standard_v5.pth \
  --ensemble-model data/models/checkpoint_standard_v6.pth \
  --ensemble-model data/models/checkpoint_standard_v8.pth \
  --ensemble-weight 0.44 --ensemble-weight 0.03 --ensemble-weight 0.36 --ensemble-weight 0.17 \
  --output output/results.csv
```

批处理会递归扫描常见图片格式，单张读取或识别失败不会终止任务。CSV 包含相对路径、状态、最终/原始 FEN、方向、棋盘/网格置信度、警告代码、错误信息和处理耗时。

### 天天象棋客户端截图识别

`scripts/capture_qqchess_fen.py` 会按窗口标题找到天天象棋客户端，保存完整窗口截图、
自动提取完整棋盘图，使用默认的 v4/v5/v6/v8 融合模型输出规范方向 FEN，并按最终
FEN 重新渲染一张棋盘图：

```bash
python scripts/capture_qqchess_fen.py --title 天天象棋 --side-to-move red --device cuda
```

默认输出在 `output/qqchess_live/` 下，包含 `*_window.png`、`*_board.png` 和
`*_fen_board.png`。脚本会同时打印纯棋盘 FEN 与带行棋方的 `fen_with_side`，其中
`--side-to-move red` 输出 `w - - 0 1`（红先），`--side-to-move black` 输出
`b - - 0 1`（黑先）。如果窗口标题匹配不稳定，可传入句柄：

```bash
python scripts/capture_qqchess_fen.py --hwnd 0x00123456 --side-to-move black --device cuda
```

如果自动棋盘检测不适配某个客户端布局，可用相对客户端区域的手动裁剪框：

```bash
python scripts/capture_qqchess_fen.py --title 天天象棋 --client-crop LEFT TOP RIGHT BOTTOM --device cuda
```

也可以用离线图片验证同一条链路：

```bash
python scripts/capture_qqchess_fen.py --image evaluation/real_images/real_022_screen_midgame_red_top.png --device cuda
```

渲染图默认按规范方向红方在下生成；如需贴近客户端红方在上的视觉方向，可加：

```bash
python scripts/capture_qqchess_fen.py --title 天天象棋 --render-orientation red_top --device cuda
```

### 从走子记录生成截图标签

每局保存一个 UTF-8 文本文件，用空格或换行分隔双方走法。坐标以红方在下为准，
从左到右为 a–i，从下到上为 0–9。即使客户端显示红方在上，也要先换回这个坐标系。
例如 `h2e2 h9g7` 表示红炮平中、黑马跳出。也接受 `H2-E2 H9-G7`。

```powershell
New-Item -ItemType Directory -Path output -Force | Out-Null
'h2e2 h9g7' | Set-Content -Encoding utf8 output/game001.txt
python scripts/replay_game.py output/game001.txt --game-id game001 --output output/game001.csv
```

默认从标准初始局面红先开始。自定义局面用 `--initial-fen` 传入纯布局，
黑先加 `--side black`。CSV 包含对局分组 `group`、手数 `ply`、走法 `move`、
布局 `expected_fen` 和下一手行棋方 `side_to_move`。第 0 行局面对应走子前，
以后每走一方算一手。按分组和手数核对实际截图，同一局的所有帧必须分到同一集合。

脚本先校验全局走法，遇到非法走法会指出手数，已有输出文件不会被覆盖。
仅支持坐标走法，不负责解析中文棋谱、操控客户端、判定长将长捉或确认画面与手数同步。

### 运行测试

```bash
python -B -m pytest -p no:cacheprovider -q
ruff check --no-cache .
```

### 固定清单分档评估

单图、批处理、天天象棋截图、分阶段评估和逐格诊断均支持 `--prior-level 0|1|2`。
Python 接口使用 `Pipeline(..., prior_level=0)`。各档保留多尺度推理、方向规范化和静态警告。
L0 仍校准低边际空位，`raw_fen` 记录校准前的结果。L1 加入初始局、视觉初始局、
静态点概率、稀疏残局四项先验和规则纠错。L2 额外启用六项中局和客户端先验。
`apply_rules=False` 只关闭最后的规则纠错。

以下为 2026-12-12 在 CUDA 上实测的**格子准确率 · 整盘全对张数**。
融合模型按 v4/v5/v6/v8 顺序使用 0.44/0.03/0.36/0.17 的权重。

| 模型 | 档位 | 标准集 60 张 | 真实集 25 张 | 真实非初始局 16 张 | 真实截图 14 张 |
|---|---|---:|---:|---:|---:|
| v4 | L0 | 99.96% · 58 | 80.27% · 1 | 88.06% · 1 | 86.67% · 0 |
| v4 | L1 | 99.96% · 58 | 88.80% · 7 | 88.75% · 1 | 88.57% · 1 |
| v4 | L2 | 99.96% · 58 | 89.42% · 7 | 89.72% · 1 | 89.68% · 1 |
| 四模型融合 | L0 | 100% · 60 | 81.56% · 1 | 89.51% · 1 | 88.81% · 1 |
| 四模型融合 | L1 | 100% · 60 | 93.69% · 13 | 90.14% · 4 | 92.14% · 4 |
| 四模型融合 | L2 | 100% · 60 | 96.71% · 19 | 94.86% · 10 | 97.54% · 10 |

```bash
python scripts/evaluate_stages.py --model data/models/checkpoint_standard_v4.pth \
  --manifest evaluation/real_manifest.csv --device cuda --prior-level 0 \
  --json-output output/real_L0.json
```

每次比较使用相同清单和模型权重，同时报告 L0、L1、L2。
[评估说明](evaluation/README.md)列出全套命令、分风格结果和晋级条件。
固定回归图片及其派生样本禁止用于训练。

## 开发状态

| 模块 | 状态 |
|------|------|
| 项目骨架 + 依赖 | ✅ |
| 棋盘检测与透视校正 | ✅ |
| 9×10 格子分割 | ✅ |
| CNN 模型定义 + 数据集 | ✅ |
| FEN 字符串组装 | ✅ |
| Pipeline 管线 | ✅ |
| 训练脚本 | ✅ |
| CLI 推理入口 | ✅ |
| pytest + GitHub Actions CI | ✅ |
| 按棋盘分组训练数据 | ✅ |
| 固定照片分阶段评估 | ✅ |
| 方向规范化 + 静态合法性校验 | ✅ |
| 批量推理 + 可视化 + 显式调试 | ✅ |

## 许可证

MIT
