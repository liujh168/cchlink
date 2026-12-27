# 参照 Colab 笔记本的中国象棋识别——本机实施方案

> 参考来源：`cchess_reg/examples/run_on_colab.ipynb`（TheOne1006/chinese-chess-recognition）
> 适用机器：Windows + RTX 4070 Laptop 16GB + 现有 `cchlink` 工程
> 示例工作目录为 `E:/projects`（Git Bash 中为 `/e/projects`），运行前请替换为实际目录。
> 整理时间：2026-12-13

---

## 0. 结论先行

Colab 的流程是「克隆项目 → pip 安装 → Google Drive 下数据/权重 → 训练/测试 → 推理 → 导出 ONNX」。在本机照搬有 3 个硬障碍：**mmcv/mmdet 栈在 Windows + Python 3.12/3.13 上极难装**、**Google Drive 直连不通**、**notebook 里的 `/content/...` 路径全部要改**。

因此给出两条路线：

| 路线 | 目标 | 依赖 | 推荐度 |
|---|---|---|---|
| **A. 纯 ONNX 路线** | 直接跑通 pose + 整盘 10×9 识别，输出 FEN，并与现有 `cchlink` 对比/融合 | 现有 `.venv` + `onnxruntime-gpu`、`pandas`；不装 mmcv | ⭐⭐⭐ 先做这个 |
| **B. 完整复现路线** | 从零训练 / 测试 / 导出 ONNX，完全对齐 notebook | 另建 Python 3.11 虚拟环境 + torch 2.1.x + mmcv 2.1.0 预编译包 | ⭐⭐ 有训练需求再做 |

**本机实测环境（2026-12-13）**：

- 工作区 `.venv`：Python 3.12.10，torch 2.5.1+cu121，`torch.cuda.is_available() = True`；numpy 2.4.4、opencv 4.13、pillow 11.3；没有 conda。
- GPU：NVIDIA GeForce RTX 4070 Laptop，16GB 显存，驱动 610.88 / CUDA UMD 13.3。
- 网络：GitHub raw / API 可达；`drive.google.com` 与 `huggingface.co` 经当前代理返回 502；`hf-mirror.com` 与 `download.openmmlab.com` 可达。→ **数据/权重要走镜像或代理**。

---

## 1. Colab 步骤 → 本机障碍对照

| Colab 步骤 | 本机做法 | 风险与对策 |
|---|---|---|
| 1 `nvidia-smi` | 直接执行，见上 | 无 |
| 2 `git clone` + `%cd /content/...` | `git clone` 到独立目录，例如 `E:/projects/cchess_ref` | 不要克隆进 `cchlink`，避免与现有 `src/`、`scripts/` 混淆 |
| 3 `pip install -e .` | **不能直接装**：项目 `pyproject.toml` 要求 `numpy<2, mmcv<2.2, mmdet, mmpose, mmpretrain, mmdeploy`；当前 .venv 是 numpy 2.4 + Python 3.12，必炸 | 路线 A 不装这些；路线 B 用独立 Python 3.11 环境 + 预编译 mmcv |
| 4 `gdown` 下 `reg_data.zip` | Google Drive 直连不通 → 浏览器/代理手动下载，或从 HF Demo 取现成 ONNX | 见路线 A |
| 5 `gdown` 下 `epoch_200.pth` | 同上；也可直接用 HF 上已导好的 `nano_v3-0319.onnx` | 见路线 A |
| 6 `tools/train.py` | `--device` 由配置控制；4070 16GB 可加 `--amp` | 仅路线 B |
| 7 `tools/test.py` | 改成本地 checkpoint 路径 | 仅路线 B |
| 8 `CChessImageClassificationInferencer` | 路线 A 用 HF 的 `ChessboardDetector` 等价替代，输入整张照片 | notebook 输入是**已校正棋盘图**；HF Demo 自带关键点检测，可直接吃原图 |
| 9 transform 预览 | 需要 mmpretrain，路线 A 跳过 | — |
| 10 `tools/deploy.py` 导出 ONNX | Windows 上 mmdeploy 安装脆弱；HF 已有导出好的 ONNX | 真要自己导出，用 mmdeploy 1.3.1 预编译包或 WSL2 |

---

## 2. 路线 A：纯 ONNX 跑通（推荐，先做）

HuggingFace 官方 Demo 提供了不依赖 mmcv 的推理实现：`core/runonnx/{base_onnx,full_classifier,rtmpose}.py` + `core/{chessboard_detector,helper_4_kpt}.py`，配合两个 ONNX 权重：

- `onnx/pose/4_v6-0301.onnx`（10.7 MB，四角关键点）
- `onnx/layout_recognition/nano_v3-0319.onnx`（31 MB，输出 `[1, 90, 16]`）

### 2.1 下载代码与权重

在 Git Bash 中执行（全部写到 `third_party/`，不污染现有源码）：

```bash
cd /e/projects/cchlink
mkdir -p third_party/cchess_onnx/core/runonnx third_party/cchess_onnx/onnx/pose third_party/cchess_onnx/onnx/layout_recognition

BASE=https://hf-mirror.com/spaces/yolo12138/Chinese_Chess_Recognition/resolve/main
for f in core/__init__.py core/chessboard_detector.py core/helper_4_kpt.py core/helper_cls.py \
         core/runonnx/__init__.py core/runonnx/base_onnx.py core/runonnx/full_classifier.py core/runonnx/rtmpose.py; do
  mkdir -p "third_party/cchess_onnx/$(dirname "$f")"
  curl -sSL -o "third_party/cchess_onnx/$f" "$BASE/$f"
done
curl -sSL -o third_party/cchess_onnx/onnx/pose/4_v6-0301.onnx "$BASE/onnx/pose/4_v6-0301.onnx"
curl -sSL -o third_party/cchess_onnx/onnx/layout_recognition/nano_v3-0319.onnx "$BASE/onnx/layout_recognition/nano_v3-0319.onnx"
```

> 若 `hf-mirror.com` 也失败：浏览器打开 `https://hf-mirror.com/spaces/yolo12138/Chinese_Chess_Recognition/tree/main` 手动下载；或用 `HF_ENDPOINT=https://hf-mirror.com huggingface-cli download ...`。已实测镜像 resolve 链接可正常下载文件。

安装依赖（复用现有虚拟环境，不动 torch）：

```bash
./.venv/Scripts/python.exe -m pip install onnxruntime-gpu pandas
```

> 显存/驱动较新，若 `onnxruntime-gpu` 报 DLL 错误，退化为 `pip install onnxruntime`（CPU；31MB 模型在 4070 机器上 CPU 推理约几百毫秒，可接受）。`app.py` 里的 gradio 只有做 Web Demo 才需要。

### 2.2 最小推理脚本

新建 `scripts/ref_onnx_infer.py`（下方代码可直接复制）：

```python
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party" / "cchess_onnx"))

from core.chessboard_detector import ChessboardDetector  # noqa: E402
from src.fen.fen_builder import build_fen                 # noqa: E402

POSE = ROOT / "third_party/cchess_onnx/onnx/pose/4_v6-0301.onnx"
REG = ROOT / "third_party/cchess_onnx/onnx/layout_recognition/nano_v3-0319.onnx"

# HF 模型 16 类顺序 -> cchlink 的 15 类索引（空 = 14；'.'/'x' 都按空处理）
HF_SHORT = ".xKABNRCPkabnrcp"
HF_TO_CCHLINK = dict(zip(HF_SHORT, [14, 14, 0, 1, 2, 4, 3, 5, 6, 7, 8, 9, 11, 10, 12, 13]))

det = ChessboardDetector(pose_model_path=str(POSE), full_classifier_model_path=str(REG))
img = cv2.cvtColor(cv2.imread(sys.argv[1]), cv2.COLOR_BGR2RGB)

keypoints_img, board, layout_str, scores, elapsed = det.pred_detect_board_and_classifier(img)
if board is None:
    raise SystemExit("棋盘检测失败")

rows = [list(r) for r in layout_str.split("\n")]
assert len(rows) == 10 and all(len(r) == 9 for r in rows), layout_str
indices = [HF_TO_CCHLINK[c] for row in rows for c in row]

print("10x9 布局：")
print(layout_str)
print("FEN：", build_fen(indices))
print(elapsed)
cv2.imwrite("output/ref_board.png", cv2.cvtColor(board, cv2.COLOR_RGB2BGR))
```

跑一张图：

```bash
./.venv/Scripts/python.exe scripts/ref_onnx_infer.py evaluation/real_images/real_001_initial.png
```

先确认三件事：① 输出的 10×9 布局肉眼对得上；② 红方在下（与 `Pipeline(...).orientation == "red_bottom"` 一致）；③ `output/ref_board.png` 中四个角点落在交叉点上。若方向反了，整盘 `indices` 逆序重排后再 `build_fen`。

### 2.3 与现有 `cchlink` 衔接

两种接法，按需求选：

1. **整盘替换（省事）**：pose ONNX 出四角 → 校正棋盘 → layout ONNX 出 90 类 → 上面的映射表转 15 类 → `build_fen` → 再喂给 `src/fen/rules.py` 的 L1/L2 先验与合法性校验。等于把 MobileNetV3 的 90 次单格分类换成 1 次整盘分类。
2. **只替换识别器（保留现有定位）**：沿用 `Canny → 最大四边形 → warp_board`，但要把现有校正图重新映射到 HF 的约定再分类。现有 `BOARD_WIDTH/HEIGHT = 450×500`、`WARP_PAD = 30`，输出 510×560；HF 的 `extract_chessboard` 输出 450×500、padding=50（交叉点范围 x=50..400, y=50..450）。**不要把 510×560 直接送进去**，否则中心裁剪会切掉最外圈棋子。正确做法是用检测到的四个角点重新 `cv2.getPerspectiveTransform` 到 HF 的四个目标角点，再调用 `FULL_CLASSIFIER_ONNX.pred(rgb_450x500, is_rgb=True)`。

评估（沿用固定 25 张回归集，不要拿它训练）：

```bash
# 先用 scripts/ref_onnx_infer.py 批量产出 FEN，与 evaluation/real_manifest.csv 比对
# 再把 FEN 映射到 cchlink 的 IDX_TO_FEN，复用 evaluation/ 下的准确率和整盘全对统计口径
```

对比基线：现有 v4 L0 80.27% / 整盘全对 1/25，四模型融合 L2 96.71% / 19/25（见 `README.md`）。**只有当新路线在真实集上明显超过 L2 融合，才值得替换主线**；否则作为融合的一路信号更稳妥。

---

## 3. 路线 B：完整复现训练 / 测试 / 导出

### 3.1 独立环境（关键：Python 3.11，不要用 3.12/3.13）

mmcv 2.1.0 有 `cp311 + cu121 + torch2.1` 的 Windows 预编译包；torch 2.5.x / Python 3.12 没有对应包，源码编译会失败。

```bash
cd /e/projects
git clone --depth 1 https://github.com/TheOne1006/chinese-chess-recognition.git cchess_ref
cd /e/projects/cchess_ref

py -3.11 -m venv .venv
./.venv/Scripts/python.exe -m pip install -U pip
./.venv/Scripts/python.exe -m pip install torch==2.1.1 torchvision==0.16.1 --index-url https://download.pytorch.org/whl/cu121
./.venv/Scripts/python.exe -m pip install "numpy<2" matplotlib opencv-python albumentations onnxruntime gdown
./.venv/Scripts/python.exe -m pip install "mmcv==2.1.0" -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html
./.venv/Scripts/python.exe -m pip install openmim
./.venv/Scripts/mim.exe install mmengine mmdet mmpose mmpretrain
./.venv/Scripts/python.exe -m pip install -e . --no-deps
./.venv/Scripts/python.exe -c "import torch,mmcv,mmpretrain; print(torch.__version__, mmcv.__version__, torch.cuda.is_available())"
```

> `--no-deps` 是必须的：项目 `pyproject.toml` 会把 `mmdeploy`、`numpy>=1.24.4,<2`、torch>=2.2.2 一起拉进来，容易把上面固定好的组合打乱。`mmdeploy` 只在导出 ONNX 时需要，另行处理。

### 3.2 数据 / 权重

```bash
cd /e/projects/cchess_ref/cchess_reg
gdown --id 1OSnDGohrt-Nb59sTtFtSaqKnspTjzU6X -O reg_data.zip   # 数据集
unzip -q -o reg_data.zip
mkdir -p checkpoints
gdown --id 13WPo57EbHaAb7Js3yLHfBAEYRm0zBF8r -O checkpoints/epoch_200.pth
```

当前代理下 `gdown` 会失败（Google Drive 502）。替代：开代理后重试，或用浏览器下载上述两个 file id 的文件再放到对应目录；若只为推理，直接用路线 A 的 HF ONNX，跳过这一步。

### 3.3 训练 / 测试 / 推理 / 导出（notebook 命令的本地版）

```bash
cd /e/projects/cchess_ref/cchess_reg

# 训练（demo 配置；4070 显存足够，可开 --amp）
python tools/train.py configs/swinv2-nano_cchess16-256-demo.py \
  --work-dir work_dirs/swinv2-nano_cchess16-256-demo --amp

# 测试
python tools/test.py configs/swinv2-nano_cchess16-256.py checkpoints/epoch_200.pth

# 推理：把 notebook 的 device='cpu' 改为 'cuda'，图片换成你自己的棋盘图
# 在 Python 里：
#   inferencer = CChessImageClassificationInferencer(
#       model='configs/swinv2-nano_cchess16-256.py',
#       pretrained='checkpoints/epoch_200.pth', device='cuda')
#   results = inferencer('path/to/board.jpg')

# 导出 ONNX（需要 mmdeploy；Windows 建议用 1.3.1 预编译包，或放到 WSL2/Colab 做）
python tools/deploy.py \
  configs/deploy/classification_onnxruntime_static_cchess.py \
  configs/swinv2-nano_cchess16-256.py \
  checkpoints/epoch_200.pth \
  data/cchess_multi_label_layout/val/20250219_qilu_val_250218134544.jpg \
  --work-dir work_dirs/deploy --device cpu
```

`format_fen()` / `visualize_chess_board()` 直接照抄 notebook 的 cell 19–21；注意它的置信度阈值 `score_thr=0.2`，且把 `.` 和 `x` 都视为空位。

---

## 4. 常见坑速查

| 现象 | 原因 | 处理 |
|---|---|---|
| `pip install -e .` 编译 mmcv 卡死/失败 | Python 3.12/3.13 或 torch 2.5 无预编译 wheel | 换 Python 3.11 + torch 2.1.1 + mmcv 2.1.0 预编译包 |
| `numpy 2.x` 与 mmcv 2.1 不兼容 | 本环境 numpy 2.4.4 | 路线 B 必须 `numpy<2`；路线 A 不受影响 |
| `gdown` 超时 / 502 | Google Drive 在当前网络不可达 | 代理或浏览器手动下载；推理优先用 HF 镜像 ONNX |
| `huggingface.co` 打不开 | 当前代理 502 | 全部改用 `hf-mirror.com` |
| ONNX Runtime GPU 报 DLL 找不到 | onnxruntime-gpu 与新版驱动/CUDA 不匹配 | 退到 CPU 版 onnxruntime |
| 识别结果外圈棋子全丢 | 把 510×560 校正图直接喂给 HF 分类器，中心裁剪切掉外圈 | 按 2.3 节重映射到 450×500 / padding=50 |
| FEN 红黑颠倒 | 原图红方在上 | 按行逆序重排 90 个预测后再 `build_fen` |
| `x`（遮挡）被当空位 | notebook 的 `format_fen` 就是这么写的 | 若要保留遮挡语义，需自定义 FEN 后处理，别直接套现有 `build_fen` |

---

## 5. 建议的行动顺序

1. 按 2.1 下载 HF 代码与 ONNX 权重，装 `onnxruntime-gpu`、`pandas`。
2. 按 2.2 跑一张真实照片，核对 10×9 布局、方向和外圈棋子。
3. 用 `evaluation/real_manifest.csv` 的 25 张跑一遍，记录格子准确率和整盘全对数，与 README 的 L2 基线（96.71% / 19）对比。
4. 若新路线更强：先作为第四路模型小权重融合，再决定是否替换主线；若更弱：保留现有管线，只借鉴其关键点定位思路。
5. 只有确实需要自己训练/导出时，再建路线 B 的 Python 3.11 环境。

> 本次仅交付方案文档；未在工程中新增代码、权重或改动任何配置。脚本片段需按第 2.2 / 2.3 节自行落盘后运行。
