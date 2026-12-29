import argparse
import ctypes
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import ImageGrab

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.generate_board import render_board  # noqa: E402
from scripts.inference_args import add_prior_level
from src.pipeline import Pipeline  # noqa: E402
from src.preprocess.board_detector import detect_board  # noqa: E402
from src.preprocess.perspective import WARP_PAD, warp_board  # noqa: E402
from src.standard_board import PIECE_TO_FEN, rotate_layout  # noqa: E402

DEFAULT_MODEL = "data/models/checkpoint_standard_v4.pth"
DEFAULT_ENSEMBLE_MODELS = [
    "data/models/checkpoint_standard_v5.pth",
    "data/models/checkpoint_standard_v6.pth",
    "data/models/checkpoint_standard_v8.pth",
]
DEFAULT_MODEL_WEIGHTS = [0.44, 0.03, 0.36, 0.17]
SIDE_TO_FEN_TOKEN = {"red": "w", "black": "b"}
SIDE_TO_LABEL = {"red": "红先", "black": "黑先"}
FEN_TO_PIECE = {fen: piece for piece, fen in PIECE_TO_FEN.items()}


if sys.platform == "win32":
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    EnumWindowsProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
else:
    user32 = None


class RECT(ctypes.Structure):
    _fields_ = [
        ("left", ctypes.c_long),
        ("top", ctypes.c_long),
        ("right", ctypes.c_long),
        ("bottom", ctypes.c_long),
    ]


class POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


def make_dpi_aware() -> None:
    if user32 is None:
        return
    try:
        user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        try:
            user32.SetProcessDPIAware()
        except Exception:
            pass


def window_title(hwnd: int) -> str:
    length = user32.GetWindowTextLengthW(hwnd)
    if length <= 0:
        return ""
    buf = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, buf, length + 1)
    return buf.value


def find_window(title_part: str) -> tuple[int, str]:
    found: list[tuple[int, str]] = []

    def callback(hwnd, _):
        if user32.IsWindowVisible(hwnd):
            title = window_title(hwnd)
            if title_part in title:
                found.append((int(hwnd), title))
        return True

    user32.EnumWindows(EnumWindowsProc(callback), 0)
    max_reasonable_title_length = len(title_part) + 24
    plausible = [
        (hwnd, title)
        for hwnd, title in found
        if title == title_part or len(title) <= max_reasonable_title_length
    ]
    if not plausible:
        raise RuntimeError(f"找不到标题包含 `{title_part}` 的可见窗口")

    def title_score(item: tuple[int, str]) -> tuple[int, int]:
        _, title = item
        if title == title_part:
            match_rank = 0
        elif title.startswith(title_part):
            match_rank = 1
        else:
            match_rank = 2
        return match_rank, len(title)

    return min(plausible, key=title_score)


def get_window_rect(hwnd: int) -> tuple[int, int, int, int]:
    rect = RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        raise RuntimeError("GetWindowRect failed")
    return rect.left, rect.top, rect.right, rect.bottom


def get_client_origin(hwnd: int) -> tuple[int, int]:
    point = POINT(0, 0)
    if not user32.ClientToScreen(hwnd, ctypes.byref(point)):
        raise RuntimeError("ClientToScreen failed")
    return point.x, point.y


def capture_window(hwnd: int, no_foreground: bool) -> np.ndarray:
    if not no_foreground:
        user32.SetForegroundWindow(hwnd)
        time.sleep(0.3)
    bbox = get_window_rect(hwnd)
    image = ImageGrab.grab(bbox=bbox, all_screens=True).convert("RGB")
    return np.array(image)


def crop_client_area(image_rgb: np.ndarray, hwnd: int, crop: list[int]) -> np.ndarray:
    window_left, window_top, _, _ = get_window_rect(hwnd)
    client_left, client_top = get_client_origin(hwnd)
    rel_client_x = client_left - window_left
    rel_client_y = client_top - window_top
    left, top, right, bottom = crop
    x1 = rel_client_x + left
    y1 = rel_client_y + top
    x2 = rel_client_x + right
    y2 = rel_client_y + bottom
    height, width = image_rgb.shape[:2]
    if x1 < 0 or y1 < 0 or x2 > width or y2 > height or x1 >= x2 or y1 >= y2:
        raise ValueError(f"client crop {crop} 超出窗口截图范围 {width}x{height}")
    return image_rgb[y1:y2, x1:x2].copy()


def load_image(path: Path) -> np.ndarray:
    image_bgr = cv2.imread(str(path))
    if image_bgr is None:
        raise RuntimeError(f"无法读取图片: {path}")
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def save_rgb(path: Path, image_rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(path), image_bgr):
        raise RuntimeError(f"保存图片失败: {path}")


def extract_board(image_rgb: np.ndarray, min_confidence: float) -> np.ndarray:
    detection = detect_board(image_rgb, min_confidence=min_confidence)
    if detection is None:
        raise RuntimeError("无法从截图中检测到完整棋盘")
    warped = warp_board(image_rgb, detection.corners)
    return warped[WARP_PAD : warped.shape[0] - WARP_PAD, WARP_PAD : warped.shape[1] - WARP_PAD]


def build_model_config(args) -> tuple[list[str], list[float] | None]:
    model = args.model or DEFAULT_MODEL
    ensemble_models = args.ensemble_model
    weights = args.ensemble_weight
    if ensemble_models is None:
        ensemble_models = DEFAULT_ENSEMBLE_MODELS
    if weights is None:
        weights = DEFAULT_MODEL_WEIGHTS if ensemble_models else None
    models = [model, *ensemble_models]
    if weights is not None and len(weights) != len(models):
        raise ValueError("--ensemble-weight 数量必须等于主模型 + ensemble 模型总数")
    return models, weights


def output_path(base_dir: Path, prefix: str, suffix: str, override: str | None) -> Path:
    if override:
        return Path(override)
    return base_dir / f"{prefix}_{suffix}"


def fen_with_side(fen: str, side_to_move: str) -> str:
    return f"{fen} {SIDE_TO_FEN_TOKEN[side_to_move]} - - 0 1"


def fen_to_layout(fen: str) -> list[list[str | None]]:
    board_fen = fen.split()[0]
    rows = board_fen.split("/")
    if len(rows) != 10:
        raise ValueError(f"FEN 应包含 10 行: {fen}")

    layout = []
    for row in rows:
        cells: list[str | None] = []
        for char in row:
            if char.isdigit():
                cells.extend([None] * int(char))
            elif char in FEN_TO_PIECE:
                cells.append(FEN_TO_PIECE[char])
            else:
                raise ValueError(f"FEN 包含未知棋子字符 `{char}`: {fen}")
        if len(cells) != 9:
            raise ValueError(f"FEN 每行应展开为 9 格，实际为 {len(cells)}: {row}")
        layout.append(cells)
    return layout


def save_rendered_board(
    fen: str,
    path: Path,
    style: str,
    scale: int,
    orientation: str,
) -> None:
    layout = fen_to_layout(fen)
    if orientation == "red_top":
        layout = rotate_layout(layout)
    path.parent.mkdir(parents=True, exist_ok=True)
    render_board(layout, style=style, scale=scale).save(path)


def main():
    parser = argparse.ArgumentParser(
        description="从天天象棋客户端截图完整棋盘，并用当前模型融合输出规范 FEN。"
    )
    parser.add_argument("--title", default="天天象棋", help="窗口标题关键字")
    parser.add_argument("--hwnd", help="窗口句柄，支持十进制或 0x 十六进制")
    parser.add_argument("--image", help="离线图片模式：跳过窗口截图，直接处理该图片")
    parser.add_argument("--out-dir", default="output/qqchess_live", help="输出目录")
    parser.add_argument("--prefix", help="输出文件名前缀，默认使用时间戳")
    parser.add_argument("--full-out", help="完整窗口截图输出路径")
    parser.add_argument("--board-out", help="完整棋盘图输出路径")
    parser.add_argument("--render-out", help="根据最终 FEN 重新渲染的棋盘图输出路径")
    parser.add_argument(
        "--render-style",
        default="screen",
        choices=["classic", "wood", "light_wood", "plastic", "cloth_red", "light_cloth", "screen"],
        help="FEN 渲染棋盘样式",
    )
    parser.add_argument("--render-scale", type=int, default=2, help="FEN 渲染棋盘缩放倍数")
    parser.add_argument(
        "--render-orientation",
        choices=["red_bottom", "red_top"],
        default="red_bottom",
        help="FEN 渲染图方向；默认按规范方向红方在下",
    )
    parser.add_argument("--visualize-dir", help="保存 pipeline 可视化产物目录")
    parser.add_argument("--debug-dir", help="保存 pipeline 调试产物目录")
    parser.add_argument(
        "--client-crop",
        nargs=4,
        type=int,
        metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
        help="手动棋盘裁剪框，坐标相对客户端区域左上角；不传则自动检测棋盘",
    )
    parser.add_argument("--min-board-confidence", type=float, default=0.22)
    parser.add_argument("--no-foreground", action="store_true", help="截图前不置顶窗口")
    parser.add_argument("--model", help="主模型权重，默认使用当前最佳融合主模型")
    parser.add_argument(
        "--ensemble-model",
        action="append",
        default=None,
        help="额外融合模型；不传时默认使用 v5/v6/v8",
    )
    parser.add_argument(
        "--ensemble-weight",
        action="append",
        type=float,
        default=None,
        help="融合权重；不传时默认使用 0.44/0.03/0.36/0.17",
    )
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--backbone", default="mobilenet_v3_small")
    parser.add_argument(
        "--side-to-move",
        choices=["red", "black"],
        default="red",
        help="输出 FEN 的行棋方标识：red=红先(w)，black=黑先(b)",
    )
    add_prior_level(parser)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    prefix = args.prefix or datetime.now().strftime("qqchess_%Y%m%d_%H%M%S")
    full_out = output_path(out_dir, prefix, "window.png", args.full_out)
    board_out = output_path(out_dir, prefix, "board.png", args.board_out)
    render_out = output_path(out_dir, prefix, "fen_board.png", args.render_out)

    make_dpi_aware()
    hwnd = None
    title = ""
    if args.image:
        source_rgb = load_image(Path(args.image))
        save_rgb(full_out, source_rgb)
    else:
        if user32 is None:
            raise RuntimeError("客户端截图只支持 Windows；非 Windows 请使用 --image 离线模式")
        if args.hwnd:
            hwnd = int(args.hwnd, 0)
            title = window_title(hwnd)
        else:
            hwnd, title = find_window(args.title)
        source_rgb = capture_window(hwnd, args.no_foreground)
        save_rgb(full_out, source_rgb)

    if args.client_crop:
        if hwnd is None:
            raise ValueError("--client-crop 只能用于窗口截图模式")
        board_rgb = crop_client_area(source_rgb, hwnd, args.client_crop)
        inference_rgb = board_rgb
    else:
        board_rgb = extract_board(source_rgb, args.min_board_confidence)
        inference_rgb = source_rgb
    save_rgb(board_out, board_rgb)

    model_paths, model_weights = build_model_config(args)
    pipeline = Pipeline(
        model_paths,
        device=args.device,
        backbone=args.backbone,
        model_weights=model_weights,
        prior_level=args.prior_level,
        min_board_confidence=args.min_board_confidence,
    )
    analysis = pipeline.analyze(
        inference_rgb,
        visualize_dir=args.visualize_dir,
        debug_dir=args.debug_dir,
    )
    extended_fen = fen_with_side(analysis.fen, args.side_to_move)
    save_rendered_board(
        analysis.fen,
        render_out,
        style=args.render_style,
        scale=args.render_scale,
        orientation=args.render_orientation,
    )

    print(f"window_title={title}" if title else "window_title=")
    if hwnd is not None:
        print(f"hwnd=0x{hwnd:X}")
    print(f"full_image={full_out}")
    print(f"board_image={board_out}")
    print(f"rendered_board={render_out}")
    print(f"inference_image={'board_image' if args.client_crop else 'full_image'}")
    print(f"fen={analysis.fen}")
    print(f"prior_level={args.prior_level}")
    print(f"side_to_move={SIDE_TO_LABEL[args.side_to_move]}")
    print(f"fen_with_side={extended_fen}")
    print(f"raw_fen={analysis.raw_fen}")
    print(f"orientation={analysis.orientation}")
    print(f"board_confidence={analysis.board_confidence:.3f}")
    print(f"grid_confidence={analysis.grid_confidence:.3f}")
    print("warnings=" + ",".join(warning.code for warning in analysis.warnings))


if __name__ == "__main__":
    main()
