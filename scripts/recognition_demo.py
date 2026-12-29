"""浏览器中的本地棋盘图识别演示。"""

import argparse
import base64
import io
import json
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from time import perf_counter

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.capture_qqchess_fen import (
    DEFAULT_ENSEMBLE_MODELS,
    DEFAULT_MODEL,
    DEFAULT_MODEL_WEIGHTS,
    FEN_TO_PIECE,
)
from scripts.generate_board import render_board
from src.artifacts import render_original_overlay
from src.fen.fen_builder import EMPTY_IDX, FEN_TO_IDX, IDX_TO_FEN, parse_fen
from src.fen.rules import detect_orientation
from src.pipeline import Pipeline
from src.preprocess.perspective import WARP_PAD, warp_board
from src.recognition.theone import LAYOUT, MODEL_DIR, POSE, TheOne
from src.standard_board import STANDARD_INITIAL_FEN

SAMPLES = [
    "real_001_wood_initial_red_bottom.jpg",
    "real_022_screen_midgame_red_top.png",
    "real_011_screen_endgame_red_bottom_01.png",
]
ASSETS = {
    "/": ("recognition_demo.html", "text/html; charset=utf-8"),
    "/recognition_demo.css": ("recognition_demo.css", "text/css; charset=utf-8"),
    "/recognition_demo.js": ("recognition_demo.js", "text/javascript; charset=utf-8"),
    "/board_state.js": ("board_state.js", "text/javascript; charset=utf-8"),
}


def image_url(image):
    picture = image if isinstance(image, Image.Image) else Image.fromarray(image)
    picture.thumbnail((1200, 1200))
    buffer = io.BytesIO()
    picture.save(buffer, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def render_symbols(image_symbols):
    """按原图的交点顺序摆子，保留正立的棋子文字。"""
    pieces = [None if s == "." else FEN_TO_PIECE[s] for s in image_symbols]
    return render_board([pieces[i : i + 9] for i in range(0, 90, 9)], scale=2)


def photo_orientation(result, rectified):
    """开局模板大量补子时，原始预测中的假将帅可能指向错误的一侧。"""
    orientation = result.orientation
    if (
        orientation == "unknown"
        or result.fen != STANDARD_INITIAL_FEN
        or len(result.corrections) < 16  # 更正数不足开局棋子数的一半
    ):
        return orientation

    # 排除宽度超过一个棋位的连续红色背景或横幅，再检查红字是否横跨各路。
    red, green, blue = cv2.split(rectified)
    saturated_red = cv2.inRange(cv2.subtract(red, cv2.max(green, blue)), 90, 255)
    one_file = np.ones((1, rectified.shape[1] // 9), dtype=np.uint8)
    ink = cv2.morphologyEx(saturated_red, cv2.MORPH_TOPHAT, one_file) > 0
    top, bottom = np.array_split(ink, 2)
    other, current = (top, bottom) if orientation == "red_bottom" else (bottom, top)
    if other.mean() > 4 * current.mean() and all(
        band.mean() > 0.01 for band in np.array_split(other, 3, axis=1)
    ):
        return "red_top" if orientation == "red_bottom" else "red_bottom"
    return orientation


def recognize(image, pipeline):
    start = perf_counter()
    result = pipeline.analyze(image)

    rectified = warp_board(image, np.asarray(result.corners, dtype=np.float32))
    rectified = rectified[WARP_PAD:-WARP_PAD, WARP_PAD:-WARP_PAD]
    # The pipeline records grid positions in the normalized board. The photo crop
    # must undo that transform, even when the opening heuristic revises orientation.
    rows, cols = result.row_positions, result.col_positions
    if result.orientation == "red_top":
        rows = [rectified.shape[0] - 1 - y for y in reversed(rows)]
        cols = [rectified.shape[1] - 1 - x for x in reversed(cols)]
    symbols = "".join(IDX_TO_FEN[index] or "." for index in parse_fen(result.fen))
    orientation = photo_orientation(result, rectified)
    image_symbols = symbols[::-1] if orientation == "red_top" else symbols
    layout = render_symbols(image_symbols)
    original = render_original_overlay(image, result)
    status = (
        f"用时 {perf_counter() - start:.2f} 秒　·　"
        f"棋盘置信度 {result.board_confidence:.2f}　·　网格置信度 {result.grid_confidence:.2f}"
    )
    if orientation == "unknown":
        status += "\n原图朝向未能确定，请核对局面方向。"
    elif orientation != result.orientation:
        status += "\n已根据开局棋子的颜色调整朝向，请核对。"
    for warning in result.warnings:
        status += f"\n{warning.message}"
    return dict(
        original=image_url(original),
        rectified=image_url(rectified),
        grid={"rows": rows, "cols": cols},
        layout=image_url(layout),
        fen=result.fen,
        symbols=symbols,
        image_symbols=image_symbols,
        orientation=orientation,
        status=status,
    )


def recognize_theone(image, model):
    start = perf_counter()
    result = model.read(image)
    elapsed_ms = round((perf_counter() - start) * 1000)
    pose_device, layout_device = model.devices
    original = image.copy()
    cv2.polylines(original, [result.corners.astype(np.int32)], True, (0, 220, 0), 3)
    # ONNX 四角从模型的 A0 起算，首边可能在照片下方。raw_symbols 与校正图
    # 同向，尚未经过 read() 末尾的 FEN 规范化，因此只需还原四角导致的旋转。
    inverted = result.corners[:2, 1].sum() > result.corners[2:, 1].sum()
    image_symbols = result.raw_symbols[::-1] if inverted else result.raw_symbols
    orientation = detect_orientation([FEN_TO_IDX.get(s, EMPTY_IDX) for s in image_symbols])
    rectified = cv2.rotate(result.rectified, cv2.ROTATE_180) if inverted else result.rectified
    # The ONNX destination rectangle spans (50, 50) to (400, 450).
    rows = np.linspace(50, 450, 10)
    cols = np.linspace(50, 400, 9)
    if inverted:
        rows = rectified.shape[0] - 1 - rows[::-1]
        cols = rectified.shape[1] - 1 - cols[::-1]
    status = f"TheOne1006 ONNX · 定位 {pose_device} · 棋子识别 {layout_device} · {elapsed_ms} ms"
    if orientation == "unknown":
        status += "\n原图朝向未能确定，请核对局面方向。"
    if result.fen:
        layout = render_symbols(image_symbols)
    else:
        layout = rectified.copy()
        for i, symbol in enumerate(image_symbols):
            if symbol == "x":
                row, col = divmod(i, 9)
                point = (round(cols[col]), round(rows[row]))
                cv2.circle(layout, point, 16, (220, 40, 40), 3)
        status += f" · {result.symbols.count('x')} 个交点待确认，已圈出；暂缺完整 FEN。"
    return dict(
        original=image_url(original),
        rectified=image_url(rectified),
        grid={"rows": rows.tolist(), "cols": cols.tolist()},
        layout=image_url(layout),
        fen=result.fen or "",
        device=pose_device if pose_device == layout_device else "CUDA + CPU",
        elapsed_ms=elapsed_ms,
        symbols=result.symbols,
        image_symbols=image_symbols,
        orientation=orientation,
        status=status,
    )


def handler_for(pipeline, *, device=None):
    lock = Lock()
    theone = None
    samples = {
        f"/sample/{i}": ROOT / "evaluation/real_images" / name for i, name in enumerate(SAMPLES)
    }

    class DemoHandler(BaseHTTPRequestHandler):
        def respond(self, code, content, mime):
            self.send_response(code)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            route = self.path.partition("?")[0]
            if route == "/favicon.ico":
                self.send_response(HTTPStatus.NO_CONTENT)
                self.end_headers()
                return
            if route in ASSETS:
                name, mime = ASSETS[route]
                path = Path(__file__).with_name(name)
            elif route in samples:
                path = samples[route]
                mime = "image/png" if path.suffix == ".png" else "image/jpeg"
            else:
                return self.send_error(404)
            try:
                content = path.read_bytes()
            except FileNotFoundError:
                return self.send_error(404)
            except OSError:
                return self.send_error(500)
            self.respond(200, content, mime)

        def do_POST(self):
            nonlocal theone
            if self.path != "/recognize":
                return self.send_error(404)
            try:
                size = int(self.headers.get("Content-Length", 0))
            except ValueError:
                error = json.dumps({"error": "图片长度无效，请重新选择图片。"})
                return self.respond(400, error.encode(), "application/json")
            try:
                if not 0 < size <= 20 * 1024**2:
                    raise ValueError("请选择 20 MB 以内的图片")
                with Image.open(io.BytesIO(self.rfile.read(size))) as photo:
                    if photo.width * photo.height > 32_000_000:
                        raise ValueError("图片超过 3200 万像素，请缩小后重试")
                    image = np.asarray(ImageOps.exif_transpose(photo).convert("RGB"))
                with lock:
                    backend = self.headers.get("X-Backend", "cchlink")
                    if backend == "theone":
                        if theone is None:
                            if not all((MODEL_DIR / p).is_file() for p in (POSE, LAYOUT)):
                                raise ValueError("缺少 ONNX 权重，请按 README 的说明下载")
                            try:
                                theone = TheOne(device=device)
                            except ImportError as exc:
                                raise ValueError('请安装可选依赖 pip install -e ".[onnx]"') from exc
                        payload = recognize_theone(image, theone)
                    elif backend == "cchlink":
                        payload = recognize(image, pipeline)
                    else:
                        raise ValueError("未知识别后端")
                code = HTTPStatus.OK
            except (OSError, Image.DecompressionBombError):
                code, payload = 400, {"error": "无法读取图片，请换一张清晰的 JPG 或 PNG。"}
            except (ValueError, RuntimeError) as exc:
                code, payload = 422, {"error": str(exc)}
            except cv2.error:
                code, payload = 422, {"error": "无法处理棋盘图像，请换一张清晰的图片。"}
            self.respond(code, json.dumps(payload).encode(), "application/json")

    return DemoHandler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="指定单个权重，默认使用项目四模型融合")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--device", choices=["cpu", "cuda"])
    args = parser.parse_args()
    paths = (
        [args.model]
        if args.model
        else [ROOT / name for name in [DEFAULT_MODEL, *DEFAULT_ENSEMBLE_MODELS]]
    )
    for path in paths:
        if not path.is_file():
            parser.error(f"找不到权重 {path}，可用 --model 指定已有 .pth 文件")
    device = "cuda" if args.device != "cpu" and torch.cuda.is_available() else "cpu"
    pipeline = Pipeline(
        [str(path) for path in paths],
        device=device,
        model_weights=None if args.model else DEFAULT_MODEL_WEIGHTS,
    )
    handler = handler_for(pipeline, device=args.device)
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        print(f"http://127.0.0.1:{server.server_port} (cchlink: {device})", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
