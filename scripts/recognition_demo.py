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
    fen_to_layout,
)
from scripts.generate_board import render_board
from src.artifacts import render_original_overlay
from src.fen.fen_builder import IDX_TO_FEN
from src.pipeline import Pipeline
from src.preprocess.perspective import WARP_PAD, warp_board
from src.recognition.theone import LAYOUT, MODEL_DIR, POSE, TheOne

SAMPLES = [
    "real_001_wood_initial_red_bottom.jpg",
    "real_022_screen_midgame_red_top.png",
    "real_011_screen_endgame_red_bottom_01.png",
]


def image_url(image):
    picture = image if isinstance(image, Image.Image) else Image.fromarray(image)
    picture.thumbnail((1200, 1200))
    buffer = io.BytesIO()
    picture.save(buffer, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def recognize(image, pipeline):
    start = perf_counter()
    result = pipeline.analyze(image)

    rectified = warp_board(image, np.asarray(result.corners, dtype=np.float32))
    rectified = rectified[WARP_PAD:-WARP_PAD, WARP_PAD:-WARP_PAD]
    layout = render_board(fen_to_layout(result.fen), scale=2)
    original = render_original_overlay(image, result)
    status = (
        f"用时 {perf_counter() - start:.2f} 秒　·　"
        f"棋盘置信度 {result.board_confidence:.2f}　·　网格置信度 {result.grid_confidence:.2f}"
    )
    if result.orientation == "unknown":
        status += "\n原图朝向未能确定，请核对局面方向。"
    for warning in result.warnings:
        status += f"\n{warning.message}"
    return dict(
        original=image_url(original),
        rectified=image_url(rectified),
        layout=image_url(layout),
        fen=result.fen,
        symbols="".join(IDX_TO_FEN[cell.prediction] or "." for cell in result.cells),
        status=status,
    )


def recognize_theone(image, model):
    start = perf_counter()
    result = model.read(image)
    original = image.copy()
    cv2.polylines(original, [result.corners.astype(np.int32)], True, (0, 220, 0), 3)
    status = f"TheOne1006 ONNX · {perf_counter() - start:.2f} 秒"
    if result.fen:
        layout = render_board(fen_to_layout(result.fen), scale=2)
    else:
        layout = result.rectified.copy()
        for i, symbol in enumerate(result.raw_symbols):
            if symbol == "x":
                row, col = divmod(i, 9)
                point = (round(50 + col * 350 / 8), round(50 + row * 400 / 9))
                cv2.circle(layout, point, 16, (220, 40, 40), 3)
        status += f" · {result.symbols.count('x')} 个交点待确认，已圈出；暂缺完整 FEN。"
    return dict(
        original=image_url(original),
        rectified=image_url(result.rectified),
        layout=image_url(layout),
        fen=result.fen or "",
        symbols=result.symbols,
        status=status,
    )


def handler_for(pipeline):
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
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            if self.path == "/":
                page = Path(__file__).with_suffix(".html")
                self.respond(200, page.read_bytes(), "text/html; charset=utf-8")
            elif self.path in samples and samples[self.path].is_file():
                path = samples[self.path]
                mime = "image/png" if path.suffix == ".png" else "image/jpeg"
                self.respond(200, path.read_bytes(), mime)
            else:
                self.send_error(404)

        def do_POST(self):
            nonlocal theone
            if self.path != "/recognize":
                return self.send_error(404)
            try:
                size = int(self.headers.get("Content-Length", 0))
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
                                theone = TheOne()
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
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    pipeline = Pipeline(
        [str(path) for path in paths],
        device=device,
        model_weights=None if args.model else DEFAULT_MODEL_WEIGHTS,
    )
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler_for(pipeline)) as server:
        print(f"http://127.0.0.1:{server.server_port} ({device})", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
