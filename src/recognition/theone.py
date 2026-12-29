"""Two-stage TheOne1006 ONNX inference for RGB photos."""

import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.fen.fen_builder import EMPTY_IDX, FEN_TO_IDX, build_fen
from src.fen.rules import detect_orientation

MODEL_DIR = Path(__file__).resolve().parents[2] / "data/models/theone1006"
POSE = "4_v6-0301.onnx"
LAYOUT = "nano_v3-0319.onnx"
LABELS = np.array(list(".xKABNRCPkabnrcp"))
CUDA_EP = "CUDAExecutionProvider"
CPU_EP = "CPUExecutionProvider"
logger = logging.getLogger(__name__)


@dataclass
class BoardRead:
    corners: np.ndarray  # clockwise, beginning with the model's A0
    rectified: np.ndarray
    symbols: str  # normalized 90 intersections; x denotes unknown
    fen: str | None
    raw_symbols: str


def _infer(session, rgb):
    normalized = (rgb - np.array([123.675, 116.28, 103.53])) / [58.395, 57.12, 57.375]
    batch = np.ascontiguousarray(normalized.transpose(2, 0, 1)[None], dtype=np.float32)
    inputs = {session.get_inputs()[0].name: batch}
    try:
        return session.run(None, inputs)
    except Exception as exc:
        # Some CUDA failures surface only on the first run, outside ORT's EPFail retry.
        if CUDA_EP not in session.get_providers():
            raise
        logger.warning("ONNX CUDA 推理失败，切换到 CPU 重试：%s", exc)
        session.set_providers([CPU_EP])
        return session.run(None, inputs)


class TheOne:
    def __init__(self, directory=MODEL_DIR, *, reference_center=True, device=None):
        import onnxruntime as ort

        if device not in (None, "cpu", "cuda"):
            raise ValueError("device 必须是 cpu、cuda 或 None")
        use_cuda = device != "cpu" and CUDA_EP in ort.get_available_providers()
        if use_cuda and sys.platform == "win32":
            # Load the CUDA and cuDNN DLLs bundled with PyTorch before creating sessions.
            import torch  # noqa: F401

        options = ort.SessionOptions()
        options.intra_op_num_threads = 4

        def open_session(name):
            path = str(directory / name)
            if use_cuda:
                try:
                    return ort.InferenceSession(
                        path, sess_options=options, providers=[CUDA_EP, CPU_EP]
                    )
                except Exception as exc:
                    logger.warning("%s 初始化 CUDA 失败，改用 CPU：%s", name, exc)
            return ort.InferenceSession(path, sess_options=options, providers=[CPU_EP])

        self.pose = open_session(POSE)
        self.layout = open_session(LAYOUT)
        self.reference_center = reference_center

    @property
    def devices(self):
        """Read both sessions after inference, including any automatic provider fallback."""
        return tuple(
            "CUDA" if CUDA_EP in session.get_providers() else "CPU"
            for session in (self.pose, self.layout)
        )

    def locate(self, rgb):
        h, w = rgb.shape[:2]
        # The reference Space passes shape[:2] as bbox x2,y2 (height, width).
        # Preserve that convention in the baseline, including on non-square photos.
        center = np.array([h, w] if self.reference_center else [w, h]) / 2
        scale = 256 / (1.25 * max(w, h))
        matrix = np.array(
            [[scale, 0, 128 - center[0] * scale], [0, scale, 128 - center[1] * scale]]
        )
        x, y = _infer(self.pose, cv2.warpAffine(rgb, matrix, (256, 256)))
        points = np.stack([x[0].argmax(1), y[0].argmax(1)], axis=1) / 2
        return ((points - 128) / scale + center)[[0, 1, 3, 2]].astype(np.float32)

    def read(self, rgb, corners=None):
        if corners is None:
            corners = self.locate(rgb)
        corners = np.array(corners, dtype=np.float32)
        if not cv2.isContourConvex(corners) or abs(cv2.contourArea(corners)) < 4:
            raise ValueError("无法确定有效的棋盘四角")
        destination = np.float32([[50, 50], [400, 50], [400, 450], [50, 450]])
        transform = cv2.getPerspectiveTransform(corners, destination)
        board = cv2.warpPerspective(rgb, transform, (450, 500))
        crop = cv2.resize(board[25:475, 25:425], (280, 315))
        (scores,) = _infer(self.layout, crop)
        raw = "".join(LABELS[scores.reshape(90, 16).argmax(1)])
        ids = [FEN_TO_IDX.get(s, EMPTY_IDX) for s in raw]
        symbols = raw
        if detect_orientation(ids) == "red_top":
            symbols = raw[::-1]
            ids.reverse()
        return BoardRead(corners, board, symbols, None if "x" in symbols else build_fen(ids), raw)
