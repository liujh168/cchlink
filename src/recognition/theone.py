"""Two-stage TheOne1006 ONNX inference for RGB photos."""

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
    return session.run(None, {session.get_inputs()[0].name: batch})


class TheOne:
    def __init__(self, directory=MODEL_DIR, *, reference_center=True):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        args = dict(sess_options=options, providers=["CPUExecutionProvider"])
        self.pose = ort.InferenceSession(str(directory / POSE), **args)
        self.layout = ort.InferenceSession(str(directory / LAYOUT), **args)
        self.reference_center = reference_center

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
