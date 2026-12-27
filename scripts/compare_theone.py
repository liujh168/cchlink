"""Run paired automatic and visually annotated corner experiments."""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.capture_qqchess_fen import (
    DEFAULT_ENSEMBLE_MODELS,
    DEFAULT_MODEL,
    DEFAULT_MODEL_WEIGHTS,
)
from src.fen.fen_builder import IDX_TO_FEN, parse_fen
from src.geometry import (
    BOARD_HEIGHT,
    BOARD_WIDTH,
    extract_intersection_patches,
    ideal_grid_positions,
)
from src.pipeline import Pipeline
from src.preprocess.board_detector import BoardDetection
from src.recognition.theone import TheOne
from src.segmentation.grid_splitter import GridDetection


def intersections(fen):
    return "".join(IDX_TO_FEN[i] or "." for i in parse_fen(fen))


def score(actual, expected):
    counts = Counter()
    for a, b in zip(actual, expected, strict=True):
        if a == b:
            counts["correct"] += 1
        elif a == "x":
            counts["unknown"] += 1
        elif a == ".":
            counts["missing"] += 1
        elif b == ".":
            counts["extra"] += 1
        else:
            counts["wrong_piece"] += 1
    return dict(counts, exact=int(actual == expected))


class CornerExperiment(Pipeline):
    manual = None

    def _extract(self, image):
        if self.manual is None:
            return super()._extract(image)
        rows, cols = ideal_grid_positions(BOARD_WIDTH, BOARD_HEIGHT)
        left, right = cols[0], cols[-1]
        top, bottom = rows[0], rows[-1]
        target = np.float32([[left, top], [right, top], [right, bottom], [left, bottom]])
        matrix = cv2.getPerspectiveTransform(self.manual, target)
        board = cv2.warpPerspective(image, matrix, (BOARD_WIDTH, BOARD_HEIGHT))
        return (
            BoardDetection(self.manual, 1, 1),
            GridDetection(rows, cols, 1),
            board,
            extract_intersection_patches(board, rows, cols),
        )


def main():
    evaluation = ROOT / "evaluation"
    manual = json.loads((evaluation / "manual_intersections.json").read_text())["points"]
    theone = TheOne()
    local = CornerExperiment(
        [str(ROOT / p) for p in [DEFAULT_MODEL, *DEFAULT_ENSEMBLE_MODELS]],
        device="cuda" if torch.cuda.is_available() else "cpu",
        model_weights=DEFAULT_MODEL_WEIGHTS,
    )
    with (evaluation / "real_manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        manifest = list(csv.DictReader(f))
    rows = []
    totals = {}
    for entry in manifest:
        path = ROOT / entry["path"]
        rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        expected = intersections(entry["expected_fen"])
        row = dict(path=entry["path"], expected_fen=entry["expected_fen"], results={})

        def record(key, symbols, **details):
            metrics = score(symbols, expected)
            row["results"][key] = dict(symbols=symbols, **details, **metrics)
            totals.setdefault(key, Counter()).update(dict(boards=1, **metrics))

        local.manual = None
        corners = theone.locate(rgb)
        key = path.stem[:8]
        for mode in ["auto", "manual"]:
            if mode == "manual":
                if key not in manual:
                    continue
                local.manual = np.float32(manual[key]) * np.float32(rgb.shape[1::-1]) / 240
                # Fix locations only; retain the closest cyclic ordering to the auto detection.
                rotations = [np.roll(local.manual, shift, axis=0) for shift in range(4)]
                corners = min(rotations, key=lambda p: np.square(p - corners).sum())
            for level in [0, 2]:
                local.prior_level = level
                fen = local.analyze(rgb).fen
                record(f"{mode}_L{level}", intersections(fen), fen=fen)
            try:
                prediction = theone.read(rgb, corners)
            except ValueError as exc:
                record(f"{mode}_onnx", "x" * 90, error=str(exc))
            else:
                record(
                    f"{mode}_onnx",
                    prediction.symbols,
                    fen=prediction.fen,
                    corners=corners.tolist(),
                    raw=prediction.raw_symbols,
                )
        rows.append(row)
    report = dict(totals=totals, images=rows)
    (evaluation / "comparison_theone.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
