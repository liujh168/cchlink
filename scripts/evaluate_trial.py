"""Compare frozen model configurations on checksum-pinned, labeled trial images."""

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.capture_qqchess_fen import (
    DEFAULT_ENSEMBLE_MODELS,
    DEFAULT_MODEL,
    DEFAULT_MODEL_WEIGHTS,
)
from scripts.compare_theone import intersections, score
from src.pipeline import Pipeline
from src.recognition.theone import TheOne


def prepare(rows, fetch):
    known = {
        hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (ROOT / "evaluation/real_images").iterdir()
        if p.is_file()
    }
    for row in rows:
        intersections(row["expected_fen"])
        digest = row["sha256"]
        if digest in known:
            raise ValueError(f"重复样本 {row['path']}")
        known.add(digest)
        path = ROOT / row["path"]
        if not path.exists() and fetch:
            with urlopen(row["source_url"], timeout=90) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"下载内容与清单不符 {path}")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"文件与清单不符 {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "evaluation/external_trial.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "evaluation/external_trial.json")
    parser.add_argument("--fetch", action="store_true", help="下载缺少的图片并校验 SHA-256")
    args = parser.parse_args()
    with args.manifest.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    prepare(rows, args.fetch)
    local = Pipeline(
        [str(ROOT / name) for name in [DEFAULT_MODEL, *DEFAULT_ENSEMBLE_MODELS]],
        device="cuda" if torch.cuda.is_available() else "cpu",
        model_weights=DEFAULT_MODEL_WEIGHTS,
        prior_level=2,
    )
    onnx = TheOne()
    totals = defaultdict(Counter)
    groups = defaultdict(lambda: defaultdict(Counter))
    images = []
    for row in rows:
        with Image.open(ROOT / row["path"]) as image:
            rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
        expected = intersections(row["expected_fen"])
        results = {}
        for backend in ("cchlink_L2", "onnx_reference", "onnx_centered"):
            try:
                if backend == "cchlink_L2":
                    symbols = intersections(local.analyze(rgb).fen)
                else:
                    onnx.reference_center = backend == "onnx_reference"
                    symbols = onnx.read(rgb).symbols
            except (ValueError, RuntimeError) as exc:
                counts = dict(boards=1, rejected=1, unscored_cells=90, correct=0, exact=0)
                results[backend] = dict(error=str(exc), **counts)
            else:
                counts = dict(boards=1, **score(symbols, expected))
                results[backend] = dict(symbols=symbols, **counts)
            totals[backend].update(counts)
            groups[row["group"]][backend].update(counts)
        images.append(dict(path=row["path"], results=results))
    report = dict(totals=totals, groups=groups, images=images)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
