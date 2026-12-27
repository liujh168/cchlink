from types import SimpleNamespace

import numpy as np

from scripts import evaluate_stages


def test_prior_level_and_non_initial_metrics_include_failed_images(tmp_path, monkeypatch):
    empty = "9/9/9/9/9/9/9/9/9/9"
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "path,expected_fen,style,layout_type\n"
        f"initial.png,{empty},wood,initial\n"
        f"empty.png,{empty},plastic,empty\n"
        f"missing.png,{empty},screen,midgame\n",
        encoding="utf-8",
    )

    def pipeline(*args, prior_level, **kwargs):
        assert prior_level == 0
        return SimpleNamespace(analyze=lambda image: SimpleNamespace(fen=empty))

    def read_image(path):
        return None if path.endswith("missing.png") else np.zeros((3, 3, 3), dtype=np.uint8)

    monkeypatch.setattr(evaluate_stages, "Pipeline", pipeline)
    monkeypatch.setattr(evaluate_stages.cv2, "imread", read_image)
    monkeypatch.setattr(evaluate_stages, "detect_board", lambda *args, **kwargs: None)
    report = evaluate_stages.evaluate_manifest("unused.pth", manifest, prior_level=0)

    assert report["prior_level"] == 0
    assert report["overall"]["count"] == 3
    assert report["non_initial"]["count"] == 2
    assert report["non_initial"]["cell_accuracy"] == 0.5
    assert report["non_initial"]["exact_rate"] == 0.5
    assert report["by_style"]["screen"]["count"] == 1
    assert report["by_style"]["screen"]["exact"] == 0
