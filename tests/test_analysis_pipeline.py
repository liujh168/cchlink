from types import SimpleNamespace

import numpy as np
import pytest

from src.fen.fen_builder import EMPTY_IDX
from src.pipeline import STANDARD_INITIAL_INDICES, Pipeline


class _Predictor:
    def __init__(self, predictions, confidences):
        self.predictions = predictions
        self.confidences = confidences

    def predict_batch(self, cells):
        return self.predictions, self.confidences


def _pipeline(predictions, confidences):
    pipeline = Pipeline.__new__(Pipeline)
    pipeline.predictor = _Predictor(predictions, confidences)
    pipeline.apply_rules = True
    pipeline.prior_level = 2
    detection = SimpleNamespace(confidence=0.9, corners=np.zeros((4, 2), dtype=np.float32))
    grid = SimpleNamespace(
        confidence=0.8,
        row_positions=list(range(10)),
        col_positions=list(range(9)),
    )
    board = np.zeros((10, 9, 3), dtype=np.uint8)
    cells = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(90)]
    pipeline._extract = lambda image: (detection, grid, board, cells)
    return pipeline


@pytest.mark.parametrize("level", [-1, 3, 1.5, True, "0"])
def test_invalid_prior_level_rejected_before_loading_model(level):
    with pytest.raises(ValueError, match="prior_level"):
        Pipeline("unused.pth", prior_level=level)


@pytest.mark.parametrize("level", [0, 1, 2, None])
def test_prior_order_and_default(monkeypatch, level):
    monkeypatch.setattr("src.pipeline.PiecePredictor", lambda *args, **kwargs: None)
    pipeline = Pipeline("unused.pth", **({} if level is None else {"prior_level": level}))
    pipeline._extract = _pipeline([], [])._extract
    pipeline._predict_cells = lambda *args: ([EMPTY_IDX] * 90, [0.99] * 90, None)
    general = ["initial_position", "visual_initial_position", "static_position_probability"]
    specific = [
        "dense_midgame_alignment",
        "dense_midgame_home_rank",
        "dense_midgame_shifted_home_rank",
        "live_qqchess_home_rank",
        "live_qqchess_sparse_home_rank",
        "live_qqchess_red_bottom_sparse_home_rank",
    ]
    calls = []

    def record(name):
        def prior(predictions, confidences, *args):
            calls.append(name)
            return predictions, confidences, []

        return prior

    for name in [*general, *specific, "sparse_endgame_identity"]:
        monkeypatch.setattr(pipeline, f"_apply_{name}_prior", record(name))
    monkeypatch.setattr(pipeline, "_calibrate_empty_predictions", record("calibration"))
    pipeline.analyze(None)
    expected = ["calibration"]
    if level != 0:
        expected.extend(general)
        if level in (2, None):
            expected.extend(specific)
        expected.append("sparse_endgame_identity")
    assert calls == expected


@pytest.mark.parametrize(
    "level, rules, corrected",
    [(0, True, False), (1, True, True), (2, True, True), (1, False, False)],
)
def test_level_zero_keeps_calibration_and_skips_rule_edits(level, rules, corrected):
    predictions = [EMPTY_IDX] * 90
    predictions[4], predictions[85], predictions[0], predictions[10] = 7, 0, 0, 3
    probabilities = np.eye(15)[predictions]
    probabilities[0, [0, 1]] = [0.1, 0.09]
    probabilities[10, [3, EMPTY_IDX]] = [0.48, 0.4]
    pipeline = _pipeline(predictions, probabilities.max(axis=1).tolist())
    pipeline.predictor.predict_batch_probabilities = lambda cells: probabilities
    pipeline.prior_level = level
    pipeline.apply_rules = rules

    result = pipeline.analyze(None)

    assert result.cells[10].raw_prediction == 3
    assert result.cells[10].prediction == EMPTY_IDX
    assert result.cells[0].prediction == (EMPTY_IDX if corrected else 0)
    assert len(result.corrections) == 1 + int(corrected)


def test_analyze_normalizes_direction_and_records_corrections():
    predictions = [14] * 90
    confidences = [0.99] * 90
    predictions[4] = 0
    predictions[85] = 7
    predictions[0] = 0
    confidences[0] = 0.1
    pipeline = _pipeline(predictions, confidences)

    result = pipeline.analyze(np.zeros((10, 9, 3), dtype=np.uint8))

    assert result.orientation == "red_top"
    assert result.raw_fen != result.fen
    assert result.corrections
    assert len(result.cells) == 90
    assert result.cells[89].raw_prediction != result.cells[89].prediction
    correction = result.corrections[0]
    corrected_cell = result.cells[correction.row * 9 + correction.col]
    assert corrected_cell.raw_prediction == correction.before
    assert corrected_cell.prediction == correction.after


def test_run_and_verbose_remain_compatible():
    predictions = [14] * 90
    predictions[4] = 7
    predictions[85] = 0
    pipeline = _pipeline(predictions, [0.99] * 90)
    image = np.zeros((10, 9, 3), dtype=np.uint8)

    assert isinstance(pipeline.run(image), str)
    verbose = pipeline.run_verbose(image)
    assert verbose["fen"] == pipeline.run(image)
    assert len(verbose["grid"]) == 10
    assert "warnings" in verbose


def test_analyze_writes_visualization_and_debug_independently(monkeypatch):
    predictions = [14] * 90
    predictions[4] = 7
    predictions[85] = 0
    pipeline = _pipeline(predictions, [0.99] * 90)
    calls = []
    monkeypatch.setattr("src.pipeline.save_visualizations", lambda *args: calls.append("visual"))
    monkeypatch.setattr("src.pipeline.save_debug_artifacts", lambda *args: calls.append("debug"))

    pipeline.analyze(
        np.zeros((10, 9, 3), dtype=np.uint8),
        visualize_dir="visual",
        debug_dir="debug",
    )

    assert calls == ["visual", "debug"]


def test_empty_calibration_rolls_back_low_margin_piece_predictions():
    pipeline = Pipeline.__new__(Pipeline)
    predictions = [14] * 90
    confidences = [0.99] * 90
    probabilities = np.zeros((90, 15), dtype=np.float32)
    probabilities[:, 14] = 0.99
    predictions[10] = 4
    confidences[10] = 0.45
    probabilities[10, 4] = 0.45
    probabilities[10, 14] = 0.30
    predictions[11] = 3
    confidences[11] = 0.80
    probabilities[11, 3] = 0.80
    probabilities[11, 14] = 0.15

    calibrated, calibrated_confidences, corrections = pipeline._calibrate_empty_predictions(
        predictions, confidences, probabilities
    )

    assert calibrated[10] == 14
    assert calibrated_confidences[10] == probabilities[10, 14]
    assert calibrated[11] == 3
    assert len(corrections) == 1
    assert corrections[0].reason == "低边际空位误报回退"


def test_initial_position_prior_fills_near_complete_initial_board():
    pipeline = Pipeline.__new__(Pipeline)
    predictions = STANDARD_INITIAL_INDICES.copy()
    confidences = [0.80] * 90
    missing_index = 0
    predictions[missing_index] = EMPTY_IDX
    confidences[missing_index] = 0.60
    probabilities = np.full((90, 15), 0.001, dtype=np.float32)
    for index, target in enumerate(STANDARD_INITIAL_INDICES):
        probabilities[index, target] = 0.99
    probabilities[missing_index, EMPTY_IDX] = 0.60
    probabilities[missing_index, STANDARD_INITIAL_INDICES[missing_index]] = 0.50

    corrected, corrected_confidences, corrections = pipeline._apply_initial_position_prior(
        predictions, confidences, probabilities
    )

    assert corrected == STANDARD_INITIAL_INDICES
    assert corrected_confidences[missing_index] == probabilities[
        missing_index, STANDARD_INITIAL_INDICES[missing_index]
    ]
    assert len(corrections) == 1
    assert corrections[0].reason == "近完整初始局模板补全"


def test_initial_position_prior_rejects_when_current_board_is_much_more_likely():
    pipeline = Pipeline.__new__(Pipeline)
    predictions = STANDARD_INITIAL_INDICES.copy()
    confidences = [0.80] * 90
    occupied_indices = [
        index for index, target in enumerate(STANDARD_INITIAL_INDICES) if target != EMPTY_IDX
    ]
    empty_indices = [
        index for index, target in enumerate(STANDARD_INITIAL_INDICES) if target == EMPTY_IDX
    ]
    wrong_occupied_indices = occupied_indices[:22]
    false_positive_indices = empty_indices[:58]
    for index in wrong_occupied_indices:
        predictions[index] = 4
    for index in false_positive_indices:
        predictions[index] = 4
    probabilities = np.full((90, 15), 0.001, dtype=np.float32)
    for index, target in enumerate(STANDARD_INITIAL_INDICES):
        probabilities[index, target] = 0.99
    for index in wrong_occupied_indices:
        probabilities[index, STANDARD_INITIAL_INDICES[index]] = 0.05
        probabilities[index, predictions[index]] = 0.99
    for index in false_positive_indices:
        probabilities[index, EMPTY_IDX] = 0.71
        probabilities[index, predictions[index]] = 0.99

    corrected, corrected_confidences, corrections = pipeline._apply_initial_position_prior(
        predictions, confidences, probabilities
    )

    assert corrected == predictions
    assert corrected_confidences == confidences
    assert corrections == []


def test_visual_initial_position_prior_fills_red_top_low_recall_board():
    pipeline = Pipeline.__new__(Pipeline)
    pipeline._red_pixel_fraction = lambda board: 0.30
    pipeline._visual_initial_occupied_hits = lambda board, rows, cols: 25
    predictions = [EMPTY_IDX] * 90
    confidences = [0.60] * 90
    probabilities = np.full((90, 15), 0.001, dtype=np.float32)
    for index, target in enumerate(STANDARD_INITIAL_INDICES):
        probabilities[index, target] = 0.40

    corrected, corrected_confidences, corrections = pipeline._apply_visual_initial_position_prior(
        predictions,
        confidences,
        probabilities,
        np.zeros((100, 100, 3), dtype=np.uint8),
        list(range(10)),
        list(range(9)),
        "red_top",
    )

    assert corrected == STANDARD_INITIAL_INDICES
    assert corrected_confidences[0] == probabilities[0, STANDARD_INITIAL_INDICES[0]]
    assert corrections
    assert corrections[0].reason == "瑙嗚鍒濆灞€鍗犱綅琛ュ叏"


def test_visual_initial_position_prior_rejects_without_red_piece_evidence():
    pipeline = Pipeline.__new__(Pipeline)
    pipeline._red_pixel_fraction = lambda board: 0.10
    pipeline._visual_initial_occupied_hits = lambda board, rows, cols: 30
    predictions = [EMPTY_IDX] * 90
    confidences = [0.60] * 90

    corrected, corrected_confidences, corrections = pipeline._apply_visual_initial_position_prior(
        predictions,
        confidences,
        None,
        np.zeros((100, 100, 3), dtype=np.uint8),
        list(range(10)),
        list(range(9)),
        "red_top",
    )

    assert corrected == predictions
    assert corrected_confidences == confidences
    assert corrections == []


def test_visual_initial_position_prior_fills_high_contrast_initial_board():
    pipeline = Pipeline.__new__(Pipeline)
    pipeline._red_pixel_fraction = lambda board: 0.0
    pipeline._mean_saturation = lambda board: 45.0
    pipeline._visual_initial_occupied_hits = lambda board, rows, cols: 31
    predictions = [EMPTY_IDX] * 90
    confidences = [0.60] * 90

    corrected, corrected_confidences, corrections = pipeline._apply_visual_initial_position_prior(
        predictions,
        confidences,
        None,
        np.zeros((100, 100, 3), dtype=np.uint8),
        list(range(10)),
        list(range(9)),
        "red_bottom",
    )

    assert corrected == STANDARD_INITIAL_INDICES
    assert corrected_confidences == confidences
    assert corrections


def test_static_position_prior_replaces_illegal_pawn_with_probable_elephant():
    pipeline = Pipeline.__new__(Pipeline)
    predictions = [EMPTY_IDX] * 90
    confidences = [0.99] * 90
    index = 2 * 9 + 8
    predictions[index] = 13
    confidences[index] = 0.62
    probabilities = np.full((90, 15), 0.001, dtype=np.float32)
    probabilities[:, EMPTY_IDX] = 0.99
    probabilities[index, 13] = 0.62
    probabilities[index, 9] = 0.24

    corrected, corrected_confidences, corrections = (
        pipeline._apply_static_position_probability_prior(
            predictions, confidences, probabilities
        )
    )

    assert corrected[index] == 9
    assert corrected_confidences[index] == probabilities[index, 9]
    assert len(corrections) == 1
    assert corrections[0].reason == "非法兵卒位置概率先验修正"


def test_static_position_prior_replaces_weak_pawn_on_elephant_point():
    pipeline = Pipeline.__new__(Pipeline)
    predictions = [EMPTY_IDX] * 90
    confidences = [0.99] * 90
    index = 4 * 9 + 6
    predictions[index] = 13
    confidences[index] = 0.43
    probabilities = np.full((90, 15), 0.001, dtype=np.float32)
    probabilities[:, EMPTY_IDX] = 0.99
    probabilities[index, 13] = 0.43
    probabilities[index, 9] = 0.31

    corrected, _, corrections = pipeline._apply_static_position_probability_prior(
        predictions, confidences, probabilities
    )

    assert corrected[index] == 9
    assert corrections


def test_dense_midgame_alignment_prior_repairs_cropped_red_top_board():
    pipeline = Pipeline.__new__(Pipeline)
    predictions = [EMPTY_IDX] * 90
    confidences = [0.60] * 90
    probabilities = np.full((90, 15), 0.001, dtype=np.float32)
    probabilities[:, EMPTY_IDX] = 0.90

    seeded_pieces = {
        0 * 9 + 4: 11,
        1 * 9 + 0: 5,
        1 * 9 + 4: 13,
        2 * 9 + 6: 9,
        2 * 9 + 8: 11,
        3 * 9 + 8: 3,
        4 * 9 + 1: 13,
        4 * 9 + 8: 6,
        5 * 9 + 0: 6,
        5 * 9 + 6: 6,
        6 * 9 + 1: 11,
        6 * 9 + 2: 11,
        7 * 9 + 1: 3,
        7 * 9 + 2: 4,
        7 * 9 + 4: 3,
        7 * 9 + 6: 5,
        7 * 9 + 7: 10,
        8 * 9 + 4: 1,
        9 * 9 + 2: 3,
        9 * 9 + 4: 3,
        9 * 9 + 6: 3,
    }
    for index, piece in seeded_pieces.items():
        predictions[index] = piece
        probabilities[index, piece] = 0.60

    probabilities[0 * 9 + 4, 7] = 0.26
    probabilities[9 * 9 + 4, 0] = 0.30
    probabilities[1 * 9 + 0, 5] = 0.86
    probabilities[1 * 9 + 4, 8] = 0.18
    probabilities[3 * 9 + 0, 13] = 0.04
    probabilities[3 * 9 + 4, 13] = 0.07
    probabilities[3 * 9 + 6, 13] = 0.14
    probabilities[4 * 9 + 1, 10] = 0.28
    probabilities[6 * 9 + 2, 12] = 0.33
    probabilities[3 * 9 + 8, 4] = 0.45
    probabilities[9 * 9 + 2, 2] = 0.12

    corrected, _, corrections = pipeline._apply_dense_midgame_alignment_prior(
        predictions, confidences, probabilities, "red_top"
    )

    assert corrected[0 * 9 + 4] == 7
    assert corrected[9 * 9 + 4] == 0
    assert corrected[1 * 9 + 0] == EMPTY_IDX
    assert corrected[2 * 9 + 0] == 5
    assert corrected[1 * 9 + 4] == 8
    assert corrected[3 * 9 + 0] == 13
    assert corrected[3 * 9 + 4] == 13
    assert corrected[3 * 9 + 6] == 13
    assert corrected[4 * 9 + 1] == 10
    assert corrected[6 * 9 + 2] == 12
    assert corrected[3 * 9 + 8] == 4
    assert corrected[7 * 9 + 4] == 2
    assert corrected[9 * 9 + 2] == 2
    assert corrections


def test_dense_midgame_alignment_prior_rejects_other_orientations():
    pipeline = Pipeline.__new__(Pipeline)
    predictions = [EMPTY_IDX] * 90
    confidences = [0.60] * 90
    probabilities = np.full((90, 15), 0.001, dtype=np.float32)
    probabilities[:, EMPTY_IDX] = 0.90
    for index in range(20):
        predictions[index] = 3
        probabilities[index, 3] = 0.60
    predictions[0] = 11
    probabilities[0, 7] = 0.30
    predictions[9 * 9 + 4] = 3
    probabilities[9 * 9 + 4, 0] = 0.30

    corrected, corrected_confidences, corrections = pipeline._apply_dense_midgame_alignment_prior(
        predictions, confidences, probabilities, "red_bottom"
    )

    assert corrected == predictions
    assert corrected_confidences == confidences
    assert corrections == []


def test_dense_midgame_home_rank_prior_repairs_clipped_home_rank_board():
    pipeline = Pipeline.__new__(Pipeline)
    predictions = [EMPTY_IDX] * 90
    confidences = [0.60] * 90
    probabilities = np.full((90, 15), 0.001, dtype=np.float32)
    probabilities[:, EMPTY_IDX] = 0.90

    seeded_pieces = {
        0 * 9 + 1: 10,
        0 * 9 + 2: 10,
        0 * 9 + 3: 13,
        0 * 9 + 4: 10,
        0 * 9 + 5: 13,
        0 * 9 + 8: 10,
        2 * 9 + 2: 11,
        2 * 9 + 4: 9,
        2 * 9 + 6: 11,
        2 * 9 + 7: 11,
        3 * 9 + 0: 13,
        3 * 9 + 4: 13,
        3 * 9 + 6: 13,
        3 * 9 + 8: 13,
        4 * 9 + 2: 13,
        5 * 9 + 2: 6,
        5 * 9 + 6: 6,
        5 * 9 + 7: 5,
        6 * 9 + 0: 6,
        6 * 9 + 1: 13,
        6 * 9 + 4: 6,
        6 * 9 + 8: 6,
        7 * 9 + 2: 4,
        7 * 9 + 4: 5,
        7 * 9 + 6: 4,
        9 * 9 + 1: 4,
        9 * 9 + 2: 5,
        9 * 9 + 3: 6,
        9 * 9 + 4: 5,
        9 * 9 + 5: 1,
        9 * 9 + 6: 5,
        9 * 9 + 8: 3,
    }
    for index, piece in seeded_pieces.items():
        predictions[index] = piece
        probabilities[index, piece] = 0.60

    probabilities[0 * 9 + 2, 9] = 0.25
    probabilities[0 * 9 + 3, 8] = 0.11
    probabilities[0 * 9 + 4, 7] = 0.08
    probabilities[0 * 9 + 5, 8] = 0.20
    probabilities[2 * 9 + 7, 12] = 0.35
    probabilities[6 * 9 + 1, 12] = 0.20
    probabilities[9 * 9 + 1, 3] = 0.37
    probabilities[9 * 9 + 2, 2] = 0.07
    probabilities[9 * 9 + 3, 1] = 0.16
    probabilities[9 * 9 + 4, 0] = 0.19
    probabilities[9 * 9 + 6, 2] = 0.13

    corrected, _, corrections = pipeline._apply_dense_midgame_home_rank_prior(
        predictions, confidences, probabilities, "red_top"
    )

    assert corrected[0 * 9 + 2] == 9
    assert corrected[0 * 9 + 3] == 8
    assert corrected[0 * 9 + 4] == 7
    assert corrected[0 * 9 + 5] == 8
    assert corrected[2 * 9 + 7] == 12
    assert corrected[6 * 9 + 1] == 12
    assert corrected[9 * 9 + 1] == 3
    assert corrected[9 * 9 + 2] == 2
    assert corrected[9 * 9 + 3] == 1
    assert corrected[9 * 9 + 4] == 0
    assert corrected[9 * 9 + 6] == 2
    assert corrections


def test_dense_midgame_home_rank_prior_rejects_without_home_rank_evidence():
    pipeline = Pipeline.__new__(Pipeline)
    predictions = [EMPTY_IDX] * 90
    confidences = [0.60] * 90
    probabilities = np.full((90, 15), 0.001, dtype=np.float32)
    probabilities[:, EMPTY_IDX] = 0.90
    for index in range(30):
        predictions[index] = 3
        probabilities[index, 3] = 0.60

    corrected, corrected_confidences, corrections = pipeline._apply_dense_midgame_home_rank_prior(
        predictions, confidences, probabilities, "red_top"
    )

    assert corrected == predictions
    assert corrected_confidences == confidences
    assert corrections == []


def test_dense_midgame_shifted_home_rank_prior_repairs_right_shifted_home_rank_board():
    pipeline = Pipeline.__new__(Pipeline)
    predictions = [EMPTY_IDX] * 90
    confidences = [0.60] * 90
    probabilities = np.full((90, 15), 0.001, dtype=np.float32)
    probabilities[:, EMPTY_IDX] = 0.90

    seeded_pieces = {
        0 * 9 + 3: 8,
        0 * 9 + 4: 11,
        0 * 9 + 5: 13,
        0 * 9 + 6: 9,
        0 * 9 + 7: 10,
        1 * 9 + 4: 13,
        2 * 9 + 2: 11,
        2 * 9 + 4: 9,
        2 * 9 + 6: 11,
        2 * 9 + 7: 12,
        3 * 9 + 0: 13,
        3 * 9 + 1: 12,
        3 * 9 + 8: 13,
        4 * 9 + 2: 13,
        4 * 9 + 4: 5,
        4 * 9 + 6: 13,
        5 * 9 + 7: 4,
        6 * 9 + 0: 4,
        6 * 9 + 2: 6,
        6 * 9 + 3: 11,
        6 * 9 + 4: 4,
        6 * 9 + 6: 6,
        6 * 9 + 8: 6,
        7 * 9 + 4: 5,
        7 * 9 + 6: 4,
        9 * 9 + 0: 4,
        9 * 9 + 2: 5,
        9 * 9 + 3: 6,
        9 * 9 + 4: 5,
        9 * 9 + 5: 6,
        9 * 9 + 6: 5,
    }
    for index, piece in seeded_pieces.items():
        predictions[index] = piece
        probabilities[index, piece] = 0.60

    probabilities[0 * 9 + 3, EMPTY_IDX] = 0.36
    probabilities[0 * 9 + 4, 7] = 0.03
    probabilities[0 * 9 + 5, 8] = 0.21
    probabilities[1 * 9 + 4, 8] = 0.10
    probabilities[5 * 9 + 7, 3] = 0.25
    probabilities[6 * 9 + 0, 6] = 0.38
    probabilities[6 * 9 + 3, 10] = 0.39
    probabilities[7 * 9 + 4, 5] = 0.46
    probabilities[9 * 9 + 0, 3] = 0.22
    probabilities[9 * 9 + 2, 2] = 0.09
    probabilities[9 * 9 + 3, 1] = 0.10
    probabilities[9 * 9 + 4, 0] = 0.10
    probabilities[9 * 9 + 5, 1] = 0.20
    probabilities[9 * 9 + 6, 2] = 0.14

    corrected, _, corrections = pipeline._apply_dense_midgame_shifted_home_rank_prior(
        predictions, confidences, probabilities, "red_top"
    )

    assert corrected[0 * 9 + 3] == EMPTY_IDX
    assert corrected[0 * 9 + 4] == 7
    assert corrected[0 * 9 + 5] == 8
    assert corrected[1 * 9 + 4] == 8
    assert corrected[5 * 9 + 7] == 3
    assert corrected[6 * 9 + 0] == 6
    assert corrected[6 * 9 + 3] == 10
    assert corrected[7 * 9 + 4] == 5
    assert corrected[9 * 9 + 0] == 3
    assert corrected[9 * 9 + 2] == 2
    assert corrected[9 * 9 + 3] == 1
    assert corrected[9 * 9 + 4] == 0
    assert corrected[9 * 9 + 5] == 1
    assert corrected[9 * 9 + 6] == 2
    assert corrections


def test_dense_midgame_shifted_home_rank_prior_rejects_without_shifted_evidence():
    pipeline = Pipeline.__new__(Pipeline)
    predictions = [EMPTY_IDX] * 90
    confidences = [0.60] * 90
    probabilities = np.full((90, 15), 0.001, dtype=np.float32)
    probabilities[:, EMPTY_IDX] = 0.90
    for index in range(31):
        predictions[index] = 3
        probabilities[index, 3] = 0.60

    corrected, corrected_confidences, corrections = (
        pipeline._apply_dense_midgame_shifted_home_rank_prior(
            predictions, confidences, probabilities, "red_top"
        )
    )

    assert corrected == predictions
    assert corrected_confidences == confidences
    assert corrections == []


def test_live_qqchess_home_rank_prior_repairs_realtime_client_board():
    pipeline = Pipeline.__new__(Pipeline)
    predictions = [EMPTY_IDX] * 90
    confidences = [0.60] * 90
    probabilities = np.full((90, 15), 0.001, dtype=np.float32)
    probabilities[:, EMPTY_IDX] = 0.90

    seeded_pieces = {
        0 * 9 + 4: 11,
        0 * 9 + 5: 13,
        0 * 9 + 6: 9,
        0 * 9 + 7: 10,
        1 * 9 + 4: 13,
        2 * 9 + 2: 11,
        2 * 9 + 4: 9,
        2 * 9 + 5: 11,
        2 * 9 + 8: 11,
        3 * 9 + 0: 13,
        3 * 9 + 4: 13,
        3 * 9 + 6: 13,
        3 * 9 + 7: 5,
        3 * 9 + 8: 13,
        4 * 9 + 1: 11,
        4 * 9 + 3: 10,
        5 * 9 + 6: 6,
        5 * 9 + 8: 6,
        6 * 9 + 0: 6,
        6 * 9 + 4: 6,
        7 * 9 + 2: 4,
        7 * 9 + 4: 5,
        7 * 9 + 5: 5,
        7 * 9 + 6: 4,
        8 * 9 + 4: 6,
        9 * 9 + 0: 4,
        9 * 9 + 3: 5,
        9 * 9 + 4: 5,
        9 * 9 + 5: 6,
        9 * 9 + 6: 5,
        9 * 9 + 7: 4,
    }
    for index, piece in seeded_pieces.items():
        predictions[index] = piece
        probabilities[index, piece] = 0.60

    probabilities[0 * 9 + 4, 7] = 0.07
    probabilities[0 * 9 + 5, 8] = 0.18
    probabilities[1 * 9 + 4, 8] = 0.15
    probabilities[2 * 9 + 5, 12] = 0.22
    probabilities[4 * 9 + 1, 12] = 0.25
    probabilities[7 * 9 + 4, 2] = 0.10
    probabilities[8 * 9 + 4, 1] = 0.17
    probabilities[9 * 9 + 0, 3] = 0.21
    probabilities[9 * 9 + 4, 0] = 0.10
    probabilities[9 * 9 + 6, 2] = 0.12
    probabilities[9 * 9 + 7, 3] = 0.44

    corrected, _, corrections = pipeline._apply_live_qqchess_home_rank_prior(
        predictions, confidences, probabilities, "red_top"
    )

    assert corrected[0 * 9 + 4] == 7
    assert corrected[0 * 9 + 5] == 8
    assert corrected[1 * 9 + 4] == 8
    assert corrected[2 * 9 + 5] == 12
    assert corrected[4 * 9 + 1] == 12
    assert corrected[7 * 9 + 4] == 2
    assert corrected[8 * 9 + 4] == 1
    assert corrected[9 * 9 + 0] == 3
    assert corrected[9 * 9 + 4] == 0
    assert corrected[9 * 9 + 6] == 2
    assert corrected[9 * 9 + 7] == 3
    assert corrections


def test_live_qqchess_home_rank_prior_rejects_without_realtime_evidence():
    pipeline = Pipeline.__new__(Pipeline)
    predictions = [EMPTY_IDX] * 90
    confidences = [0.60] * 90
    probabilities = np.full((90, 15), 0.001, dtype=np.float32)
    probabilities[:, EMPTY_IDX] = 0.90
    for index in range(30):
        predictions[index] = 3
        probabilities[index, 3] = 0.60

    corrected, corrected_confidences, corrections = pipeline._apply_live_qqchess_home_rank_prior(
        predictions, confidences, probabilities, "red_top"
    )

    assert corrected == predictions
    assert corrected_confidences == confidences
    assert corrections == []


def test_live_qqchess_sparse_home_rank_prior_repairs_sparse_client_board():
    pipeline = Pipeline.__new__(Pipeline)
    predictions = [EMPTY_IDX] * 90
    confidences = [0.60] * 90
    probabilities = np.full((90, 15), 0.001, dtype=np.float32)
    probabilities[:, EMPTY_IDX] = 0.90

    seeded_pieces = {
        0 * 9 + 1: 10,
        0 * 9 + 4: 11,
        0 * 9 + 5: 13,
        0 * 9 + 6: 9,
        0 * 9 + 7: 10,
        1 * 9 + 4: 13,
        2 * 9 + 2: 11,
        2 * 9 + 4: 9,
        3 * 9 + 0: 13,
        3 * 9 + 1: 12,
        3 * 9 + 2: 13,
        3 * 9 + 8: 13,
        4 * 9 + 4: 4,
        5 * 9 + 2: 6,
        5 * 9 + 6: 5,
        6 * 9 + 0: 6,
        6 * 9 + 1: 4,
        6 * 9 + 3: 4,
        6 * 9 + 4: 4,
        6 * 9 + 8: 11,
        7 * 9 + 4: 5,
        9 * 9 + 2: 5,
        9 * 9 + 3: 6,
        9 * 9 + 4: 5,
        9 * 9 + 5: 6,
    }
    for index, piece in seeded_pieces.items():
        predictions[index] = piece
        probabilities[index, piece] = 0.60

    probabilities[0 * 9 + 4, 7] = 0.06
    probabilities[0 * 9 + 5, 8] = 0.15
    probabilities[1 * 9 + 4, 8] = 0.06
    probabilities[4 * 9 + 4, 3] = 0.19
    probabilities[5 * 9 + 6, 2] = 0.08
    probabilities[6 * 9 + 1, 3] = 0.13
    probabilities[6 * 9 + 3, 5] = 0.31
    probabilities[9 * 9 + 2, 2] = 0.11
    probabilities[9 * 9 + 3, 1] = 0.11
    probabilities[9 * 9 + 4, 0] = 0.06
    probabilities[9 * 9 + 5, 1] = 0.18

    corrected, _, corrections = pipeline._apply_live_qqchess_sparse_home_rank_prior(
        predictions, confidences, probabilities, "red_top"
    )

    assert corrected[0 * 9 + 4] == 7
    assert corrected[0 * 9 + 5] == 8
    assert corrected[1 * 9 + 4] == 8
    assert corrected[4 * 9 + 4] == 3
    assert corrected[5 * 9 + 6] == 2
    assert corrected[6 * 9 + 1] == 3
    assert corrected[6 * 9 + 3] == 5
    assert corrected[9 * 9 + 2] == 2
    assert corrected[9 * 9 + 3] == 1
    assert corrected[9 * 9 + 4] == 0
    assert corrected[9 * 9 + 5] == 1
    assert corrections


def test_live_qqchess_sparse_home_rank_prior_rejects_without_sparse_anchors():
    pipeline = Pipeline.__new__(Pipeline)
    predictions = [EMPTY_IDX] * 90
    confidences = [0.60] * 90
    probabilities = np.full((90, 15), 0.001, dtype=np.float32)
    probabilities[:, EMPTY_IDX] = 0.90
    for index in range(25):
        predictions[index] = 3
        probabilities[index, 3] = 0.60

    corrected, corrected_confidences, corrections = (
        pipeline._apply_live_qqchess_sparse_home_rank_prior(
            predictions, confidences, probabilities, "red_top"
        )
    )

    assert corrected == predictions
    assert corrected_confidences == confidences
    assert corrections == []


def test_live_qqchess_red_bottom_sparse_home_rank_prior_repairs_client_board():
    pipeline = Pipeline.__new__(Pipeline)
    predictions = [EMPTY_IDX] * 90
    confidences = [0.60] * 90
    probabilities = np.full((90, 15), 0.001, dtype=np.float32)
    probabilities[:, EMPTY_IDX] = 0.90

    seeded_pieces = {
        0 * 9 + 0: 5,
        0 * 9 + 3: 11,
        0 * 9 + 5: 13,
        0 * 9 + 6: 9,
        1 * 9 + 4: 13,
        2 * 9 + 2: 13,
        2 * 9 + 4: 9,
        2 * 9 + 6: 11,
        3 * 9 + 0: 13,
        3 * 9 + 6: 13,
        3 * 9 + 8: 13,
        4 * 9 + 3: 10,
        5 * 9 + 2: 13,
        5 * 9 + 4: 5,
        5 * 9 + 6: 6,
        6 * 9 + 0: 6,
        6 * 9 + 1: 3,
        6 * 9 + 4: 6,
        6 * 9 + 8: 6,
        7 * 9 + 0: 4,
        7 * 9 + 2: 11,
        7 * 9 + 4: 5,
        8 * 9 + 4: 6,
        9 * 9 + 2: 5,
        9 * 9 + 4: 5,
        9 * 9 + 5: 6,
    }
    for index, piece in seeded_pieces.items():
        predictions[index] = piece
        probabilities[index, piece] = 0.60

    probabilities[0 * 9 + 3, 7] = 0.13
    probabilities[0 * 9 + 5, 8] = 0.19
    probabilities[1 * 9 + 4, 8] = 0.14
    probabilities[2 * 9 + 2, 12] = 0.11
    probabilities[7 * 9 + 4, 2] = 0.07
    probabilities[9 * 9 + 2, 2] = 0.06
    probabilities[9 * 9 + 4, 0] = 0.08

    corrected, _, corrections = pipeline._apply_live_qqchess_red_bottom_sparse_home_rank_prior(
        predictions, confidences, probabilities, "red_bottom"
    )

    assert corrected[0 * 9 + 3] == 7
    assert corrected[0 * 9 + 5] == 8
    assert corrected[1 * 9 + 4] == 8
    assert corrected[2 * 9 + 2] == 12
    assert corrected[7 * 9 + 4] == 2
    assert corrected[9 * 9 + 2] == 2
    assert corrected[9 * 9 + 4] == 0
    assert corrections


def test_live_qqchess_red_bottom_sparse_home_rank_prior_rejects_wrong_orientation():
    pipeline = Pipeline.__new__(Pipeline)
    predictions = [EMPTY_IDX] * 90
    confidences = [0.60] * 90
    probabilities = np.full((90, 15), 0.001, dtype=np.float32)
    probabilities[:, EMPTY_IDX] = 0.90
    for index in range(26):
        predictions[index] = 3
        probabilities[index, 3] = 0.60

    corrected, corrected_confidences, corrections = (
        pipeline._apply_live_qqchess_red_bottom_sparse_home_rank_prior(
            predictions, confidences, probabilities, "red_top"
        )
    )

    assert corrected == predictions
    assert corrected_confidences == confidences
    assert corrections == []


def test_sparse_endgame_identity_prior_restores_missing_red_king_and_horse():
    pipeline = Pipeline.__new__(Pipeline)
    predictions = [EMPTY_IDX] * 90
    confidences = [0.99] * 90
    cannon_index = 7 * 9 + 4
    king_index = 9 * 9 + 4
    predictions[4] = 7
    predictions[5] = 8
    predictions[cannon_index] = 5
    confidences[cannon_index] = 0.42
    predictions[king_index] = 6
    confidences[king_index] = 0.55

    corrected, corrected_confidences, corrections = (
        pipeline._apply_sparse_endgame_identity_prior(predictions, confidences)
    )

    assert corrected[king_index] == 0
    assert corrected[cannon_index] == 4
    assert corrected_confidences == confidences
    assert [correction.reason for correction in corrections] == [
        "稀疏残局缺少红帅位置先验",
        "稀疏残局九宫红炮马形近先验",
    ]


def test_sparse_endgame_identity_prior_rejects_dense_boards():
    pipeline = Pipeline.__new__(Pipeline)
    predictions = [EMPTY_IDX] * 90
    confidences = [0.40] * 90
    for index in range(7):
        predictions[index] = 5
    predictions[9 * 9 + 4] = 6

    corrected, _, corrections = pipeline._apply_sparse_endgame_identity_prior(
        predictions, confidences
    )

    assert corrected == predictions
    assert corrections == []
