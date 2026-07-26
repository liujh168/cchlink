import cv2
import numpy as np

from src.analysis import AnalysisResult, AnalysisWarning, CellResult, Correction
from src.artifacts import save_debug_artifacts, save_visualizations
from src.fen.fen_builder import EMPTY_IDX, IDX_TO_FEN, IDX_TO_NAME, build_fen
from src.fen.rules import (
    BLACK_ADVISOR_POINTS,
    BLACK_ELEPHANT_POINTS,
    BLACK_PALACE,
    RED_ADVISOR_POINTS,
    RED_ELEPHANT_POINTS,
    RED_PALACE,
    detect_orientation,
    legalize_predictions_with_corrections,
    normalize_orientation,
    validate_position,
)
from src.geometry import COLS, PATCH_SCALE, extract_intersection_patches
from src.preprocess.board_detector import detect_board
from src.preprocess.perspective import WARP_PAD, warp_board
from src.recognition.predictor import PiecePredictor
from src.segmentation.grid_splitter import detect_grid
from src.standard_board import STANDARD_INITIAL_FEN

DEFAULT_PATCH_SCALES = (PATCH_SCALE, 0.90, 0.98)
EMPTY_CALIBRATION_MIN_EMPTY_PROB = 0.25
EMPTY_CALIBRATION_MAX_PIECE_PROB = 0.50
EMPTY_CALIBRATION_MAX_GAP = 0.20
INITIAL_PRIOR_MIN_MATCHES = 10
INITIAL_PRIOR_MIN_OCCUPIED_NON_EMPTY = 17
INITIAL_PRIOR_MIN_OCCUPIED_PROB = 0.20
INITIAL_PRIOR_MIN_EMPTY_PROB = 0.70
INITIAL_PRIOR_MIN_LOG_LIKELIHOOD_GAIN = -80.0
VISUAL_INITIAL_MAX_NON_EMPTY = 22
VISUAL_INITIAL_VERY_LOW_NON_EMPTY = 15
VISUAL_INITIAL_MIN_RED_FRACTION = 0.25
VISUAL_INITIAL_STRONG_RED_FRACTION = 0.55
VISUAL_INITIAL_MAX_MEAN_SATURATION = 95.0
VISUAL_INITIAL_MIN_CIRCLE_HITS = 24
VISUAL_INITIAL_WEAK_CIRCLE_HITS = 15
VISUAL_INITIAL_HIGH_CONTRAST_MAX_NON_EMPTY = 20
VISUAL_INITIAL_HIGH_CONTRAST_MAX_SATURATION = 80.0
VISUAL_INITIAL_HIGH_CONTRAST_MIN_CIRCLE_HITS = 31
STATIC_PRIOR_MAX_ILLEGAL_PAWN_PROB = 0.70
STATIC_PRIOR_MIN_TARGET_PROB = 0.20
STATIC_PRIOR_MIN_TARGET_RATIO = 0.35
STATIC_PRIOR_MAX_PAWN_ON_MINOR_POINT_PROB = 0.45
STATIC_PRIOR_MIN_MINOR_POINT_TARGET_PROB = 0.30
STATIC_PRIOR_MIN_MINOR_POINT_TARGET_RATIO = 0.70
DENSE_MIDGAME_ALIGNMENT_MIN_NON_EMPTY = 18
DENSE_MIDGAME_ALIGNMENT_MAX_NON_EMPTY = 31
DENSE_MIDGAME_ALIGNMENT_MIN_KING_PROB = 0.12
DENSE_MIDGAME_ALIGNMENT_EDGE_CANNON_PROB = 0.55
DENSE_MIDGAME_ALIGNMENT_MIN_ADVISOR_PROB = 0.12
DENSE_MIDGAME_ALIGNMENT_MIN_BLACK_PAWN_PROB = 0.035
DENSE_MIDGAME_ALIGNMENT_MIN_BLACK_ROOK_PROB = 0.20
DENSE_MIDGAME_ALIGNMENT_MIN_BLACK_CANNON_PROB = 0.20
DENSE_MIDGAME_ALIGNMENT_MIN_RED_HORSE_PROB = 0.30
DENSE_MIDGAME_ALIGNMENT_MIN_RED_ELEPHANT_PROB = 0.05
DENSE_MIDGAME_HOME_MIN_NON_EMPTY = 30
DENSE_MIDGAME_HOME_MAX_NON_EMPTY = 34
DENSE_MIDGAME_HOME_MIN_BLACK_ELEPHANT_PROB = 0.20
DENSE_MIDGAME_HOME_MIN_BLACK_ADVISOR_PROB = 0.08
DENSE_MIDGAME_HOME_MIN_BLACK_GENERAL_PROB = 0.06
DENSE_MIDGAME_HOME_MIN_BLACK_CANNON_PROB = 0.15
DENSE_MIDGAME_HOME_MIN_RED_ROOK_PROB = 0.30
DENSE_MIDGAME_HOME_MIN_RED_ELEPHANT_PROB = 0.05
DENSE_MIDGAME_HOME_MIN_RED_ADVISOR_PROB = 0.12
DENSE_MIDGAME_HOME_MIN_RED_KING_PROB = 0.15
DENSE_MIDGAME_SHIFTED_HOME_MIN_NON_EMPTY = 29
DENSE_MIDGAME_SHIFTED_HOME_MAX_NON_EMPTY = 33
DENSE_MIDGAME_SHIFTED_HOME_MIN_BLACK_GENERAL_PROB = 0.02
DENSE_MIDGAME_SHIFTED_HOME_MIN_BLACK_ADVISOR_PROB = 0.08
DENSE_MIDGAME_SHIFTED_HOME_MIN_RED_ROOK_PROB = 0.18
DENSE_MIDGAME_SHIFTED_HOME_MIN_RED_PAWN_PROB = 0.30
DENSE_MIDGAME_SHIFTED_HOME_MIN_BLACK_ROOK_PROB = 0.30
DENSE_MIDGAME_SHIFTED_HOME_MIN_RED_CANNON_PROB = 0.35
DENSE_MIDGAME_SHIFTED_HOME_MIN_RED_ELEPHANT_PROB = 0.08
DENSE_MIDGAME_SHIFTED_HOME_MIN_RED_ADVISOR_PROB = 0.08
DENSE_MIDGAME_SHIFTED_HOME_MIN_RED_KING_PROB = 0.08
LIVE_QQCHESS_HOME_MIN_NON_EMPTY = 28
LIVE_QQCHESS_HOME_MAX_NON_EMPTY = 32
LIVE_QQCHESS_HOME_MIN_BLACK_GENERAL_PROB = 0.05
LIVE_QQCHESS_HOME_MIN_BLACK_ADVISOR_PROB = 0.12
LIVE_QQCHESS_HOME_MIN_BLACK_CANNON_PROB = 0.18
LIVE_QQCHESS_HOME_MIN_RED_ELEPHANT_PROB = 0.08
LIVE_QQCHESS_HOME_MIN_RED_ADVISOR_PROB = 0.15
LIVE_QQCHESS_HOME_MIN_RED_ROOK_PROB = 0.18
LIVE_QQCHESS_HOME_MIN_RED_KING_PROB = 0.08
LIVE_QQCHESS_SPARSE_HOME_MIN_NON_EMPTY = 24
LIVE_QQCHESS_SPARSE_HOME_MAX_NON_EMPTY = 26
LIVE_QQCHESS_SPARSE_HOME_MIN_BLACK_GENERAL_PROB = 0.04
LIVE_QQCHESS_SPARSE_HOME_MIN_BLACK_ADVISOR_PROB = 0.05
LIVE_QQCHESS_SPARSE_HOME_MIN_RED_ROOK_PROB = 0.10
LIVE_QQCHESS_SPARSE_HOME_MIN_RED_CANNON_PROB = 0.25
LIVE_QQCHESS_SPARSE_HOME_MIN_RED_ELEPHANT_PROB = 0.06
LIVE_QQCHESS_SPARSE_HOME_MIN_RED_ADVISOR_PROB = 0.10
LIVE_QQCHESS_SPARSE_HOME_MIN_RED_KING_PROB = 0.05
LIVE_QQCHESS_RED_BOTTOM_SPARSE_MIN_NON_EMPTY = 25
LIVE_QQCHESS_RED_BOTTOM_SPARSE_MAX_NON_EMPTY = 27
LIVE_QQCHESS_RED_BOTTOM_SPARSE_MIN_BLACK_GENERAL_PROB = 0.10
LIVE_QQCHESS_RED_BOTTOM_SPARSE_MIN_BLACK_ADVISOR_PROB = 0.10
LIVE_QQCHESS_RED_BOTTOM_SPARSE_MIN_BLACK_CANNON_PROB = 0.08
LIVE_QQCHESS_RED_BOTTOM_SPARSE_MIN_RED_ELEPHANT_PROB = 0.05
LIVE_QQCHESS_RED_BOTTOM_SPARSE_MIN_RED_KING_PROB = 0.06
SPARSE_ENDGAME_MAX_NON_EMPTY = 6
SPARSE_ENDGAME_MAX_PALACE_CANNON_CONFIDENCE = 0.50


def _fen_to_indices(fen: str) -> list[int]:
    fen_to_idx = {fen_char: idx for idx, fen_char in IDX_TO_FEN.items() if fen_char}
    indices = []
    for row in fen.split("/"):
        for char in row:
            if char.isdigit():
                indices.extend([EMPTY_IDX] * int(char))
            else:
                indices.append(fen_to_idx[char])
    if len(indices) != 90:
        raise ValueError(f"FEN 应展开为 90 格，实际为 {len(indices)}: {fen}")
    return indices


STANDARD_INITIAL_INDICES = _fen_to_indices(STANDARD_INITIAL_FEN)
STANDARD_INITIAL_OCCUPIED = [
    index for index, piece in enumerate(STANDARD_INITIAL_INDICES) if piece != EMPTY_IDX
]
STANDARD_INITIAL_EMPTY = [
    index for index, piece in enumerate(STANDARD_INITIAL_INDICES) if piece == EMPTY_IDX
]


def _crop_board(warped: np.ndarray) -> np.ndarray:
    pad = WARP_PAD
    return warped[pad : warped.shape[0] - pad, pad : warped.shape[1] - pad]


class Pipeline:
    """串联棋盘检测、交点定位、棋子分类、规则修正和 FEN 生成。

    输入图像必须为 RGB 格式。命令行入口使用 OpenCV 读取图片后，应先完成 BGR 到
    RGB 的转换。棋盘或网格置信度低于阈值时会主动拒识，避免输出看似完整但不可靠
    的 FEN。
    """

    def __init__(
        self,
        model_path: str | list[str],
        device: str = "cpu",
        backbone: str = "mobilenet_v3_small",
        min_board_confidence: float = 0.22,
        min_grid_confidence: float = 0.04,
        apply_rules: bool = True,
        patch_scales: tuple[float, ...] | None = None,
        model_weights: list[float] | None = None,
    ):
        self.predictor = PiecePredictor(
            model_path, device=device, backbone=backbone, model_weights=model_weights
        )
        self.min_board_confidence = min_board_confidence
        self.min_grid_confidence = min_grid_confidence
        self.apply_rules = apply_rules
        self.patch_scales = patch_scales or DEFAULT_PATCH_SCALES
        if not self.patch_scales:
            raise ValueError("patch_scales 至少需要包含一个尺度")

    def _extract(self, image: np.ndarray):
        """检测并校正棋盘，完成网格质量校验后提取 90 个交点图块。"""
        detection = detect_board(image, min_confidence=self.min_board_confidence)
        if detection is None:
            raise RuntimeError("未能可靠检测到棋盘")
        board = _crop_board(warp_board(image, detection.corners))
        grid = detect_grid(board)
        if grid.confidence < self.min_grid_confidence:
            raise RuntimeError(f"网格定位置信度过低: {grid.confidence:.3f}")
        cells = extract_intersection_patches(board, grid.row_positions, grid.col_positions)
        return detection, grid, board, cells

    def _predict_cells(self, board: np.ndarray, grid, base_cells: list[np.ndarray]):
        """对同一组交点做多尺度概率平均，降低真实照片中棋子大小差异的影响。"""
        patch_scales = getattr(self, "patch_scales", (PATCH_SCALE,))
        if len(patch_scales) == 1:
            if hasattr(self.predictor, "predict_batch_probabilities"):
                probabilities = self.predictor.predict_batch_probabilities(base_cells)
                predictions = probabilities.argmax(axis=1)
                confidences = probabilities.max(axis=1)
                return predictions.tolist(), confidences.tolist(), probabilities
            predictions, confidences = self.predictor.predict_batch(base_cells)
            return predictions, confidences, None

        probabilities = []
        for scale in patch_scales:
            if abs(scale - PATCH_SCALE) < 1e-6:
                cells = base_cells
            else:
                cells = extract_intersection_patches(
                    board, grid.row_positions, grid.col_positions, scale=scale
                )
            probabilities.append(self.predictor.predict_batch_probabilities(cells))

        averaged = np.mean(probabilities, axis=0)
        predictions = averaged.argmax(axis=1)
        confidences = averaged.max(axis=1)
        return predictions.tolist(), confidences.tolist(), averaged

    def _calibrate_empty_predictions(
        self,
        predictions: list[int],
        confidences: list[float],
        probabilities: np.ndarray | None,
    ) -> tuple[list[int], list[float], list[Correction]]:
        """保守回退低边际的空位误报，避免把棋盘纹理识别成棋子。"""
        if probabilities is None:
            return predictions, confidences, []

        calibrated = predictions.copy()
        calibrated_confidences = confidences.copy()
        corrections = []
        for index, prediction in enumerate(predictions):
            if prediction == EMPTY_IDX:
                continue
            empty_probability = float(probabilities[index, EMPTY_IDX])
            piece_probability = float(probabilities[index, prediction])
            if (
                empty_probability >= EMPTY_CALIBRATION_MIN_EMPTY_PROB
                and piece_probability <= EMPTY_CALIBRATION_MAX_PIECE_PROB
                and piece_probability - empty_probability <= EMPTY_CALIBRATION_MAX_GAP
            ):
                row, col = divmod(index, COLS)
                calibrated[index] = EMPTY_IDX
                calibrated_confidences[index] = empty_probability
                corrections.append(
                    Correction(row, col, prediction, EMPTY_IDX, "低边际空位误报回退")
                )
        return calibrated, calibrated_confidences, corrections

    def _apply_initial_position_prior(
        self,
        predictions: list[int],
        confidences: list[float],
        probabilities: np.ndarray | None,
    ) -> tuple[list[int], list[float], list[Correction]]:
        """当整盘证据强烈指向标准初始局时，补回外圈被判空的初始棋子。"""
        if probabilities is None:
            return predictions, confidences, []

        occupied_matches = sum(
            predictions[index] == STANDARD_INITIAL_INDICES[index]
            for index in STANDARD_INITIAL_OCCUPIED
        )
        occupied_non_empty = sum(
            predictions[index] != EMPTY_IDX for index in STANDARD_INITIAL_OCCUPIED
        )
        occupied_probability = float(
            np.mean([probabilities[index, STANDARD_INITIAL_INDICES[index]]
                     for index in STANDARD_INITIAL_OCCUPIED])
        )
        empty_probability = float(
            np.mean([probabilities[index, EMPTY_IDX] for index in STANDARD_INITIAL_EMPTY])
        )
        epsilon = 1e-6
        initial_log_likelihood = float(
            sum(
                np.log(probabilities[index, STANDARD_INITIAL_INDICES[index]] + epsilon)
                for index in range(len(STANDARD_INITIAL_INDICES))
            )
        )
        current_log_likelihood = float(
            sum(
                np.log(probabilities[index, predictions[index]] + epsilon)
                for index in range(len(predictions))
            )
        )
        if (
            occupied_matches < INITIAL_PRIOR_MIN_MATCHES
            or occupied_non_empty < INITIAL_PRIOR_MIN_OCCUPIED_NON_EMPTY
            or occupied_probability < INITIAL_PRIOR_MIN_OCCUPIED_PROB
            or empty_probability < INITIAL_PRIOR_MIN_EMPTY_PROB
            or (
                initial_log_likelihood - current_log_likelihood
                < INITIAL_PRIOR_MIN_LOG_LIKELIHOOD_GAIN
            )
        ):
            return predictions, confidences, []

        corrected = predictions.copy()
        corrected_confidences = confidences.copy()
        corrections = []
        for index, target in enumerate(STANDARD_INITIAL_INDICES):
            if corrected[index] == target:
                continue
            row, col = divmod(index, COLS)
            corrections.append(
                Correction(row, col, corrected[index], target, "近完整初始局模板补全")
            )
            corrected[index] = target
            corrected_confidences[index] = float(probabilities[index, target])
        return corrected, corrected_confidences, corrections

    def _red_pixel_fraction(self, board: np.ndarray) -> float:
        if board.size == 0:
            return 0.0
        red = board[:, :, 0].astype(np.int16)
        green = board[:, :, 1].astype(np.int16)
        blue = board[:, :, 2].astype(np.int16)
        red_pixels = (red > 120) & (red > green + 25) & (red > blue + 25)
        return float(np.mean(red_pixels))

    def _mean_saturation(self, board: np.ndarray) -> float:
        if board.size == 0:
            return 0.0
        return float(np.mean(cv2.cvtColor(board, cv2.COLOR_RGB2HSV)[:, :, 1]))

    def _visual_initial_occupied_hits(
        self,
        board: np.ndarray,
        row_positions: list[int],
        col_positions: list[int],
    ) -> int:
        if board.size == 0 or len(row_positions) < 2 or len(col_positions) < 2:
            return 0
        spacings = np.diff(row_positions).tolist() + np.diff(col_positions).tolist()
        spacing = float(np.median(spacings))
        if spacing < 12:
            return 0

        gray = cv2.cvtColor(board, cv2.COLOR_RGB2GRAY)
        enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        min_radius = max(8, int(spacing * 0.22))
        max_radius = max(min_radius + 2, int(spacing * 0.52))
        circles = cv2.HoughCircles(
            cv2.medianBlur(enhanced, 5),
            cv2.HOUGH_GRADIENT,
            dp=1.15,
            minDist=max(8, int(spacing * 0.55)),
            param1=90,
            param2=18,
            minRadius=min_radius,
            maxRadius=max_radius,
        )
        if circles is None:
            return 0

        occupied_cells = set()
        row_array = np.asarray(row_positions)
        col_array = np.asarray(col_positions)
        for x, y, _radius in np.round(circles[0]).astype(int):
            row = int(np.argmin(np.abs(row_array - y)))
            col = int(np.argmin(np.abs(col_array - x)))
            if (
                abs(float(x) - float(col_positions[col])) <= spacing * 0.55
                and abs(float(y) - float(row_positions[row])) <= spacing * 0.55
            ):
                occupied_cells.add(row * COLS + col)
        return sum(index in occupied_cells for index in STANDARD_INITIAL_OCCUPIED)

    def _apply_visual_initial_position_prior(
        self,
        predictions: list[int],
        confidences: list[float],
        probabilities: np.ndarray | None,
        board: np.ndarray,
        row_positions: list[int],
        col_positions: list[int],
        orientation: str,
    ) -> tuple[list[int], list[float], list[Correction]]:
        """Use visual round-piece evidence when real wood initial boards fool probabilities."""
        non_empty = sum(prediction != EMPTY_IDX for prediction in predictions)
        if non_empty > VISUAL_INITIAL_MAX_NON_EMPTY:
            return predictions, confidences, []

        red_fraction = self._red_pixel_fraction(board)
        mean_saturation = self._mean_saturation(board)
        circle_hits = self._visual_initial_occupied_hits(board, row_positions, col_positions)
        strong_red_top = (
            orientation == "red_top"
            and red_fraction >= VISUAL_INITIAL_MIN_RED_FRACTION
            and mean_saturation <= VISUAL_INITIAL_MAX_MEAN_SATURATION
            and circle_hits >= VISUAL_INITIAL_MIN_CIRCLE_HITS
            and non_empty <= VISUAL_INITIAL_MAX_NON_EMPTY
        )
        weak_but_red_rich = (
            red_fraction >= VISUAL_INITIAL_STRONG_RED_FRACTION
            and mean_saturation <= VISUAL_INITIAL_MAX_MEAN_SATURATION
            and circle_hits >= VISUAL_INITIAL_WEAK_CIRCLE_HITS
            and non_empty <= VISUAL_INITIAL_VERY_LOW_NON_EMPTY
        )
        high_contrast_initial = (
            circle_hits >= VISUAL_INITIAL_HIGH_CONTRAST_MIN_CIRCLE_HITS
            and non_empty <= VISUAL_INITIAL_HIGH_CONTRAST_MAX_NON_EMPTY
            and mean_saturation <= VISUAL_INITIAL_HIGH_CONTRAST_MAX_SATURATION
        )
        if not (strong_red_top or weak_but_red_rich or high_contrast_initial):
            return predictions, confidences, []

        corrected = predictions.copy()
        corrected_confidences = confidences.copy()
        corrections = []
        for index, target in enumerate(STANDARD_INITIAL_INDICES):
            if corrected[index] == target:
                continue
            row, col = divmod(index, COLS)
            corrections.append(
                Correction(row, col, corrected[index], target, "瑙嗚鍒濆灞€鍗犱綅琛ュ叏")
            )
            corrected[index] = target
            if probabilities is not None:
                corrected_confidences[index] = float(probabilities[index, target])
        return corrected, corrected_confidences, corrections

    def _apply_static_position_probability_prior(
        self,
        predictions: list[int],
        confidences: list[float],
        probabilities: np.ndarray | None,
    ) -> tuple[list[int], list[float], list[Correction]]:
        if probabilities is None:
            return predictions, confidences, []

        corrected = predictions.copy()
        corrected_confidences = confidences.copy()
        corrections = []
        for index, piece in enumerate(predictions):
            if piece not in {6, 13}:
                continue
            row, col = divmod(index, COLS)
            position = (row, col)
            if piece == 6:
                illegal_pawn = row >= 7 or (row in (5, 6) and col % 2 == 1)
                candidates = []
                if position in RED_ADVISOR_POINTS:
                    candidates.append(1)
                if position in RED_ELEPHANT_POINTS:
                    candidates.append(2)
            else:
                illegal_pawn = row <= 2 or (row in (3, 4) and col % 2 == 1)
                candidates = []
                if position in BLACK_ADVISOR_POINTS:
                    candidates.append(8)
                if position in BLACK_ELEPHANT_POINTS:
                    candidates.append(9)
            if not candidates:
                continue

            current_probability = float(probabilities[index, piece])
            target = max(candidates, key=lambda candidate: probabilities[index, candidate])
            target_probability = float(probabilities[index, target])
            target_ratio = target_probability / max(current_probability, 1e-6)
            illegal_pawn_match = (
                illegal_pawn
                and current_probability <= STATIC_PRIOR_MAX_ILLEGAL_PAWN_PROB
                and target_probability >= STATIC_PRIOR_MIN_TARGET_PROB
                and target_ratio >= STATIC_PRIOR_MIN_TARGET_RATIO
            )
            minor_point_match = (
                not illegal_pawn
                and current_probability <= STATIC_PRIOR_MAX_PAWN_ON_MINOR_POINT_PROB
                and target_probability >= STATIC_PRIOR_MIN_MINOR_POINT_TARGET_PROB
                and target_ratio >= STATIC_PRIOR_MIN_MINOR_POINT_TARGET_RATIO
            )
            if illegal_pawn_match or minor_point_match:
                corrections.append(
                    Correction(row, col, piece, target, "非法兵卒位置概率先验修正")
                )
                corrected[index] = target
                corrected_confidences[index] = target_probability
        return corrected, corrected_confidences, corrections

    def _apply_dense_midgame_alignment_prior(
        self,
        predictions: list[int],
        confidences: list[float],
        probabilities: np.ndarray | None,
        orientation: str,
    ) -> tuple[list[int], list[float], list[Correction]]:
        if probabilities is None:
            return predictions, confidences, []

        non_empty = sum(prediction != EMPTY_IDX for prediction in predictions)
        if (
            orientation != "red_top"
            or not (
                DENSE_MIDGAME_ALIGNMENT_MIN_NON_EMPTY
                <= non_empty
                <= DENSE_MIDGAME_ALIGNMENT_MAX_NON_EMPTY
            )
            or 0 in predictions
            or 7 in predictions
        ):
            return predictions, confidences, []

        black_general_prob, black_general_index = max(
            (float(probabilities[row * COLS + col, 7]), row * COLS + col)
            for row, col in BLACK_PALACE
        )
        red_king_prob, red_king_index = max(
            (float(probabilities[row * COLS + col, 0]), row * COLS + col)
            for row, col in RED_PALACE
        )
        if (
            black_general_prob < DENSE_MIDGAME_ALIGNMENT_MIN_KING_PROB
            or red_king_prob < DENSE_MIDGAME_ALIGNMENT_MIN_KING_PROB
        ):
            return predictions, confidences, []

        corrected = predictions.copy()
        corrected_confidences = confidences.copy()
        corrections = []
        reason = "密集中局裁剪失配结构补偿"

        def set_piece(index: int, target: int, minimum_probability: float | None = None) -> bool:
            if corrected[index] == target:
                return False
            target_probability = float(probabilities[index, target])
            if minimum_probability is not None and target_probability < minimum_probability:
                return False
            row, col = divmod(index, COLS)
            corrections.append(Correction(row, col, corrected[index], target, reason))
            corrected[index] = target
            corrected_confidences[index] = target_probability
            return True

        def move_piece(
            source: int,
            target_index: int,
            piece: int,
            minimum_source_probability: float,
        ) -> bool:
            if (
                corrected[source] != piece
                or corrected[target_index] != EMPTY_IDX
                or float(probabilities[source, piece]) < minimum_source_probability
            ):
                return False
            source_row, source_col = divmod(source, COLS)
            target_row, target_col = divmod(target_index, COLS)
            corrections.append(
                Correction(source_row, source_col, corrected[source], EMPTY_IDX, reason)
            )
            corrected[source] = EMPTY_IDX
            corrected_confidences[source] = float(probabilities[source, EMPTY_IDX])
            corrections.append(Correction(target_row, target_col, EMPTY_IDX, piece, reason))
            corrected[target_index] = piece
            corrected_confidences[target_index] = float(probabilities[source, piece])
            return True

        set_piece(black_general_index, 7)
        set_piece(red_king_index, 0)
        move_piece(
            1 * COLS,
            2 * COLS,
            5,
            DENSE_MIDGAME_ALIGNMENT_EDGE_CANNON_PROB,
        )
        set_piece(1 * COLS + 4, 8, DENSE_MIDGAME_ALIGNMENT_MIN_ADVISOR_PROB)

        for index in (3 * COLS, 3 * COLS + 4, 3 * COLS + 6):
            if corrected[index] in (EMPTY_IDX, 8, 9, 13):
                set_piece(index, 13, DENSE_MIDGAME_ALIGNMENT_MIN_BLACK_PAWN_PROB)

        side_file_index = 4 * COLS + 1
        if (
            corrected[side_file_index] == 13
            and float(probabilities[side_file_index, 10])
            >= DENSE_MIDGAME_ALIGNMENT_MIN_BLACK_ROOK_PROB
        ):
            set_piece(side_file_index, 10)

        black_cannon_index = 6 * COLS + 2
        if (
            corrected[black_cannon_index] in (EMPTY_IDX, 11)
            and float(probabilities[black_cannon_index, 12])
            >= DENSE_MIDGAME_ALIGNMENT_MIN_BLACK_CANNON_PROB
        ):
            set_piece(black_cannon_index, 12)

        red_horse_index = 3 * COLS + 8
        if (
            corrected[red_horse_index] in (EMPTY_IDX, 3)
            and float(probabilities[red_horse_index, 4])
            >= DENSE_MIDGAME_ALIGNMENT_MIN_RED_HORSE_PROB
        ):
            set_piece(red_horse_index, 4)

        for index, target, minimum_probability in (
            (7 * COLS + 4, 2, None),
            (9 * COLS + 2, 2, DENSE_MIDGAME_ALIGNMENT_MIN_RED_ELEPHANT_PROB),
            (9 * COLS + 4, 0, None),
        ):
            if corrected[index] in (EMPTY_IDX, 0, 2, 3, 5):
                set_piece(index, target, minimum_probability)

        return corrected, corrected_confidences, corrections

    def _apply_dense_midgame_home_rank_prior(
        self,
        predictions: list[int],
        confidences: list[float],
        probabilities: np.ndarray | None,
        orientation: str,
    ) -> tuple[list[int], list[float], list[Correction]]:
        if probabilities is None:
            return predictions, confidences, []

        non_empty = sum(prediction != EMPTY_IDX for prediction in predictions)
        if (
            orientation != "red_top"
            or not (
                DENSE_MIDGAME_HOME_MIN_NON_EMPTY
                <= non_empty
                <= DENSE_MIDGAME_HOME_MAX_NON_EMPTY
            )
            or 0 in predictions
            or 7 in predictions
        ):
            return predictions, confidences, []

        required_evidence = (
            (0 * COLS + 2, 9, DENSE_MIDGAME_HOME_MIN_BLACK_ELEPHANT_PROB),
            (0 * COLS + 3, 8, DENSE_MIDGAME_HOME_MIN_BLACK_ADVISOR_PROB),
            (0 * COLS + 4, 7, DENSE_MIDGAME_HOME_MIN_BLACK_GENERAL_PROB),
            (0 * COLS + 5, 8, DENSE_MIDGAME_HOME_MIN_BLACK_CANNON_PROB),
            (9 * COLS + 1, 3, DENSE_MIDGAME_HOME_MIN_RED_ROOK_PROB),
            (9 * COLS + 3, 1, DENSE_MIDGAME_HOME_MIN_RED_ADVISOR_PROB),
            (9 * COLS + 4, 0, DENSE_MIDGAME_HOME_MIN_RED_KING_PROB),
            (9 * COLS + 6, 2, DENSE_MIDGAME_HOME_MIN_RED_ELEPHANT_PROB),
        )
        if any(
            float(probabilities[index, target]) < threshold
            for index, target, threshold in required_evidence
        ):
            return predictions, confidences, []

        corrected = predictions.copy()
        corrected_confidences = confidences.copy()
        corrections = []
        reason = "密集中局底线裁剪失配结构补偿"

        def set_piece(
            index: int,
            target: int,
            minimum_probability: float,
            allowed_sources: set[int],
        ) -> bool:
            if corrected[index] == target or corrected[index] not in allowed_sources:
                return False
            target_probability = float(probabilities[index, target])
            if target_probability < minimum_probability:
                return False
            row, col = divmod(index, COLS)
            corrections.append(Correction(row, col, corrected[index], target, reason))
            corrected[index] = target
            corrected_confidences[index] = target_probability
            return True

        set_piece(
            0 * COLS + 2,
            9,
            DENSE_MIDGAME_HOME_MIN_BLACK_ELEPHANT_PROB,
            {9, 10, 13},
        )
        set_piece(0 * COLS + 3, 8, DENSE_MIDGAME_HOME_MIN_BLACK_ADVISOR_PROB, {8, 13})
        set_piece(
            0 * COLS + 4,
            7,
            DENSE_MIDGAME_HOME_MIN_BLACK_GENERAL_PROB,
            {7, 10, 11, 12},
        )
        set_piece(0 * COLS + 5, 8, DENSE_MIDGAME_HOME_MIN_BLACK_CANNON_PROB, {8, 13})
        set_piece(
            2 * COLS + 7,
            12,
            DENSE_MIDGAME_ALIGNMENT_MIN_BLACK_CANNON_PROB,
            {EMPTY_IDX, 11, 12, 13},
        )
        set_piece(
            6 * COLS + 1,
            12,
            DENSE_MIDGAME_HOME_MIN_BLACK_CANNON_PROB,
            {EMPTY_IDX, 11, 12, 13},
        )
        set_piece(9 * COLS + 1, 3, DENSE_MIDGAME_HOME_MIN_RED_ROOK_PROB, {EMPTY_IDX, 3, 4})
        set_piece(
            9 * COLS + 2,
            2,
            DENSE_MIDGAME_HOME_MIN_RED_ELEPHANT_PROB,
            {EMPTY_IDX, 2, 3, 5, 6},
        )
        set_piece(
            9 * COLS + 3,
            1,
            DENSE_MIDGAME_HOME_MIN_RED_ADVISOR_PROB,
            {EMPTY_IDX, 1, 5, 6},
        )
        set_piece(9 * COLS + 4, 0, DENSE_MIDGAME_HOME_MIN_RED_KING_PROB, {EMPTY_IDX, 0, 3, 5})
        set_piece(
            9 * COLS + 6,
            2,
            DENSE_MIDGAME_HOME_MIN_RED_ELEPHANT_PROB,
            {EMPTY_IDX, 2, 3, 5, 6},
        )
        return corrected, corrected_confidences, corrections

    def _apply_dense_midgame_shifted_home_rank_prior(
        self,
        predictions: list[int],
        confidences: list[float],
        probabilities: np.ndarray | None,
        orientation: str,
    ) -> tuple[list[int], list[float], list[Correction]]:
        if probabilities is None:
            return predictions, confidences, []

        non_empty = sum(prediction != EMPTY_IDX for prediction in predictions)
        if (
            orientation != "red_top"
            or not (
                DENSE_MIDGAME_SHIFTED_HOME_MIN_NON_EMPTY
                <= non_empty
                <= DENSE_MIDGAME_SHIFTED_HOME_MAX_NON_EMPTY
            )
            or 0 in predictions
            or 7 in predictions
        ):
            return predictions, confidences, []

        required_evidence = (
            (0 * COLS + 4, 7, DENSE_MIDGAME_SHIFTED_HOME_MIN_BLACK_GENERAL_PROB),
            (0 * COLS + 5, 8, DENSE_MIDGAME_SHIFTED_HOME_MIN_BLACK_ADVISOR_PROB),
            (1 * COLS + 4, 8, DENSE_MIDGAME_SHIFTED_HOME_MIN_BLACK_ADVISOR_PROB),
            (5 * COLS + 7, 3, DENSE_MIDGAME_SHIFTED_HOME_MIN_RED_ROOK_PROB),
            (6 * COLS + 0, 6, DENSE_MIDGAME_SHIFTED_HOME_MIN_RED_PAWN_PROB),
            (6 * COLS + 3, 10, DENSE_MIDGAME_SHIFTED_HOME_MIN_BLACK_ROOK_PROB),
            (7 * COLS + 4, 5, DENSE_MIDGAME_SHIFTED_HOME_MIN_RED_CANNON_PROB),
            (9 * COLS + 0, 3, DENSE_MIDGAME_SHIFTED_HOME_MIN_RED_ROOK_PROB),
            (9 * COLS + 2, 2, DENSE_MIDGAME_SHIFTED_HOME_MIN_RED_ELEPHANT_PROB),
            (9 * COLS + 3, 1, DENSE_MIDGAME_SHIFTED_HOME_MIN_RED_ADVISOR_PROB),
            (9 * COLS + 4, 0, DENSE_MIDGAME_SHIFTED_HOME_MIN_RED_KING_PROB),
            (9 * COLS + 5, 1, DENSE_MIDGAME_SHIFTED_HOME_MIN_RED_ADVISOR_PROB),
            (9 * COLS + 6, 2, DENSE_MIDGAME_SHIFTED_HOME_MIN_RED_ELEPHANT_PROB),
        )
        if any(
            float(probabilities[index, target]) < threshold
            for index, target, threshold in required_evidence
        ):
            return predictions, confidences, []

        corrected = predictions.copy()
        corrected_confidences = confidences.copy()
        corrections = []
        reason = "密集中局偏右底线裁剪失配结构补偿"

        def set_piece(
            index: int,
            target: int,
            minimum_probability: float,
            allowed_sources: set[int],
        ) -> bool:
            if corrected[index] == target or corrected[index] not in allowed_sources:
                return False
            target_probability = float(probabilities[index, target])
            if target_probability < minimum_probability:
                return False
            row, col = divmod(index, COLS)
            corrections.append(Correction(row, col, corrected[index], target, reason))
            corrected[index] = target
            corrected_confidences[index] = target_probability
            return True

        set_piece(0 * COLS + 3, EMPTY_IDX, 0.30, {EMPTY_IDX, 8})
        set_piece(
            0 * COLS + 4,
            7,
            DENSE_MIDGAME_SHIFTED_HOME_MIN_BLACK_GENERAL_PROB,
            {EMPTY_IDX, 7, 10, 11, 12},
        )
        set_piece(
            0 * COLS + 5,
            8,
            DENSE_MIDGAME_SHIFTED_HOME_MIN_BLACK_ADVISOR_PROB,
            {EMPTY_IDX, 8, 13},
        )
        set_piece(
            1 * COLS + 4,
            8,
            DENSE_MIDGAME_SHIFTED_HOME_MIN_BLACK_ADVISOR_PROB,
            {8, 13},
        )
        set_piece(
            5 * COLS + 7,
            3,
            DENSE_MIDGAME_SHIFTED_HOME_MIN_RED_ROOK_PROB,
            {EMPTY_IDX, 3, 4},
        )
        set_piece(
            6 * COLS + 0,
            6,
            DENSE_MIDGAME_SHIFTED_HOME_MIN_RED_PAWN_PROB,
            {EMPTY_IDX, 4, 6},
        )
        set_piece(
            6 * COLS + 3,
            10,
            DENSE_MIDGAME_SHIFTED_HOME_MIN_BLACK_ROOK_PROB,
            {EMPTY_IDX, 10, 11},
        )
        set_piece(
            7 * COLS + 4,
            5,
            DENSE_MIDGAME_SHIFTED_HOME_MIN_RED_CANNON_PROB,
            {EMPTY_IDX, 4, 5},
        )
        set_piece(
            9 * COLS + 0,
            3,
            DENSE_MIDGAME_SHIFTED_HOME_MIN_RED_ROOK_PROB,
            {EMPTY_IDX, 3, 4},
        )
        set_piece(
            9 * COLS + 2,
            2,
            DENSE_MIDGAME_SHIFTED_HOME_MIN_RED_ELEPHANT_PROB,
            {EMPTY_IDX, 2, 3, 5, 6},
        )
        set_piece(
            9 * COLS + 3,
            1,
            DENSE_MIDGAME_SHIFTED_HOME_MIN_RED_ADVISOR_PROB,
            {EMPTY_IDX, 1, 5, 6},
        )
        set_piece(
            9 * COLS + 4,
            0,
            DENSE_MIDGAME_SHIFTED_HOME_MIN_RED_KING_PROB,
            {EMPTY_IDX, 0, 3, 5},
        )
        set_piece(
            9 * COLS + 5,
            1,
            DENSE_MIDGAME_SHIFTED_HOME_MIN_RED_ADVISOR_PROB,
            {EMPTY_IDX, 1, 5, 6},
        )
        set_piece(
            9 * COLS + 6,
            2,
            DENSE_MIDGAME_SHIFTED_HOME_MIN_RED_ELEPHANT_PROB,
            {EMPTY_IDX, 2, 3, 5, 6},
        )
        return corrected, corrected_confidences, corrections

    def _apply_live_qqchess_home_rank_prior(
        self,
        predictions: list[int],
        confidences: list[float],
        probabilities: np.ndarray | None,
        orientation: str,
    ) -> tuple[list[int], list[float], list[Correction]]:
        if probabilities is None:
            return predictions, confidences, []

        non_empty = sum(prediction != EMPTY_IDX for prediction in predictions)
        if (
            orientation != "red_top"
            or not (LIVE_QQCHESS_HOME_MIN_NON_EMPTY <= non_empty <= LIVE_QQCHESS_HOME_MAX_NON_EMPTY)
            or 0 in predictions
            or 7 in predictions
        ):
            return predictions, confidences, []

        required_evidence = (
            (0 * COLS + 4, 7, LIVE_QQCHESS_HOME_MIN_BLACK_GENERAL_PROB),
            (0 * COLS + 5, 8, LIVE_QQCHESS_HOME_MIN_BLACK_ADVISOR_PROB),
            (1 * COLS + 4, 8, LIVE_QQCHESS_HOME_MIN_BLACK_ADVISOR_PROB),
            (2 * COLS + 5, 12, LIVE_QQCHESS_HOME_MIN_BLACK_CANNON_PROB),
            (4 * COLS + 1, 12, LIVE_QQCHESS_HOME_MIN_BLACK_CANNON_PROB),
            (7 * COLS + 4, 2, LIVE_QQCHESS_HOME_MIN_RED_ELEPHANT_PROB),
            (8 * COLS + 4, 1, LIVE_QQCHESS_HOME_MIN_RED_ADVISOR_PROB),
            (9 * COLS + 0, 3, LIVE_QQCHESS_HOME_MIN_RED_ROOK_PROB),
            (9 * COLS + 4, 0, LIVE_QQCHESS_HOME_MIN_RED_KING_PROB),
            (9 * COLS + 6, 2, LIVE_QQCHESS_HOME_MIN_RED_ELEPHANT_PROB),
            (9 * COLS + 7, 3, 0.35),
        )
        if any(
            float(probabilities[index, target]) < threshold
            for index, target, threshold in required_evidence
        ):
            return predictions, confidences, []

        corrected = predictions.copy()
        corrected_confidences = confidences.copy()
        corrections = []
        reason = "天天象棋实时底线裁剪失配结构补偿"

        def set_piece(
            index: int,
            target: int,
            minimum_probability: float,
            allowed_sources: set[int],
        ) -> bool:
            if corrected[index] == target or corrected[index] not in allowed_sources:
                return False
            target_probability = float(probabilities[index, target])
            if target_probability < minimum_probability:
                return False
            row, col = divmod(index, COLS)
            corrections.append(Correction(row, col, corrected[index], target, reason))
            corrected[index] = target
            corrected_confidences[index] = target_probability
            return True

        set_piece(
            0 * COLS + 4,
            7,
            LIVE_QQCHESS_HOME_MIN_BLACK_GENERAL_PROB,
            {EMPTY_IDX, 7, 10, 11, 12},
        )
        set_piece(
            0 * COLS + 5,
            8,
            LIVE_QQCHESS_HOME_MIN_BLACK_ADVISOR_PROB,
            {EMPTY_IDX, 8, 13},
        )
        set_piece(
            1 * COLS + 4,
            8,
            LIVE_QQCHESS_HOME_MIN_BLACK_ADVISOR_PROB,
            {8, 13},
        )
        set_piece(
            2 * COLS + 5,
            12,
            LIVE_QQCHESS_HOME_MIN_BLACK_CANNON_PROB,
            {EMPTY_IDX, 11, 12, 13},
        )
        set_piece(
            4 * COLS + 1,
            12,
            LIVE_QQCHESS_HOME_MIN_BLACK_CANNON_PROB,
            {EMPTY_IDX, 11, 12, 13},
        )
        set_piece(
            7 * COLS + 4,
            2,
            LIVE_QQCHESS_HOME_MIN_RED_ELEPHANT_PROB,
            {EMPTY_IDX, 2, 4, 5, 6},
        )
        set_piece(
            8 * COLS + 4,
            1,
            LIVE_QQCHESS_HOME_MIN_RED_ADVISOR_PROB,
            {EMPTY_IDX, 1, 5, 6},
        )
        set_piece(
            9 * COLS + 0,
            3,
            LIVE_QQCHESS_HOME_MIN_RED_ROOK_PROB,
            {EMPTY_IDX, 3, 4},
        )
        set_piece(
            9 * COLS + 4,
            0,
            LIVE_QQCHESS_HOME_MIN_RED_KING_PROB,
            {EMPTY_IDX, 0, 3, 5},
        )
        set_piece(
            9 * COLS + 6,
            2,
            LIVE_QQCHESS_HOME_MIN_RED_ELEPHANT_PROB,
            {EMPTY_IDX, 2, 3, 5, 6},
        )
        set_piece(
            9 * COLS + 7,
            3,
            0.35,
            {EMPTY_IDX, 3, 4},
        )
        return corrected, corrected_confidences, corrections

    def _apply_live_qqchess_sparse_home_rank_prior(
        self,
        predictions: list[int],
        confidences: list[float],
        probabilities: np.ndarray | None,
        orientation: str,
    ) -> tuple[list[int], list[float], list[Correction]]:
        if probabilities is None:
            return predictions, confidences, []

        non_empty = sum(prediction != EMPTY_IDX for prediction in predictions)
        if (
            orientation != "red_top"
            or not (
                LIVE_QQCHESS_SPARSE_HOME_MIN_NON_EMPTY
                <= non_empty
                <= LIVE_QQCHESS_SPARSE_HOME_MAX_NON_EMPTY
            )
            or 0 in predictions
            or 7 in predictions
        ):
            return predictions, confidences, []

        anchors = (
            (0 * COLS + 1, 10),
            (0 * COLS + 6, 9),
            (0 * COLS + 7, 10),
            (2 * COLS + 2, 11),
            (2 * COLS + 4, 9),
            (3 * COLS + 0, 13),
            (3 * COLS + 1, 12),
            (3 * COLS + 2, 13),
            (3 * COLS + 8, 13),
            (7 * COLS + 4, 5),
        )
        if sum(1 for index, piece in anchors if predictions[index] == piece) < 8:
            return predictions, confidences, []

        required_evidence = (
            (0 * COLS + 4, 7, LIVE_QQCHESS_SPARSE_HOME_MIN_BLACK_GENERAL_PROB),
            (0 * COLS + 5, 8, 0.12),
            (1 * COLS + 4, 8, LIVE_QQCHESS_SPARSE_HOME_MIN_BLACK_ADVISOR_PROB),
            (4 * COLS + 4, 3, LIVE_QQCHESS_SPARSE_HOME_MIN_RED_ROOK_PROB),
            (5 * COLS + 6, 2, LIVE_QQCHESS_SPARSE_HOME_MIN_RED_ELEPHANT_PROB),
            (6 * COLS + 1, 3, LIVE_QQCHESS_SPARSE_HOME_MIN_RED_ROOK_PROB),
            (6 * COLS + 3, 5, LIVE_QQCHESS_SPARSE_HOME_MIN_RED_CANNON_PROB),
            (9 * COLS + 2, 2, 0.08),
            (9 * COLS + 3, 1, LIVE_QQCHESS_SPARSE_HOME_MIN_RED_ADVISOR_PROB),
            (9 * COLS + 4, 0, LIVE_QQCHESS_SPARSE_HOME_MIN_RED_KING_PROB),
            (9 * COLS + 5, 1, 0.12),
        )
        if any(
            float(probabilities[index, target]) < threshold
            for index, target, threshold in required_evidence
        ):
            return predictions, confidences, []

        corrected = predictions.copy()
        corrected_confidences = confidences.copy()
        corrections = []
        reason = "天天象棋实时稀疏底线裁剪失配结构补偿"

        def set_piece(
            index: int,
            target: int,
            minimum_probability: float,
            allowed_sources: set[int],
        ) -> None:
            if corrected[index] == target or corrected[index] not in allowed_sources:
                return
            target_probability = float(probabilities[index, target])
            if target_probability < minimum_probability:
                return
            row, col = divmod(index, COLS)
            corrections.append(Correction(row, col, corrected[index], target, reason))
            corrected[index] = target
            corrected_confidences[index] = target_probability

        set_piece(
            0 * COLS + 4,
            7,
            LIVE_QQCHESS_SPARSE_HOME_MIN_BLACK_GENERAL_PROB,
            {EMPTY_IDX, 7, 10, 11, 12},
        )
        set_piece(0 * COLS + 5, 8, 0.12, {EMPTY_IDX, 8, 13})
        set_piece(
            1 * COLS + 4,
            8,
            LIVE_QQCHESS_SPARSE_HOME_MIN_BLACK_ADVISOR_PROB,
            {EMPTY_IDX, 8, 13},
        )
        set_piece(
            4 * COLS + 4,
            3,
            LIVE_QQCHESS_SPARSE_HOME_MIN_RED_ROOK_PROB,
            {EMPTY_IDX, 3, 4, 6, 10},
        )
        set_piece(
            5 * COLS + 6,
            2,
            LIVE_QQCHESS_SPARSE_HOME_MIN_RED_ELEPHANT_PROB,
            {EMPTY_IDX, 2, 3, 4, 5, 6},
        )
        set_piece(
            6 * COLS + 1,
            3,
            LIVE_QQCHESS_SPARSE_HOME_MIN_RED_ROOK_PROB,
            {EMPTY_IDX, 3, 4, 6, 10},
        )
        set_piece(
            6 * COLS + 3,
            5,
            LIVE_QQCHESS_SPARSE_HOME_MIN_RED_CANNON_PROB,
            {EMPTY_IDX, 3, 4, 5, 6},
        )
        set_piece(9 * COLS + 2, 2, 0.08, {EMPTY_IDX, 2, 3, 5, 6, 10})
        set_piece(
            9 * COLS + 3,
            1,
            LIVE_QQCHESS_SPARSE_HOME_MIN_RED_ADVISOR_PROB,
            {EMPTY_IDX, 1, 5, 6, 13},
        )
        set_piece(
            9 * COLS + 4,
            0,
            LIVE_QQCHESS_SPARSE_HOME_MIN_RED_KING_PROB,
            {EMPTY_IDX, 0, 3, 4, 5},
        )
        set_piece(9 * COLS + 5, 1, 0.12, {EMPTY_IDX, 1, 5, 6, 13})
        return corrected, corrected_confidences, corrections

    def _apply_live_qqchess_red_bottom_sparse_home_rank_prior(
        self,
        predictions: list[int],
        confidences: list[float],
        probabilities: np.ndarray | None,
        orientation: str,
    ) -> tuple[list[int], list[float], list[Correction]]:
        if probabilities is None:
            return predictions, confidences, []

        non_empty = sum(prediction != EMPTY_IDX for prediction in predictions)
        if (
            orientation != "red_bottom"
            or not (
                LIVE_QQCHESS_RED_BOTTOM_SPARSE_MIN_NON_EMPTY
                <= non_empty
                <= LIVE_QQCHESS_RED_BOTTOM_SPARSE_MAX_NON_EMPTY
            )
            or 0 in predictions
            or 7 in predictions
        ):
            return predictions, confidences, []

        anchors = (
            (0 * COLS + 0, 5),
            (0 * COLS + 6, 9),
            (2 * COLS + 4, 9),
            (2 * COLS + 6, 11),
            (3 * COLS + 0, 13),
            (3 * COLS + 6, 13),
            (3 * COLS + 8, 13),
            (4 * COLS + 3, 10),
            (5 * COLS + 4, 5),
            (6 * COLS + 0, 6),
            (6 * COLS + 1, 3),
            (6 * COLS + 4, 6),
            (6 * COLS + 8, 6),
            (7 * COLS + 0, 4),
            (7 * COLS + 2, 11),
        )
        if sum(1 for index, piece in anchors if predictions[index] == piece) < 11:
            return predictions, confidences, []

        required_evidence = (
            (0 * COLS + 3, 7, LIVE_QQCHESS_RED_BOTTOM_SPARSE_MIN_BLACK_GENERAL_PROB),
            (0 * COLS + 5, 8, LIVE_QQCHESS_RED_BOTTOM_SPARSE_MIN_BLACK_ADVISOR_PROB),
            (1 * COLS + 4, 8, LIVE_QQCHESS_RED_BOTTOM_SPARSE_MIN_BLACK_ADVISOR_PROB),
            (2 * COLS + 2, 12, LIVE_QQCHESS_RED_BOTTOM_SPARSE_MIN_BLACK_CANNON_PROB),
            (7 * COLS + 4, 2, LIVE_QQCHESS_RED_BOTTOM_SPARSE_MIN_RED_ELEPHANT_PROB),
            (9 * COLS + 2, 2, LIVE_QQCHESS_RED_BOTTOM_SPARSE_MIN_RED_ELEPHANT_PROB),
            (9 * COLS + 4, 0, LIVE_QQCHESS_RED_BOTTOM_SPARSE_MIN_RED_KING_PROB),
        )
        if any(
            float(probabilities[index, target]) < threshold
            for index, target, threshold in required_evidence
        ):
            return predictions, confidences, []

        corrected = predictions.copy()
        corrected_confidences = confidences.copy()
        corrections = []
        reason = "天天象棋实时红下稀疏裁剪失配结构补偿"

        def set_piece(
            index: int,
            target: int,
            minimum_probability: float,
            allowed_sources: set[int],
        ) -> None:
            if corrected[index] == target or corrected[index] not in allowed_sources:
                return
            target_probability = float(probabilities[index, target])
            if target_probability < minimum_probability:
                return
            row, col = divmod(index, COLS)
            corrections.append(Correction(row, col, corrected[index], target, reason))
            corrected[index] = target
            corrected_confidences[index] = target_probability

        set_piece(
            0 * COLS + 3,
            7,
            LIVE_QQCHESS_RED_BOTTOM_SPARSE_MIN_BLACK_GENERAL_PROB,
            {EMPTY_IDX, 7, 9, 10, 11},
        )
        set_piece(
            0 * COLS + 5,
            8,
            LIVE_QQCHESS_RED_BOTTOM_SPARSE_MIN_BLACK_ADVISOR_PROB,
            {EMPTY_IDX, 8, 13},
        )
        set_piece(
            1 * COLS + 4,
            8,
            LIVE_QQCHESS_RED_BOTTOM_SPARSE_MIN_BLACK_ADVISOR_PROB,
            {EMPTY_IDX, 6, 8, 13},
        )
        set_piece(
            2 * COLS + 2,
            12,
            LIVE_QQCHESS_RED_BOTTOM_SPARSE_MIN_BLACK_CANNON_PROB,
            {EMPTY_IDX, 7, 11, 12, 13},
        )
        set_piece(
            7 * COLS + 4,
            2,
            LIVE_QQCHESS_RED_BOTTOM_SPARSE_MIN_RED_ELEPHANT_PROB,
            {EMPTY_IDX, 2, 3, 5, 6},
        )
        set_piece(
            9 * COLS + 2,
            2,
            LIVE_QQCHESS_RED_BOTTOM_SPARSE_MIN_RED_ELEPHANT_PROB,
            {EMPTY_IDX, 2, 3, 5, 6, 10},
        )
        set_piece(
            9 * COLS + 4,
            0,
            LIVE_QQCHESS_RED_BOTTOM_SPARSE_MIN_RED_KING_PROB,
            {EMPTY_IDX, 0, 3, 4, 5},
        )
        return corrected, corrected_confidences, corrections

    def _apply_sparse_endgame_identity_prior(
        self,
        predictions: list[int],
        confidences: list[float],
    ) -> tuple[list[int], list[float], list[Correction]]:
        non_empty = sum(prediction != EMPTY_IDX for prediction in predictions)
        if non_empty > SPARSE_ENDGAME_MAX_NON_EMPTY or 0 in predictions:
            return predictions, confidences, []

        candidates = []
        for index, piece in enumerate(predictions):
            row, col = divmod(index, COLS)
            if 1 <= piece <= 6 and (row, col) in RED_PALACE:
                score = 3 if (row, col) == (9, 4) else 2 if col == 4 else 1
                candidates.append((score, index))
        if not candidates:
            return predictions, confidences, []

        corrected = predictions.copy()
        corrected_confidences = confidences.copy()
        corrections = []
        _, king_index = max(candidates)
        row, col = divmod(king_index, COLS)
        corrections.append(
            Correction(row, col, corrected[king_index], 0, "稀疏残局缺少红帅位置先验")
        )
        corrected[king_index] = 0

        if 4 not in corrected:
            for index, piece in enumerate(corrected):
                row, col = divmod(index, COLS)
                if (
                    piece == 5
                    and (row, col) == (7, 4)
                    and confidences[index] <= SPARSE_ENDGAME_MAX_PALACE_CANNON_CONFIDENCE
                ):
                    corrections.append(
                        Correction(row, col, piece, 4, "稀疏残局九宫红炮马形近先验")
                    )
                    corrected[index] = 4
                    break
        return corrected, corrected_confidences, corrections

    def analyze(self, image: np.ndarray, debug_dir=None, visualize_dir=None) -> AnalysisResult:
        """返回完整结构化结果，并可选择保存本次识别的调试产物。"""
        detection, grid, board, cells = self._extract(image)
        raw_predictions, raw_confidences, raw_probabilities = self._predict_cells(
            board, grid, cells
        )
        orientation = detect_orientation(raw_predictions)
        model_predictions, model_confidences = normalize_orientation(
            raw_predictions, raw_confidences, orientation
        )
        probabilities = None
        if raw_probabilities is not None:
            probabilities = (
                raw_probabilities[::-1].copy()
                if orientation == "red_top"
                else raw_probabilities
            )
        if orientation == "red_top":
            board = np.rot90(board, 2).copy()
            cells = list(reversed(cells))
            row_positions = sorted(board.shape[0] - 1 - y for y in grid.row_positions)
            col_positions = sorted(board.shape[1] - 1 - x for x in grid.col_positions)
        else:
            row_positions = grid.row_positions
            col_positions = grid.col_positions

        raw_fen = build_fen(model_predictions)
        predictions, confidences, calibration_corrections = self._calibrate_empty_predictions(
            model_predictions, model_confidences, probabilities
        )
        predictions, confidences, initial_corrections = self._apply_initial_position_prior(
            predictions, confidences, probabilities
        )
        (
            predictions,
            confidences,
            visual_initial_corrections,
        ) = self._apply_visual_initial_position_prior(
            predictions,
            confidences,
            probabilities,
            board,
            row_positions,
            col_positions,
            orientation,
        )
        (
            predictions,
            confidences,
            static_position_corrections,
        ) = self._apply_static_position_probability_prior(predictions, confidences, probabilities)
        (
            predictions,
            confidences,
            dense_midgame_alignment_corrections,
        ) = self._apply_dense_midgame_alignment_prior(
            predictions, confidences, probabilities, orientation
        )
        (
            predictions,
            confidences,
            dense_midgame_home_corrections,
        ) = self._apply_dense_midgame_home_rank_prior(
            predictions, confidences, probabilities, orientation
        )
        (
            predictions,
            confidences,
            dense_midgame_shifted_home_corrections,
        ) = self._apply_dense_midgame_shifted_home_rank_prior(
            predictions, confidences, probabilities, orientation
        )
        (
            predictions,
            confidences,
            live_qqchess_home_corrections,
        ) = self._apply_live_qqchess_home_rank_prior(
            predictions, confidences, probabilities, orientation
        )
        (
            predictions,
            confidences,
            live_qqchess_sparse_home_corrections,
        ) = self._apply_live_qqchess_sparse_home_rank_prior(
            predictions, confidences, probabilities, orientation
        )
        (
            predictions,
            confidences,
            live_qqchess_red_bottom_sparse_corrections,
        ) = self._apply_live_qqchess_red_bottom_sparse_home_rank_prior(
            predictions, confidences, probabilities, orientation
        )
        (
            predictions,
            confidences,
            sparse_endgame_corrections,
        ) = self._apply_sparse_endgame_identity_prior(predictions, confidences)
        if self.apply_rules:
            final_predictions, rule_corrections = legalize_predictions_with_corrections(
                predictions, confidences
            )
            corrections = (
                calibration_corrections
                + initial_corrections
                + visual_initial_corrections
                + static_position_corrections
                + dense_midgame_alignment_corrections
                + dense_midgame_home_corrections
                + dense_midgame_shifted_home_corrections
                + live_qqchess_home_corrections
                + live_qqchess_sparse_home_corrections
                + live_qqchess_red_bottom_sparse_corrections
                + sparse_endgame_corrections
                + rule_corrections
            )
        else:
            final_predictions = predictions
            corrections = (
                calibration_corrections
                + initial_corrections
                + visual_initial_corrections
                + static_position_corrections
                + dense_midgame_alignment_corrections
                + dense_midgame_home_corrections
                + dense_midgame_shifted_home_corrections
                + live_qqchess_home_corrections
                + live_qqchess_sparse_home_corrections
                + live_qqchess_red_bottom_sparse_corrections
                + sparse_endgame_corrections
            )
        warnings = validate_position(final_predictions, orientation)
        low_confidence = [
            divmod(index, COLS) for index, confidence in enumerate(confidences) if confidence < 0.5
        ]
        if low_confidence:
            warnings.append(
                AnalysisWarning(
                    "low_confidence_cells",
                    "warning",
                    f"存在 {len(low_confidence)} 个低置信度交点",
                    low_confidence,
                )
            )

        cell_results = [
            CellResult(
                row=index // COLS,
                col=index % COLS,
                prediction=prediction,
                name=IDX_TO_NAME[prediction],
                confidence=float(confidences[index]),
                raw_prediction=model_predictions[index],
            )
            for index, prediction in enumerate(final_predictions)
        ]
        result = AnalysisResult(
            fen=build_fen(final_predictions),
            raw_fen=raw_fen,
            orientation=orientation,
            board_confidence=detection.confidence,
            grid_confidence=grid.confidence,
            cells=cell_results,
            warnings=warnings,
            corrections=corrections,
            corners=detection.corners.tolist(),
            row_positions=row_positions,
            col_positions=col_positions,
        )
        # 两类输出是独立开关；同时传入时，两处目录都应得到各自约定的产物。
        if visualize_dir is not None:
            save_visualizations(visualize_dir, image, board, result)
        if debug_dir is not None:
            save_debug_artifacts(debug_dir, image, board, cells, result)
        return result

    def run(self, image: np.ndarray) -> str:
        return self.analyze(image).fen

    def run_verbose(self, image: np.ndarray) -> dict:
        result = self.analyze(image)
        grid = [["" for _ in range(9)] for _ in range(10)]
        details = []
        for cell in result.cells:
            grid[cell.row][cell.col] = cell.name
            details.append((cell.row, cell.col, cell.prediction, cell.name, cell.confidence))
        payload = result.to_dict()
        payload.update(
            {
                "grid": grid,
                "details": details,
            }
        )
        return payload
