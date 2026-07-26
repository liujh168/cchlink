from PIL import Image

from scripts.capture_qqchess_fen import fen_to_layout, fen_with_side, save_rendered_board
from src.standard_board import STANDARD_INITIAL_FEN, layout_to_fen


def test_fen_with_side_marks_red_or_black_to_move():
    assert fen_with_side("9/9/9/9/9/9/9/9/9/9", "red").endswith(" w - - 0 1")
    assert fen_with_side("9/9/9/9/9/9/9/9/9/9", "black").endswith(" b - - 0 1")


def test_fen_to_layout_round_trips_standard_initial_board():
    layout = fen_to_layout(STANDARD_INITIAL_FEN)

    assert layout_to_fen(layout) == STANDARD_INITIAL_FEN


def test_save_rendered_board_creates_image_from_fen(tmp_path):
    path = tmp_path / "fen_board.png"

    save_rendered_board(STANDARD_INITIAL_FEN, path, style="screen", scale=1, orientation="red_top")

    image = Image.open(path)
    assert image.size == (450, 500)
