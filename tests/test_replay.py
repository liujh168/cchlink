import csv
import sys

import pytest

from scripts import replay_game
from src.fen.fen_builder import parse_fen
from src.fen.replay import replay_moves
from src.standard_board import STANDARD_INITIAL_FEN


def test_replay_opening_preserves_orientation_and_records_every_ply():
    assert replay_moves(["H2-E2", "h9g7"]) == [
        STANDARD_INITIAL_FEN,
        "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C2C4/9/RNBAKABNR",
        "rnbakab1r/9/1c4nc1/p1p1p1p1p/9/9/P1P1P1P1P/1C2C4/9/RNBAKABNR",
    ]


@pytest.mark.parametrize(
    "moves",
    [
        "a0a2 a9a7",
        "c0e2 c9e7",
        "d0e1 f9e8 e0d0 e9f9",
        "a3a4 i6i5 a4a5 i5i4 a5b5 i4h4",
    ],
)
def test_legal_piece_moves_and_captures(moves):
    positions = replay_moves(moves.split())
    assert len(positions) == len(moves.split()) + 1


def test_cannon_captures_leave_both_screens_on_board():
    positions = replay_moves(["b2b9", "h7h0"])
    assert positions[-1] == "rCbakabnr/9/1c7/p1p1p1p1p/9/9/P1P1P1P1P/7C1/9/RNBAKABcR"


@pytest.mark.parametrize(
    "moves",
    [
        "j2e2",  # 坐标越界
        "b0d1",  # 象蹩马腿
        "b2b1 a6a5 c0a2",  # 炮塞象眼
        "a0a4",  # 车不能穿兵
        "b2b7",  # 炮吃子缺炮架
        "b2b8",  # 炮移到空位不能跳子
        "a3b3",  # 未过河
        "a3a4 i6i5 a4a3",  # 兵不能后退
        "a6a5",  # 轮次错误
        "a0b0",  # 己方棋子
        "a1a2",  # 起点无子
        "d0d1",  # 仕不能直走
        "e0e2",  # 帅不能跳格
    ],
)
def test_reject_illegal_sequence_at_correct_ply(moves):
    steps = moves.split()
    with pytest.raises(ValueError, match=f"第 {len(steps)} 手"):
        replay_moves(steps)


@pytest.mark.parametrize(
    "fen, move",
    [
        ("4k4/9/9/9/4P4/9/9/9/9/4K4", "e5d5"),
        ("3kr4/9/9/9/9/4R4/9/9/9/4K4", "e4d4"),
        ("3k5/9/9/9/9/9/9/4K4/9/9", "e2e3"),
        ("3k5/9/9/9/9/2B6/9/9/9/4K4", "c4e6"),
        ("3k5/9/9/9/9/9/9/3A5/9/4K4", "d2c3"),
    ],
)
def test_illegal_custom_position_move(fen, move):
    with pytest.raises(ValueError, match="第 1 手"):
        replay_moves([move], fen)


def test_black_to_move_must_answer_check():
    fen = "4k4/9/9/9/9/4R4/9/9/9/4K4"
    with pytest.raises(ValueError, match="非行棋方"):
        replay_moves([], fen)
    assert replay_moves(["e9d9"], fen, "black")[-1].startswith("3k5/")


@pytest.mark.parametrize("row", ["8", "91", "45", "x8", "09"])
def test_invalid_fen_rows(row):
    with pytest.raises(ValueError):
        parse_fen(row + "/9" * 9)


def test_cli_validates_before_writing_and_groups_by_game(tmp_path, monkeypatch):
    moves = tmp_path / "moves.txt"
    out = tmp_path / "positions.csv"
    monkeypatch.setattr(
        sys, "argv", ["replay_game", str(moves), "--game-id", "g1", "--output", str(out)]
    )
    moves.write_text("h2e2 h9g7 a3b3")
    with pytest.raises(SystemExit):
        replay_game.main()
    assert not out.exists()

    moves.write_text("h2e2\nh9g7")
    replay_game.main()
    with out.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert [r["group"] for r in rows] == ["g1"] * 3
    assert [r["ply"] for r in rows] == ["0", "1", "2"]
    assert [r["side_to_move"] for r in rows] == ["red", "black", "red"]
    assert [r["expected_fen"] for r in rows] == replay_moves(["h2e2", "h9g7"])
    with pytest.raises(SystemExit):
        replay_game.main()
