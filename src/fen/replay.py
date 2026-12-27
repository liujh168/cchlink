"""按红下黑上的 ICCS 坐标逐手推演，为截图提供独立于识别模型的标签。"""

import re
from collections.abc import Iterable

from src.fen.fen_builder import COLS, EMPTY_IDX, FEN_TO_IDX, IDX_TO_FEN, build_fen, parse_fen
from src.fen.rules import BLACK_PALACE, RED_PALACE, validate_position
from src.standard_board import STANDARD_INITIAL_FEN


def _square(file: str, rank: str) -> int:
    return (9 - int(rank)) * COLS + ord(file) - ord("a")


def _can_reach(board: list[int], start: int, end: int) -> bool:
    """检查子力走法及阻挡。调用方负责检查行棋方、目标归属和自将。"""
    if start == end:
        return False
    row, col = divmod(start, COLS)
    y, x = divmod(end, COLS)
    dy, dx = y - row, x - col
    height, width = abs(dy), abs(dx)
    symbol = IDX_TO_FEN[board[start]]
    red = symbol.isupper()
    kind = symbol.upper()
    if kind in ("R", "C"):
        if dx and dy:
            return False
        first, last = sorted((start, end))
        step = COLS if dy else 1
        blockers = sum(board[i] != EMPTY_IDX for i in range(first + step, last, step))
        return blockers == (1 if kind == "C" and board[end] != EMPTY_IDX else 0)
    if kind == "N":
        if (height, width) == (2, 1):
            return board[start + dy // 2 * COLS] == EMPTY_IDX
        if (height, width) == (1, 2):
            return board[start + dx // 2] == EMPTY_IDX
        return False
    if kind == "B":
        return (
            height == width == 2
            and (y >= 5) == red
            and board[(start + end) // 2] == EMPTY_IDX
        )
    if kind == "P":
        crossed = row < 5 if red else row >= 5
        return (dx == 0 and dy == (-1 if red else 1)) or (crossed and dy == 0 and width == 1)
    palace = RED_PALACE if red else BLACK_PALACE
    if kind == "A":
        return (y, x) in palace and height == width == 1
    if kind == "K":
        if dx == 0 and IDX_TO_FEN[board[end]] == symbol.swapcase():
            first, last = sorted((start, end))
            return all(board[i] == EMPTY_IDX for i in range(first + COLS, last, COLS))
        return (y, x) in palace and height + width == 1
    return False


def _in_check(board: list[int], red: bool) -> bool:
    king = board.index(FEN_TO_IDX["K" if red else "k"])
    return any(
        _can_reach(board, i, king)
        for i, piece in enumerate(board)
        if piece != EMPTY_IDX and IDX_TO_FEN[piece].isupper() != red
    )


def _advance(board: list[int], move: str, red: bool) -> list[int]:
    match = re.fullmatch(r"([a-i])([0-9])-?([a-i])([0-9])", move.lower())
    if not match:
        raise ValueError("请使用 h2e2 或 H2-E2 形式的坐标")
    start = _square(match[1], match[2])
    end = _square(match[3], match[4])
    piece, target = IDX_TO_FEN[board[start]], IDX_TO_FEN[board[end]]
    if not piece or piece.isupper() != red:
        raise ValueError("起点没有行棋方的棋子")
    if target and target.isupper() == red:
        raise ValueError("终点有己方棋子")
    if target.upper() == "K":
        raise ValueError("不能直接吃掉将帅")
    if not _can_reach(board, start, end):
        raise ValueError("走法不符或路径受阻")
    after = board.copy()
    after[end], after[start] = board[start], EMPTY_IDX
    if _in_check(after, red):
        raise ValueError("走后己方将帅受攻或将帅照面")
    return after


def replay_moves(
    moves: Iterable[str], initial_fen: str = STANDARD_INITIAL_FEN, side: str = "red"
) -> list[str]:
    """返回起始局面及每一手后的棋盘 FEN。整局校验成功后才返回标签。"""
    if side not in ("red", "black"):
        raise ValueError("先行方必须为 red 或 black")
    red = side == "red"
    board = parse_fen(initial_fen)
    warnings = validate_position(board, "red_bottom")
    if warnings:
        raise ValueError(f"起始局面无效，{warnings[0].message}")
    if _in_check(board, not red):
        raise ValueError("起始局面的非行棋方已被将军")
    positions = [initial_fen]
    for ply, move in enumerate(moves, 1):
        try:
            board = _advance(board, move, red)
        except ValueError as error:
            raise ValueError(f"第 {ply} 手 {move!r} 无效，{error}") from error
        positions.append(build_fen(board))
        red = not red
    return positions
