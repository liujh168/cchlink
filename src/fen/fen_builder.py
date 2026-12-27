IDX_TO_FEN = {
    0: "K",
    1: "A",
    2: "B",
    3: "R",
    4: "N",
    5: "C",
    6: "P",
    7: "k",
    8: "a",
    9: "b",
    10: "r",
    11: "n",
    12: "c",
    13: "p",
    14: "",
}

IDX_TO_NAME = {
    0: "红帅",
    1: "红仕",
    2: "红相",
    3: "红俥",
    4: "红马",
    5: "红炮",
    6: "红兵",
    7: "黑将",
    8: "黑士",
    9: "黑象",
    10: "黑车",
    11: "黑马",
    12: "黑炮",
    13: "黑卒",
    14: "空",
}

EMPTY_IDX = 14
ROWS = 10
COLS = 9
FEN_TO_IDX = {symbol: index for index, symbol in IDX_TO_FEN.items() if symbol}


def parse_fen(fen: str) -> list[int]:
    """把仅含棋盘布局的规范 FEN 展开为 90 个类别索引。"""
    rows = fen.split("/")
    if len(rows) != ROWS:
        raise ValueError("FEN 必须有 10 行")
    board = []
    for number, row in enumerate(rows, 1):
        for char in row:
            if char in "123456789":
                board.extend([EMPTY_IDX] * int(char))
            elif char in FEN_TO_IDX:
                board.append(FEN_TO_IDX[char])
            else:
                raise ValueError(f"FEN 第 {number} 行含无效字符 {char!r}")
        if len(board) != number * COLS:
            raise ValueError(f"FEN 第 {number} 行必须有 9 格")
    if build_fen(board) != fen:
        raise ValueError("FEN 中连续空格应合并为一个数字")
    return board


def build_fen(predictions: list[int]) -> str:
    if len(predictions) != ROWS * COLS:
        raise ValueError(f"预测结果应为 {ROWS * COLS} 个，实际得到 {len(predictions)} 个")

    rows = []
    for row in range(ROWS):
        row_str = ""
        empty_count = 0
        for col in range(COLS):
            idx = row * COLS + col
            pred = predictions[idx]

            if pred == EMPTY_IDX:
                empty_count += 1
            else:
                if empty_count > 0:
                    row_str += str(empty_count)
                    empty_count = 0
                fen_char = IDX_TO_FEN.get(pred, "")
                row_str += fen_char

        if empty_count > 0:
            row_str += str(empty_count)

        rows.append(row_str)

    return "/".join(rows)
