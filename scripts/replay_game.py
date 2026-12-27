"""把单局坐标走子记录转换为逐手截图标注表。"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.fen.replay import replay_moves
from src.standard_board import STANDARD_INITIAL_FEN


def main():
    parser = argparse.ArgumentParser(description="校验一局 ICCS 走法，生成逐手 FEN")
    parser.add_argument("moves", type=Path, help="空白分隔的坐标走法文本，例 h2e2 h9g7")
    parser.add_argument("--game-id", required=True, help="同一对局的固定分组标识")
    parser.add_argument("--initial-fen", default=STANDARD_INITIAL_FEN, help="起始布局 FEN")
    parser.add_argument("--side", default="red", choices=("red", "black"), help="先行方")
    parser.add_argument("--output", required=True, type=Path, help="新建 CSV 路径")
    args = parser.parse_args()
    group = args.game_id.strip()
    if not group:
        parser.error("对局标识不能为空")
    try:
        moves = args.moves.read_text(encoding="utf-8-sig").split()
        if not moves:
            parser.error("走法记录为空")
        positions = replay_moves(moves, args.initial_fen, args.side)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["group", "ply", "move", "expected_fen", "side_to_move"])
            side = args.side
            for ply, fen in enumerate(positions):
                writer.writerow([group, ply, moves[ply - 1] if ply else "", fen, side])
                side = "black" if side == "red" else "red"
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(f"已保存 {len(positions)} 个局面到 {args.output}")


if __name__ == "__main__":
    main()
