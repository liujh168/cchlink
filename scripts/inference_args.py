from argparse import ArgumentParser


def add_prior_level(parser: ArgumentParser) -> None:
    parser.add_argument(
        "--prior-level",
        type=int,
        choices=(0, 1, 2),
        default=2,
        help="0 仅空位校准，1 加通用先验和规则纠错，2 启用全部后处理（默认）",
    )
