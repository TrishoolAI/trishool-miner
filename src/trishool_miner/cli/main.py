import argparse
from collections.abc import Sequence

from trishool_miner import __version__


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="trishool-miner")
    parser.add_argument("--version", action="version", version=f"trishool-miner {__version__}")
    parser.parse_args(argv)
