import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.logging_config import setup_logging


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matchday", required=True, type=int)
    parser.add_argument("--phase", required=True, type=str)
    args = parser.parse_args()
    setup_logging()
    logging.getLogger(__name__).info(
        "Live update placeholder for matchday=%s phase=%s", args.matchday, args.phase
    )


if __name__ == "__main__":
    main()
