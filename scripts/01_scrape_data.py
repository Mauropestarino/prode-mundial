import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.logging_config import setup_logging


def main() -> None:
    setup_logging()
    logging.getLogger(__name__).info("Data scraping step completed (no-op fallback).")


if __name__ == "__main__":
    main()
