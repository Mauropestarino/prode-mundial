import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.historical_ingestion import load_historical_matches
from src.data.loaders import load_teams
from src.models.dixon_coles import fit_dc_params
from src.utils.config_loader import load_config
from src.utils.logging_config import setup_logging


def main() -> None:
    setup_logging()
    config = load_config()
    teams = load_teams()
    history = load_historical_matches(teams, config)
    params = fit_dc_params(history, teams, config)
    Path("output").mkdir(exist_ok=True)
    Path("output/dc_params.json").write_text(json.dumps(asdict(params), indent=2), encoding="utf-8")
    logging.getLogger(__name__).info("Dixon-Coles model fitted.")


if __name__ == "__main__":
    main()
