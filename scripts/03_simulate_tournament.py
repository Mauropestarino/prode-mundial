import argparse
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.historical_ingestion import load_historical_matches
from src.data.loaders import load_players, load_teams
from src.models.dixon_coles import fit_dc_params
from src.simulation.tournament import simulate_tournament, summarize_runs
from src.utils.config_loader import load_config
from src.utils.logging_config import setup_logging
from src.utils.rng import build_rng


def is_synthetic_team(code: str) -> bool:
    if (not code.isalpha()) or (len(code) != 3) or (code != code.upper()):
        return True
    if code[0] in "ABCDEFGHIJKL" and code[1] in "ABCD" and code[2] == "X":
        return True
    return False


def validate_production_teams(teams: list) -> None:
    if len(teams) != 48:
        raise RuntimeError(
            "Invalid dataset: expected 48 real teams. "
            "Synthetic fallback is not allowed in production runs."
        )
    if any(is_synthetic_team(t.code) for t in teams):
        raise RuntimeError(
            "Invalid dataset: expected 48 real teams. "
            "Synthetic fallback is not allowed in production runs."
        )
    group_counts: dict[str, int] = {}
    for t in teams:
        group_counts[t.group] = group_counts.get(t.group, 0) + 1
    required_groups = list("ABCDEFGHIJKL")
    if set(group_counts.keys()) != set(required_groups):
        raise RuntimeError(
            "Invalid dataset: expected 48 real teams. "
            "Synthetic fallback is not allowed in production runs."
        )
    if any(group_counts[g] != 4 for g in required_groups):
        raise RuntimeError(
            "Invalid dataset: expected 48 real teams. "
            "Synthetic fallback is not allowed in production runs."
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("n", nargs="?", type=int, default=None)
    parser.add_argument("--allow-synthetic", action="store_true", default=False)
    args = parser.parse_args()
    setup_logging()
    logger = logging.getLogger(__name__)
    config = load_config()
    if args.n is not None:
        config.n_simulations = args.n
    rng = build_rng(config)
    teams = load_teams()
    if not args.allow_synthetic:
        try:
            validate_production_teams(teams)
        except RuntimeError:
            logger.error("Simulation aborted: synthetic or incomplete dataset detected.")
            raise
    players = load_players(teams)
    history = load_historical_matches(teams, config)
    params = fit_dc_params(history, teams, config)
    runs = simulate_tournament(config.n_simulations, params, teams, players, config, rng)
    summary = summarize_runs(runs)
    Path("output").mkdir(exist_ok=True)
    Path("output/simulation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    Path("output/simulation_runs.json").write_text(
        json.dumps([asdict(r) for r in runs[:200]], indent=2), encoding="utf-8"
    )
    logger.info("Tournament simulations complete.")


if __name__ == "__main__":
    main()
