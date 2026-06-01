import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.historical_ingestion import load_historical_matches
from src.data.loaders import load_teams
from src.models.dixon_coles import fit_dc_params, predict_score_matrix
from src.strategy.pool_game_theory import compute_pick_ev, compute_pool_distribution
from src.utils.config_loader import load_config
from src.utils.logging_config import setup_logging


DEFAULT_FIXTURES = "data/processed/fixtures_matchday1.json"
HOST_TEAMS = {"USA", "MEX", "CAN"}


def load_fixtures(path: str, matchday: int) -> list[dict]:
    fixtures = json.loads(Path(path).read_text(encoding="utf-8"))
    return [f for f in fixtures if int(f["matchday"]) == matchday]


def validate_fixtures(fixtures: list[dict], valid_teams: set[str]) -> None:
    for f in fixtures:
        home = f["home_team"]
        away = f["away_team"]
        host = f.get("host_team", "")
        if home not in valid_teams or away not in valid_teams:
            raise RuntimeError(f"Invalid fixture teams: {home} vs {away}")
        if host and host not in HOST_TEAMS:
            raise RuntimeError(f"Invalid host_team for World Cup host advantage: {host}")
        if host and host not in {home, away}:
            raise RuntimeError(f"host_team must participate in fixture: {host}")


def fixture_context(fixture: dict) -> dict:
    return {
        "neutral": bool(fixture.get("neutral", True)),
        "host_team": fixture.get("host_team", ""),
    }


def top_scores(matrix: np.ndarray, n: int) -> list[tuple[int, int, float]]:
    flat_idx = np.argsort(matrix.ravel())[::-1][:n]
    out = []
    for idx in flat_idx:
        home_goals, away_goals = np.unravel_index(idx, matrix.shape)
        out.append((int(home_goals), int(away_goals), float(matrix[home_goals, away_goals])))
    return out


def one_x_two(matrix: np.ndarray) -> tuple[float, float, float]:
    home_win = float(np.tril(matrix, k=-1).sum())
    draw = float(np.trace(matrix))
    away_win = float(np.triu(matrix, k=1).sum())
    return home_win, draw, away_win


def best_ev_pick(matrix: np.ndarray, config, favorite_is_home: bool) -> tuple[int, int, float, float, float]:
    pool = compute_pool_distribution(matrix, config, favorite_is_home=favorite_is_home)
    best: tuple[int, int, float, float, float] | None = None
    for h in range(matrix.shape[0]):
        for a in range(matrix.shape[1]):
            model_prob = float(matrix[h, a])
            pool_share = float(pool[h, a])
            ev = compute_pick_ev(model_prob, pool_share, points_if_hit=1.0, config=config)
            if best is None or ev > best[4]:
                best = (h, a, model_prob, pool_share, ev)
    assert best is not None
    return best


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matchday", type=int, default=1)
    parser.add_argument("--fixtures", default=DEFAULT_FIXTURES)
    parser.add_argument("--top-n", type=int, default=5)
    parser.add_argument("--max-goals", type=int, default=8)
    parser.add_argument("--include-ev", action="store_true")
    args = parser.parse_args()

    setup_logging()
    config = load_config()
    teams = load_teams()
    fixtures = load_fixtures(args.fixtures, args.matchday)
    validate_fixtures(fixtures, {t.code for t in teams})

    history = load_historical_matches(teams, config)
    params = fit_dc_params(history, teams, config)

    report = []
    for fixture in fixtures:
        home = fixture["home_team"]
        away = fixture["away_team"]
        matrix = predict_score_matrix(
            home,
            away,
            params,
            context=fixture_context(fixture),
            max_goals=args.max_goals,
        )
        home_win, draw, away_win = one_x_two(matrix)
        favorite_is_home = home_win >= away_win
        item = {
            "match_id": fixture["match_id"],
            "matchday": fixture["matchday"],
            "group": fixture["group"],
            "home_team": home,
            "away_team": away,
            "neutral": fixture.get("neutral", True),
            "host_team": fixture.get("host_team", ""),
            "home_win_prob": home_win,
            "draw_prob": draw,
            "away_win_prob": away_win,
            "top_scores": [
                {"score": f"{h}-{a}", "probability": p}
                for h, a, p in top_scores(matrix, args.top_n)
            ],
        }
        if args.include_ev:
            h, a, model_prob, pool_share, ev = best_ev_pick(matrix, config, favorite_is_home)
            item["recommended_ev_pick"] = {
                "score": f"{h}-{a}",
                "model_probability": model_prob,
                "estimated_pool_share": pool_share,
                "ev": ev,
            }
        report.append(item)

    Path("output").mkdir(exist_ok=True)
    out_path = Path(f"output/matchday_{args.matchday}_predictions.json")
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    for item in report:
        print(f"{item['home_team']} vs {item['away_team']}")
        print(
            "  1X2:",
            f"H={item['home_win_prob']:.3f}",
            f"D={item['draw_prob']:.3f}",
            f"A={item['away_win_prob']:.3f}",
        )
        print("  Top scores:", ", ".join(f"{s['score']} ({s['probability']:.3f})" for s in item["top_scores"]))
        if "recommended_ev_pick" in item:
            evp = item["recommended_ev_pick"]
            print(
                "  EV pick:",
                f"{evp['score']} prob={evp['model_probability']:.3f}",
                f"pool={evp['estimated_pool_share']:.3f}",
                f"ev={evp['ev']:.3f}",
            )


if __name__ == "__main__":
    main()
