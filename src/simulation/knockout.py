from __future__ import annotations

import logging

import numpy as np

from src.models.data_models import DCParams, MatchResult
from src.simulation.match_engine import MatchContext, simulate_match

logger = logging.getLogger(__name__)


def validate_real_team_codes(participants: list[str], valid_teams: set[str]) -> None:
    for team in participants:
        if any(ch.isdigit() for ch in team):
            raise ValueError(f"Unresolved bracket label detected (contains digits): {team}")
        if team not in valid_teams:
            raise ValueError(f"Unknown team code in knockout participant: {team}")


def simulate_knockout(
    qualified: list[str], dc_params: DCParams, rng: np.random.Generator
) -> tuple[str, str, str, str, list[MatchResult]]:
    valid_teams = set(dc_params.teams)
    validate_real_team_codes(qualified, valid_teams)
    bracket = qualified[:]
    all_matches: list[MatchResult] = []
    semifinal_losers: list[str] = []
    while len(bracket) > 1:
        validate_real_team_codes(bracket, valid_teams)
        winners: list[str] = []
        for i in range(0, len(bracket), 2):
            home = bracket[i]
            away = bracket[i + 1]
            phase = f"ko_{len(bracket)}"
            res = simulate_match(home, away, dc_params, rng, MatchContext(phase=phase), knockout=True)
            all_matches.append(res)
            winner = _winner(res)
            loser = away if winner == home else home
            winners.append(winner)
            if len(bracket) == 4:
                semifinal_losers.append(loser)
        validate_real_team_codes(winners, valid_teams)
        bracket = winners
    champion = bracket[0]
    validate_real_team_codes([champion], valid_teams)
    runner_up = _runner_up_from_final(all_matches[-1], champion)
    third = semifinal_losers[0] if semifinal_losers else champion
    fourth = semifinal_losers[1] if len(semifinal_losers) > 1 else runner_up
    logger.debug("Champion resolved: %s", champion)
    return champion, runner_up, third, fourth, all_matches


def _winner(res: MatchResult) -> str:
    if res.home_goals > res.away_goals:
        return res.home_team
    if res.away_goals > res.home_goals:
        return res.away_team
    return res.pen_winner


def _runner_up_from_final(final_match: MatchResult, champion: str) -> str:
    return final_match.away_team if final_match.home_team == champion else final_match.home_team
