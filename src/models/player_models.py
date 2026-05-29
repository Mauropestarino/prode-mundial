from __future__ import annotations

from collections import defaultdict
import logging

import numpy as np

from src.models.data_models import Player
from src.models.dixon_coles import get_team_strength

logger = logging.getLogger(__name__)


def _cap_probabilities(probs: np.ndarray, cap: float = 0.45) -> np.ndarray:
    if probs.size <= 2:
        return probs / probs.sum()
    capped = probs.copy()
    for _ in range(5):
        over = capped > cap
        if not np.any(over):
            break
        excess = float(np.sum(capped[over] - cap))
        capped[over] = cap
        under = ~over
        under_sum = float(np.sum(capped[under]))
        if under_sum <= 0:
            break
        capped[under] += (capped[under] / under_sum) * excess
    capped /= capped.sum()
    return capped


def compute_team_player_raw_weights(team_code: str, team_players: list[Player]) -> np.ndarray:
    if not team_players:
        return np.array([], dtype=float)
    team_total_gpm = sum(max(0.001, p.goals_per_match) for p in team_players)
    team_max_gpm = max(max(0.001, p.goals_per_match) for p in team_players)
    if team_total_gpm <= 0 or team_max_gpm <= 0:
        return np.array([], dtype=float)

    strength = get_team_strength(team_code)
    weights = []
    for p in team_players:
        gpm = max(0.001, p.goals_per_match)
        base_share = gpm / team_total_gpm
        dominance = gpm / team_max_gpm
        w = base_share * (1 + 0.75 * dominance)
        if p.is_penalty_taker:
            w *= 1.25
        if p.creative_role:
            w *= 0.90
        w *= strength
        weights.append(w)
    return np.array(weights, dtype=float)


def compute_team_player_weights(team_code: str, team_players: list[Player]) -> np.ndarray:
    arr = compute_team_player_raw_weights(team_code, team_players)
    if arr.size == 0:
        return arr
    arr /= arr.sum()
    return _cap_probabilities(arr, cap=0.45)


def distribute_goals_to_players(
    team_code: str,
    team_goals: int,
    players_by_team: dict[str, list[Player]],
    player_goals: dict[str, int],
    rng: np.random.Generator,
) -> None:
    if team_goals <= 0:
        return
    team_players = players_by_team.get(team_code, [])
    if not team_players:
        return
    probs = compute_team_player_weights(team_code, team_players)
    if probs.size == 0:
        return
    for _ in range(team_goals):
        idx = int(rng.choice(len(team_players), p=probs))
        scorer = team_players[idx].name
        logger.debug("Assigned goal to: %s", scorer)
        player_goals[scorer] = player_goals.get(scorer, 0) + 1


def determine_top_scorer(
    player_goals: dict[str, int], rng: np.random.Generator
) -> tuple[str, int]:
    if not player_goals:
        return "", 0
    top = max(player_goals.values())
    candidates = [name for name, goals in player_goals.items() if goals == top]
    winner = candidates[int(rng.integers(0, len(candidates)))]
    return winner, top


def index_players_by_team(players: list[Player]) -> dict[str, list[Player]]:
    out: dict[str, list[Player]] = defaultdict(list)
    for p in players:
        out[p.team].append(p)
    return dict(out)
