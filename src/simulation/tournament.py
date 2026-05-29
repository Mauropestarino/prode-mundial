from __future__ import annotations

from collections import Counter
import logging

import numpy as np

from src.models.data_models import DCParams, GlobalConfig, Player, SimulationRun, Team
from src.models.dixon_coles import TEAM_STRENGTH
from src.models.player_models import (
    determine_top_scorer,
    distribute_goals_to_players,
    index_players_by_team,
)
from src.simulation.group_stage import simulate_group_stage
from src.simulation.knockout import simulate_knockout, validate_real_team_codes
from src.simulation.third_place import select_best_thirds

logger = logging.getLogger(__name__)


def validate_hierarchy(
    runs: list[SimulationRun],
    players_by_name: dict[str, Player],
) -> None:
    if not runs:
        return
    strong_teams = {t for t, s in TEAM_STRENGTH.items() if s >= 1.10}
    weak_teams = {t for t, s in TEAM_STRENGTH.items() if s <= 0.85}
    champions = Counter(r.champion for r in runs)
    total = len(runs)
    strong_share = sum(champions[t] for t in strong_teams if t in champions) / total
    weak_share = sum(champions[t] for t in weak_teams if t in champions) / total

    top_scorers = Counter(r.top_scorer for r in runs if r.top_scorer)
    strong_scorer_hits = 0
    weak_scorer_hits = 0
    for player_name, count in top_scorers.items():
        player = players_by_name.get(player_name)
        if not player:
            continue
        strength = TEAM_STRENGTH.get(player.team, 1.0)
        if strength >= 1.10:
            strong_scorer_hits += count
        if strength <= 0.85:
            weak_scorer_hits += count
    scorer_total = max(sum(top_scorers.values()), 1)
    strong_scorer_share = strong_scorer_hits / scorer_total
    weak_scorer_share = weak_scorer_hits / scorer_total
    logger.info(
        "Hierarchy validation | champions strong_share=%.3f weak_share=%.3f | scorers strong_share=%.3f weak_share=%.3f",
        strong_share,
        weak_share,
        strong_scorer_share,
        weak_scorer_share,
    )
    if weak_share > 0.20 or weak_scorer_share > 0.20:
        logger.warning(
            "Hierarchy validation warning: weak teams/scorers too dominant "
            "(champions weak_share=%.3f, scorers weak_share=%.3f)",
            weak_share,
            weak_scorer_share,
        )


def simulate_tournament(
    n: int,
    dc_params: DCParams,
    teams: list[Team],
    players: list[Player],
    config: GlobalConfig,
    rng: np.random.Generator,
) -> list[SimulationRun]:
    runs: list[SimulationRun] = []
    players_by_team = index_players_by_team(players)
    players_by_name = {p.name: p for p in players}
    team_codes = {t.code for t in teams}
    for run_id in range(n):
        ranked_groups, group_matches, standings = simulate_group_stage(teams, dc_params, rng)
        qualified: list[str] = []
        for group in sorted(ranked_groups):
            group_winner = ranked_groups[group][0]
            group_runner_up = ranked_groups[group][1]
            logger.debug("Resolved bracket slot %s1 -> %s", group, group_winner)
            logger.debug("Resolved bracket slot %s2 -> %s", group, group_runner_up)
            qualified.extend([group_winner, group_runner_up])
        best_thirds = select_best_thirds(ranked_groups, standings, None)
        for slot, team_code in best_thirds.items():
            logger.debug("Resolved bracket slot %s -> %s", slot, team_code)
        qualified.extend(best_thirds[slot] for slot in sorted(best_thirds.keys()))
        qualified = qualified[:16]
        validate_real_team_codes(qualified, team_codes)

        player_goals: dict[str, int] = {}
        for m in group_matches:
            distribute_goals_to_players(m.home_team, m.home_goals, players_by_team, player_goals, rng)
            distribute_goals_to_players(m.away_team, m.away_goals, players_by_team, player_goals, rng)

        champion, runner_up, third, fourth, ko_matches = simulate_knockout(
            qualified, dc_params, rng
        )
        assert champion in team_codes, f"Champion is not a valid team code: {champion}"
        for m in ko_matches:
            distribute_goals_to_players(m.home_team, m.home_goals, players_by_team, player_goals, rng)
            distribute_goals_to_players(m.away_team, m.away_goals, players_by_team, player_goals, rng)

        top_scorer, top_goals = determine_top_scorer(player_goals, rng)
        reached = {t.code: "GROUP" for t in teams}
        reached[champion] = "CHAMPION"
        reached[runner_up] = "RUNNER_UP"
        runs.append(
            SimulationRun(
                run_id=run_id,
                champion=champion,
                runner_up=runner_up,
                third=third,
                fourth=fourth,
                team_phase_reached=reached,
                top_scorer=top_scorer,
                top_scorer_goals=top_goals,
                player_goals=player_goals,
                all_matches=[*group_matches, *ko_matches],
            )
        )
    validate_hierarchy(runs, players_by_name)
    return runs


def summarize_runs(runs: list[SimulationRun]) -> dict[str, float]:
    champions = Counter(r.champion for r in runs)
    total = max(len(runs), 1)
    return {k: v / total for k, v in champions.items()}
