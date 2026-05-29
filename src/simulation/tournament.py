"""
src/simulation/tournament.py
Monte Carlo simulation of the full 48-team FIFA 2026 World Cup.
 
Bracket structure follows the official FIFA R32 matchups (Wikipedia-verified):
  M73: 2A-2B | M74: 1E-3rd | M75: 1F-2C | M76: 1C-2F
  M77: 1I-3rd | M78: 2E-2I | M79: 1A-3rd | M80: 1L-3rd
  M81: 1D-3rd | M82: 1G-3rd | M83: 2K-2L | M84: 1H-2J
  M85: 1B-3rd | M86: 1J-2H | M87: 1K-3rd | M88: 2D-2G
 
fix-bracket-bug: removed qualified[:16] that silently excluded groups I-L.
"""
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
 
 
# ---------------------------------------------------------------------------
# Bracket builder
# ---------------------------------------------------------------------------
 
def build_r32_bracket(
    ranked_groups: dict[str, list[str]],
    best_thirds: dict[str, str],
) -> list[str]:
    """
    Return the 32-team list in official FIFA R32 pairing order.
 
    Element pairs (bracket[2i], bracket[2i+1]) are the R32 matchups.
    The knockout simulator consumes this list sequentially, so the pairing
    order here determines all subsequent R16 / QF / SF brackets too.
 
    Official R32 matchups (match numbers 73-88, source: Wikipedia):
      M73 2A-2B | M74 1E-3(74) | M75 1F-2C | M76 1C-2F
      M77 1I-3(77) | M78 2E-2I | M79 1A-3(79) | M80 1L-3(80)
      M81 1D-3(81) | M82 1G-3(82) | M83 2K-2L | M84 1H-2J
      M85 1B-3(85) | M86 1J-2H | M87 1K-3(87) | M88 2D-2G
    """
    g = ranked_groups  # shorthand: g["A"][0] = 1A, g["A"][1] = 2A
    return [
        g["A"][1], g["B"][1],           # M73: 2A vs 2B
        g["E"][0], best_thirds["74"],   # M74: 1E vs 3rd
        g["F"][0], g["C"][1],           # M75: 1F vs 2C
        g["C"][0], g["F"][1],           # M76: 1C vs 2F
        g["I"][0], best_thirds["77"],   # M77: 1I vs 3rd
        g["E"][1], g["I"][1],           # M78: 2E vs 2I
        g["A"][0], best_thirds["79"],   # M79: 1A vs 3rd
        g["L"][0], best_thirds["80"],   # M80: 1L vs 3rd
        g["D"][0], best_thirds["81"],   # M81: 1D vs 3rd
        g["G"][0], best_thirds["82"],   # M82: 1G vs 3rd
        g["K"][1], g["L"][1],           # M83: 2K vs 2L
        g["H"][0], g["J"][1],           # M84: 1H vs 2J
        g["B"][0], best_thirds["85"],   # M85: 1B vs 3rd
        g["J"][0], g["H"][1],           # M86: 1J vs 2H
        g["K"][0], best_thirds["87"],   # M87: 1K vs 3rd
        g["D"][1], g["G"][1],           # M88: 2D vs 2G
    ]
 
 
# ---------------------------------------------------------------------------
# Hierarchy validation
# ---------------------------------------------------------------------------
 
def validate_hierarchy(
    runs: list[SimulationRun],
    players_by_name: dict[str, Player],
) -> None:
    if not runs:
        return
    strong_teams = {t for t, s in TEAM_STRENGTH.items() if s >= 1.10}
    weak_teams   = {t for t, s in TEAM_STRENGTH.items() if s <= 0.85}
    champions    = Counter(r.champion for r in runs)
    total        = len(runs)
 
    strong_share = sum(champions[t] for t in strong_teams if t in champions) / total
    weak_share   = sum(champions[t] for t in weak_teams   if t in champions) / total
 
    top_scorers = Counter(r.top_scorer for r in runs if r.top_scorer)
    strong_scorer_hits = weak_scorer_hits = 0
    for name, count in top_scorers.items():
        player = players_by_name.get(name)
        if not player:
            continue
        s = TEAM_STRENGTH.get(player.team, 1.0)
        if s >= 1.10:
            strong_scorer_hits += count
        if s <= 0.85:
            weak_scorer_hits += count
 
    scorer_total       = max(sum(top_scorers.values()), 1)
    strong_scorer_share = strong_scorer_hits / scorer_total
    weak_scorer_share   = weak_scorer_hits   / scorer_total
 
    logger.info(
        "Hierarchy | champions: strong=%.3f weak=%.3f | scorers: strong=%.3f weak=%.3f",
        strong_share, weak_share, strong_scorer_share, weak_scorer_share,
    )
    if weak_share > 0.20 or weak_scorer_share > 0.20:
        logger.warning(
            "Weak teams/scorers too dominant (champ_weak=%.3f scorer_weak=%.3f)",
            weak_share, weak_scorer_share,
        )
 
 
# ---------------------------------------------------------------------------
# Main simulation
# ---------------------------------------------------------------------------
 
def simulate_tournament(
    n: int,
    dc_params: DCParams,
    teams: list[Team],
    players: list[Player],
    config: GlobalConfig,
    rng: np.random.Generator,
) -> list[SimulationRun]:
    """
    Run n Monte Carlo simulations of the full 48-team tournament.
 
    Each run:
      1. Simulates all 72 group-stage matches.
      2. Selects the 8 best third-placed teams via the 495-combo table.
      3. Builds the 32-team bracket in official FIFA R32 order.
      4. Simulates the knockout bracket (R32 → R16 → QF → SF → F).
      5. Tracks player goals and determines the top scorer.
    """
    runs:            list[SimulationRun] = []
    players_by_team  = index_players_by_team(players)
    players_by_name  = {p.name: p for p in players}
    team_codes       = {t.code for t in teams}
 
    for run_id in range(n):
        # ── 1. Group stage ──────────────────────────────────────────────────
        ranked_groups, group_matches, standings = simulate_group_stage(
            teams, dc_params, rng
        )
 
        # ── 2. Best-third assignment (official 495-combo lookup) ────────────
        best_thirds = select_best_thirds(ranked_groups, standings, combinations=None)
        for slot, team_code in best_thirds.items():
            logger.debug("Slot %s → %s", slot, team_code)
 
        # ── 3. Build official 32-team R32 bracket ───────────────────────────
        #   FIX: previously qualified[:16] silently excluded groups I-L.
        #   Now all 32 qualifiers are assembled in the correct FIFA pairing order.
        bracket = build_r32_bracket(ranked_groups, best_thirds)
        validate_real_team_codes(bracket, team_codes)
 
        # ── 4. Distribute group-stage goals to players ───────────────────────
        player_goals: dict[str, int] = {}
        for m in group_matches:
            distribute_goals_to_players(
                m.home_team, m.home_goals, players_by_team, player_goals, rng
            )
            distribute_goals_to_players(
                m.away_team, m.away_goals, players_by_team, player_goals, rng
            )
 
        # ── 5. Knockout bracket ──────────────────────────────────────────────
        champion, runner_up, third, fourth, ko_matches = simulate_knockout(
            bracket, dc_params, rng
        )
        assert champion in team_codes, f"Champion not a valid team code: {champion}"
 
        for m in ko_matches:
            distribute_goals_to_players(
                m.home_team, m.home_goals, players_by_team, player_goals, rng
            )
            distribute_goals_to_players(
                m.away_team, m.away_goals, players_by_team, player_goals, rng
            )
 
        # ── 6. Top scorer ────────────────────────────────────────────────────
        top_scorer, top_goals = determine_top_scorer(player_goals, rng)
 
        # ── 7. Minimal phase tracking ────────────────────────────────────────
        reached = {t.code: "GROUP" for t in teams}
        reached[champion]   = "CHAMPION"
        reached[runner_up]  = "RUNNER_UP"
 
        runs.append(SimulationRun(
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
        ))
 
    validate_hierarchy(runs, players_by_name)
    return runs
 
 
def summarize_runs(runs: list[SimulationRun]) -> dict[str, float]:
    """Return champion win-probability per team."""
    champions = Counter(r.champion for r in runs)
    total = max(len(runs), 1)
    return {k: v / total for k, v in champions.items()}
 