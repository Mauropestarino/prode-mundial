from __future__ import annotations

from collections import defaultdict
from itertools import combinations

import numpy as np

from src.models.data_models import DCParams, MatchResult, Team
from src.simulation.match_engine import MatchContext, simulate_match


def simulate_group_stage(
    teams: list[Team],
    dc_params: DCParams,
    rng: np.random.Generator,
) -> tuple[dict[str, list[str]], list[MatchResult], dict[str, dict[str, int]]]:
    groups: dict[str, list[Team]] = defaultdict(list)
    for t in teams:
        groups[t.group or "A"].append(t)
    standings: dict[str, dict[str, int]] = {}
    all_matches: list[MatchResult] = []
    ranked: dict[str, list[str]] = {}
    for group, members in groups.items():
        for t in members:
            standings[t.code] = {"pts": 0, "gd": 0, "gf": 0}
        for h, a in combinations(members, 2):
            res = simulate_match(
                h.code, a.code, dc_params, rng, MatchContext(phase=f"group_{group}")
            )
            all_matches.append(res)
            _apply_standing(standings, res)
        ranked[group] = sorted(
            [t.code for t in members],
            key=lambda c: (standings[c]["pts"], standings[c]["gd"], standings[c]["gf"]),
            reverse=True,
        )
    return ranked, all_matches, standings


def _apply_standing(standings: dict[str, dict[str, int]], res: MatchResult) -> None:
    h, a = res.home_team, res.away_team
    hg, ag = res.home_goals, res.away_goals
    standings[h]["gf"] += hg
    standings[a]["gf"] += ag
    standings[h]["gd"] += hg - ag
    standings[a]["gd"] += ag - hg
    if hg > ag:
        standings[h]["pts"] += 3
    elif ag > hg:
        standings[a]["pts"] += 3
    else:
        standings[h]["pts"] += 1
        standings[a]["pts"] += 1
