from __future__ import annotations

from src.models.data_models import DCParams, GlobalConfig, HistoricalMatch, Team
from src.models.dixon_coles import fit_dc_params


def update_live(dc_params: DCParams, new_matches: list[HistoricalMatch], config: GlobalConfig) -> DCParams:
    if not new_matches:
        return dc_params
    alpha = max(0.05, min(0.5, config.surprise_alpha_discount))
    attack = dc_params.attack.copy()
    defense = dc_params.defense.copy()
    for m in new_matches:
        if m.home_team not in attack or m.away_team not in attack:
            continue
        surprise = abs((m.home_goals - m.away_goals))
        weight = alpha * (1.0 + 0.1 * surprise)
        attack[m.home_team] += 0.01 * weight
        attack[m.away_team] -= 0.005 * weight
        defense[m.away_team] -= 0.01 * weight
        defense[m.home_team] += 0.005 * weight
    mean_attack = sum(attack.values()) / max(len(attack), 1)
    attack = {k: v - mean_attack for k, v in attack.items()}
    return DCParams(
        attack=attack,
        defense=defense,
        intercept=dc_params.intercept,
        home_advantage=dc_params.home_advantage,
        rho=dc_params.rho,
        teams=dc_params.teams,
        fit_date=dc_params.fit_date,
        n_matches=dc_params.n_matches + len(new_matches),
    )


def refit_with_world_cup(
    history: list[HistoricalMatch],
    wc_matches: list[HistoricalMatch],
    teams: list[Team],
    config: GlobalConfig,
) -> DCParams:
    weighted_wc = [
        HistoricalMatch(
            date=m.date,
            home_team=m.home_team,
            away_team=m.away_team,
            home_goals=m.home_goals,
            away_goals=m.away_goals,
            tournament=m.tournament,
            neutral=m.neutral,
            weight=max(5.0, m.weight),
        )
        for m in wc_matches
    ]
    return fit_dc_params([*history, *weighted_wc], teams, config)
