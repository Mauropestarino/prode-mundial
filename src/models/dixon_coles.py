from __future__ import annotations

from datetime import date
from math import exp
from math import factorial
import logging
from typing import Any

import numpy as np

from src.models.data_models import DCParams, GlobalConfig, HistoricalMatch, Team

logger = logging.getLogger(__name__)

TEAM_STRENGTH: dict[str, float] = {
    "BRA": 1.25,
    "FRA": 1.25,
    "ARG": 1.22,
    "ENG": 1.22,
    "ESP": 1.18,
    "GER": 1.18,
    "POR": 1.18,
    "NED": 1.18,
    "URU": 1.12,
    "BEL": 1.10,
    "COL": 1.10,
    "CRO": 1.10,
    "MAR": 1.08,
    "USA": 1.05,
    "MEX": 1.05,
    "JPN": 1.05,
    "NZL": 0.75,
    "HTI": 0.72,
    "PAN": 0.75,
    "IRQ": 0.80,
    "QAT": 0.80,
}


def get_team_strength(team_code: str) -> float:
    return TEAM_STRENGTH.get(team_code, 1.0)


def fit_dc_params(
    matches: list[HistoricalMatch], teams: list[Team], config: GlobalConfig
) -> DCParams:
    team_codes = [t.code for t in teams]
    elo_map = {t.code: t.elo for t in teams}
    att = {c: (elo_map.get(c, 1550.0) - 1550.0) / 600.0 for c in team_codes}
    mean_att = np.mean(list(att.values())) if att else 0.0
    att = {k: v - mean_att for k, v in att.items()}
    dfn = {c: -att[c] for c in team_codes}
    rho = 0.0
    home_adv = min(0.6, max(0.1, config.home_advantage_default))
    if matches:
        # Lightweight weighted calibration around priors.
        for m in matches:
            if m.home_team not in att or m.away_team not in att:
                continue
            delta = 0.005 * m.weight
            att[m.home_team] += delta * (m.home_goals - 1.2)
            att[m.away_team] += delta * (m.away_goals - 1.0)
            dfn[m.home_team] -= delta * (m.away_goals - 1.0)
            dfn[m.away_team] -= delta * (m.home_goals - 1.2)
    mean_att = np.mean(list(att.values())) if att else 0.0
    att = {k: v - mean_att for k, v in att.items()}
    return DCParams(
        attack=att,
        defense=dfn,
        intercept=float(np.log(1.05)),
        home_advantage=home_adv,
        rho=float(np.clip(rho, -0.3, 0.3)),
        teams=team_codes,
        fit_date=str(date.today()),
        n_matches=len(matches),
    )


def _context_adjustment(context: dict[str, Any] | None) -> tuple[float, float]:
    if not context:
        return 0.0, 0.0
    altitude_factor = float(context.get("altitude_factor", 0.0))
    host_factor = float(context.get("host_factor", 0.0))
    form_factor = float(context.get("form_factor", 0.0))
    adj = altitude_factor + host_factor + form_factor
    return adj, -0.5 * altitude_factor + form_factor


def expected_goals(
    home: str,
    away: str,
    dc_params: DCParams,
    context: dict[str, Any] | None = None,
) -> tuple[float, float]:
    home_adj, away_adj = _context_adjustment(context)
    l_home_base = exp(
        dc_params.intercept
        + dc_params.attack.get(home, 0.0)
        - dc_params.defense.get(away, 0.0)
        + dc_params.home_advantage
        + home_adj
    )
    l_away_base = exp(
        dc_params.intercept
        + dc_params.attack.get(away, 0.0)
        - dc_params.defense.get(home, 0.0)
        + away_adj
    )
    strength_home = get_team_strength(home)
    strength_away = get_team_strength(away)
    l_home = l_home_base * strength_home
    l_away = l_away_base * strength_away
    strength_ratio = max(1e-6, strength_home / max(1e-6, strength_away))
    ratio_boost = strength_ratio**0.75
    l_home *= ratio_boost
    l_away *= (1.0 / ratio_boost)
    l_home *= float(context.get("home_knockout_boost", 1.0)) if context else 1.0
    l_away *= float(context.get("away_knockout_boost", 1.0)) if context else 1.0
    logger.debug("Lambda home: %.4f, away: %.4f", l_home, l_away)
    return l_home, l_away


def predict_score_matrix(
    home: str,
    away: str,
    dc_params: DCParams,
    context: dict[str, Any] | None = None,
    max_goals: int = 8,
) -> np.ndarray:
    l_home, l_away = expected_goals(home, away, dc_params, context)
    home_probs = np.array(
        [np.exp(-l_home) * l_home**k / factorial(k) for k in range(max_goals + 1)]
    )
    away_probs = np.array(
        [np.exp(-l_away) * l_away**k / factorial(k) for k in range(max_goals + 1)]
    )
    matrix = np.outer(home_probs, away_probs)
    matrix /= matrix.sum()
    return matrix


def sample_match_goals(
    home: str,
    away: str,
    dc_params: DCParams,
    rng: np.random.Generator,
    context: dict[str, Any] | None = None,
) -> tuple[int, int]:
    l_home, l_away = expected_goals(home, away, dc_params, context)
    return int(rng.poisson(l_home)), int(rng.poisson(l_away))
