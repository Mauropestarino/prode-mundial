from __future__ import annotations

from datetime import date
from math import exp
from math import factorial
import logging
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.stats import poisson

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
    team_idx = {t: i for i, t in enumerate(team_codes)}
    n_teams = len(team_codes)

    attack_prior = np.array([(elo_map.get(c, 1550.0) - 1550.0) / 600.0 for c in team_codes], dtype=float)
    attack_prior -= attack_prior.mean() if len(attack_prior) else 0.0
    defense_prior = -attack_prior.copy()
    intercept_init = float(np.log(1.05))
    home_adv_init = min(0.6, max(0.1, config.home_advantage_default))
    rho_init = 0.0

    if not matches or n_teams == 0:
        return DCParams(
            attack={c: float(attack_prior[team_idx[c]]) for c in team_codes},
            defense={c: float(defense_prior[team_idx[c]]) for c in team_codes},
            intercept=intercept_init,
            home_advantage=home_adv_init,
            rho=rho_init,
            teams=team_codes,
            fit_date=str(date.today()),
            n_matches=len(matches),
        )

    team_counts = {c: 0 for c in team_codes}
    fit_rows: list[tuple[int, int, int, int, float]] = []
    for m in matches:
        if m.home_team not in team_idx or m.away_team not in team_idx:
            continue
        h_idx = team_idx[m.home_team]
        a_idx = team_idx[m.away_team]
        fit_rows.append((h_idx, a_idx, int(m.home_goals), int(m.away_goals), float(m.weight)))
        team_counts[m.home_team] += 1
        team_counts[m.away_team] += 1

    if not fit_rows:
        return DCParams(
            attack={c: float(attack_prior[team_idx[c]]) for c in team_codes},
            defense={c: float(defense_prior[team_idx[c]]) for c in team_codes},
            intercept=intercept_init,
            home_advantage=home_adv_init,
            rho=rho_init,
            teams=team_codes,
            fit_date=str(date.today()),
            n_matches=0,
        )

    reg_scale = np.array([1.0 / (1.0 + team_counts[c]) for c in team_codes], dtype=float)
    reg_lambda = float(config.regularization_lambda)

    def _tau(x: int, y: int, lam: float, mu: float, rho: float) -> float:
        if x == 0 and y == 0:
            return 1.0 - (lam * mu * rho)
        if x == 0 and y == 1:
            return 1.0 + (lam * rho)
        if x == 1 and y == 0:
            return 1.0 + (mu * rho)
        if x == 1 and y == 1:
            return 1.0 - rho
        return 1.0

    def _unpack(theta: np.ndarray) -> tuple[float, float, float, np.ndarray, np.ndarray]:
        intercept = float(theta[0])
        home_adv = float(theta[1])
        rho = float(theta[2])
        attack = theta[3 : 3 + n_teams]
        defense = theta[3 + n_teams : 3 + (2 * n_teams)]
        return intercept, home_adv, rho, attack, defense

    def _objective(theta: np.ndarray) -> float:
        intercept, home_adv, rho, attack, defense = _unpack(theta)
        ll = 0.0
        for h_idx, a_idx, hg, ag, w in fit_rows:
            lam = np.exp(intercept + attack[h_idx] - defense[a_idx] + home_adv)
            mu = np.exp(intercept + attack[a_idx] - defense[h_idx])
            tau = _tau(hg, ag, lam, mu, rho)
            if tau <= 0.0:
                return 1e12
            ll += w * (
                poisson.logpmf(hg, lam) + poisson.logpmf(ag, mu) + np.log(tau)
            )
        reg = reg_lambda * np.sum(
            reg_scale * ((attack - attack_prior) ** 2 + (defense - defense_prior) ** 2)
        )
        return float(-ll + reg)

    x0 = np.concatenate(
        [
            np.array([intercept_init, home_adv_init, rho_init], dtype=float),
            attack_prior.copy(),
            defense_prior.copy(),
        ]
    )
    bounds = (
        [(None, None), (0.1, 0.6), (-0.3, 0.3)]
        + [(None, None)] * n_teams
        + [(None, None)] * n_teams
    )
    constraints = [{"type": "eq", "fun": lambda th: float(np.sum(th[3 : 3 + n_teams]))}]
    res = minimize(
        _objective,
        x0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 500, "ftol": 1e-8},
    )
    if not res.success:
        logger.warning("Dixon-Coles MLE did not converge: %s", res.message)
    theta_opt = res.x if res.success else x0
    intercept, home_adv, rho, attack_opt, defense_opt = _unpack(theta_opt)
    attack_opt = attack_opt - attack_opt.mean()

    return DCParams(
        attack={c: float(attack_opt[team_idx[c]]) for c in team_codes},
        defense={c: float(defense_opt[team_idx[c]]) for c in team_codes},
        intercept=float(intercept),
        home_advantage=float(np.clip(home_adv, 0.1, 0.6)),
        rho=float(np.clip(rho, -0.3, 0.3)),
        teams=team_codes,
        fit_date=str(date.today()),
        n_matches=len(fit_rows),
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
    home_advantage = dc_params.home_advantage
    if context and context.get("neutral", False):
        home_advantage = 0.0
    if context and context.get("host_team") == home:
        home_advantage = dc_params.home_advantage
    if context and context.get("host_team") == away:
        home_advantage = 0.0
        away_adj += dc_params.home_advantage
    l_home_base = exp(
        dc_params.intercept
        + dc_params.attack.get(home, 0.0)
        - dc_params.defense.get(away, 0.0)
        + home_advantage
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
