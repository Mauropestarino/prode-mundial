from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.models.data_models import DCParams, MatchResult
from src.models.dixon_coles import sample_match_goals

KNOCKOUT_BOOST = {
    "BRA": 1.05,
    "FRA": 1.05,
    "ARG": 1.05,
    "ENG": 1.05,
}


@dataclass
class MatchContext:
    phase: str
    venue: str = ""
    altitude_factor: float = 0.0
    host_factor: float = 0.0
    form_factor: float = 0.0
    keeper_advantage: float = 0.0


def simulate_match(
    home: str,
    away: str,
    dc_params: DCParams,
    rng: np.random.Generator,
    context: MatchContext,
    knockout: bool = False,
) -> MatchResult:
    hg, ag = sample_match_goals(
        home,
        away,
        dc_params,
        rng,
        {
            "altitude_factor": context.altitude_factor,
            "host_factor": context.host_factor,
            "form_factor": context.form_factor,
            "home_knockout_boost": KNOCKOUT_BOOST.get(home, 1.0) if knockout else 1.0,
            "away_knockout_boost": KNOCKOUT_BOOST.get(away, 1.0) if knockout else 1.0,
        },
    )
    result = MatchResult(
        home_team=home,
        away_team=away,
        home_goals=hg,
        away_goals=ag,
        phase=context.phase,
        venue=context.venue,
    )
    if not knockout or hg != ag:
        return result
    et_hg, et_ag = int(rng.poisson(0.35)), int(rng.poisson(0.30))
    result.home_goals += et_hg
    result.away_goals += et_ag
    result.went_to_et = True
    if result.home_goals != result.away_goals:
        return result
    result.went_to_pens = True
    sign = 1.0 if (hg - ag) >= 0 else -1.0
    pen_prob_home = float(np.clip(0.50 + 0.03 * sign + 0.02 * context.keeper_advantage, 0.30, 0.70))
    result.pen_winner = home if rng.random() < pen_prob_home else away
    return result
