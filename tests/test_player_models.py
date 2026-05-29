import numpy as np

from src.models.data_models import Player
from src.models.player_models import (
    compute_team_player_raw_weights,
    compute_team_player_weights,
    distribute_goals_to_players,
)


class _DummyRng:
    def choice(self, n: int, p):
        return int(np.argmax(p))


def _p(name: str, team: str, gpm: float, pen: bool = False, creative: bool = False) -> Player:
    return Player(
        name=name,
        team=team,
        position="FW",
        age_2026=27,
        goals_per_match=gpm,
        matches_last24m=20,
        is_penalty_taker=pen,
        creative_role=creative,
        market_value_eur_m=50.0,
        popularity_score=70.0,
    )


def test_strong_team_top_scorer_weight_higher_than_weak_team_comparable_context():
    strong = [_p("A", "BRA", 0.6), _p("B", "BRA", 0.3), _p("C", "BRA", 0.1)]
    weak = [_p("X", "NZL", 0.6), _p("Y", "NZL", 0.3), _p("Z", "NZL", 0.1)]
    w_strong = compute_team_player_raw_weights("BRA", strong)
    w_weak = compute_team_player_raw_weights("NZL", weak)
    assert w_strong[0] > w_weak[0]


def test_penalty_taker_boost_meaningful_not_overwhelming():
    players = [_p("A", "BRA", 0.4, pen=True), _p("B", "BRA", 0.2, pen=False)]
    w = compute_team_player_weights("BRA", players)
    ratio = float(w[0] / w[1])
    assert ratio > 1.10
    assert ratio < 4.0


def test_creative_role_dampens_weight_modestly():
    players = [_p("A", "BRA", 0.5, creative=False), _p("B", "BRA", 0.3, creative=True)]
    w = compute_team_player_weights("BRA", players)
    assert w[0] > w[1]
    assert (w[0] - w[1]) < 0.45


def test_elite_team_stars_not_drowned_by_secondary_attackers():
    players = [
        _p("Star", "BRA", 0.75, pen=True),
        _p("Second", "BRA", 0.45),
        _p("Third", "BRA", 0.30, creative=True),
    ]
    player_goals: dict[str, int] = {}
    distribute_goals_to_players("BRA", 6, {"BRA": players}, player_goals, _DummyRng())
    assert player_goals.get("Star", 0) == 6
