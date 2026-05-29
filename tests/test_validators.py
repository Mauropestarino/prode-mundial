import pytest

from src.data.errors import DatasetValidationError
from src.data.validators import validate_players
from src.models.data_models import Player


def _player(name: str, team: str) -> Player:
    return Player(
        name=name,
        team=team,
        position="FW",
        age_2026=25,
        goals_per_match=0.2,
        matches_last24m=10,
        is_penalty_taker=False,
        creative_role=False,
        market_value_eur_m=10.0,
        popularity_score=50,
    )


def test_duplicate_player_fails():
    players = [_player("Pedri", "ESP"), _player("Pedri", "ESP")]
    with pytest.raises(DatasetValidationError):
        validate_players(players, {"ESP"})


def test_moussa_diaby_team_fails():
    players = [_player("Moussa Diaby", "SEN")]
    with pytest.raises(DatasetValidationError):
        validate_players(players, {"SEN", "FRA"})
