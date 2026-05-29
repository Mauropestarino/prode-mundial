import numpy as np

from src.models.data_models import GlobalConfig, Team
from src.models.dixon_coles import expected_goals, fit_dc_params, predict_score_matrix


def test_score_matrix_sums_to_one():
    teams = [
        Team("AAA", "A", "X", 1600, 10, False),
        Team("BBB", "B", "X", 1500, 20, False),
    ]
    params = fit_dc_params([], teams, GlobalConfig())
    matrix = predict_score_matrix("AAA", "BBB", params)
    assert np.isclose(matrix.sum(), 1.0)


def test_strength_boosts_strong_team_expected_goals():
    teams = [
        Team("BRA", "Brazil", "X", 1600, 10, False),
        Team("NZL", "New Zealand", "X", 1500, 20, False),
    ]
    params = fit_dc_params([], teams, GlobalConfig())
    l_home, l_away = expected_goals("BRA", "NZL", params)
    assert l_home > l_away
