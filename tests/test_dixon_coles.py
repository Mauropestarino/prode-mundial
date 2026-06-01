import numpy as np

from src.models.data_models import GlobalConfig, HistoricalMatch, Team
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


def test_mle_constraints_are_respected():
    teams = [
        Team("AAA", "A", "X", 1700, 1, False),
        Team("BBB", "B", "X", 1500, 2, False),
        Team("CCC", "C", "X", 1450, 3, False),
    ]
    matches = [
        HistoricalMatch("2025-01-01", "AAA", "BBB", 2, 0, "test", True),
        HistoricalMatch("2025-01-02", "AAA", "CCC", 3, 1, "test", True),
        HistoricalMatch("2025-01-03", "BBB", "CCC", 1, 1, "test", True),
        HistoricalMatch("2025-01-04", "BBB", "AAA", 0, 1, "test", True),
        HistoricalMatch("2025-01-05", "CCC", "AAA", 0, 2, "test", True),
    ]
    params = fit_dc_params(matches, teams, GlobalConfig())
    assert abs(sum(params.attack.values())) < 1e-6
    assert -0.3 <= params.rho <= 0.3
    assert 0.1 <= params.home_advantage <= 0.6
    assert params.n_matches == len(matches)


def test_mle_fit_rewards_consistently_stronger_team():
    teams = [
        Team("AAA", "A", "X", 1600, 1, False),
        Team("BBB", "B", "X", 1500, 2, False),
    ]
    matches = [
        HistoricalMatch("2025-01-01", "AAA", "BBB", 3, 0, "test", True),
        HistoricalMatch("2025-01-02", "BBB", "AAA", 0, 2, "test", True),
        HistoricalMatch("2025-01-03", "AAA", "BBB", 2, 0, "test", True),
        HistoricalMatch("2025-01-04", "BBB", "AAA", 1, 3, "test", True),
    ]
    params = fit_dc_params(matches, teams, GlobalConfig())
    l_strong, l_weak = expected_goals("AAA", "BBB", params)
    assert l_strong > l_weak


def test_fit_without_matches_returns_valid_prior_fallback():
    teams = [
        Team("AAA", "A", "X", 1600, 1, False),
        Team("BBB", "B", "X", 1500, 2, False),
    ]
    params = fit_dc_params([], teams, GlobalConfig())
    assert params.n_matches == 0
    assert abs(sum(params.attack.values())) < 1e-9
    assert 0.1 <= params.home_advantage <= 0.6
