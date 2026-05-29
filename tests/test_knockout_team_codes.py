from src.data.loaders import _synthetic_players
from src.models.data_models import GlobalConfig, Team
from src.models.dixon_coles import fit_dc_params
from src.simulation.knockout import simulate_knockout
from src.simulation.tournament import simulate_tournament, summarize_runs
from src.utils.rng import build_rng


def _build_teams() -> list[Team]:
    teams: list[Team] = []
    for gi, group in enumerate("ABCDEFGHIJKL"):
        for pos in range(4):
            code = f"{group}{chr(65 + pos)}X"
            teams.append(
                Team(
                    code=code,
                    name=code,
                    confederation="SYN",
                    elo=1700 - gi * 3 - pos,
                    fifa_rank=gi * 4 + pos + 1,
                    is_host=False,
                    group=group,
                )
            )
    return teams


def test_knockout_rejects_bracket_labels():
    teams = _build_teams()
    cfg = GlobalConfig(seed=7)
    params = fit_dc_params([], teams, cfg)
    qualified = ["A1", "B1", "C1", "D1", "E1", "F1", "G1", "H1", "I1", "J1", "K1", "L1", "AA", "BB", "CC", "DD"]
    try:
        simulate_knockout(qualified, params, build_rng(cfg))
        assert False, "Expected ValueError for unresolved bracket labels"
    except ValueError:
        assert True


def test_champion_and_summary_keys_are_real_team_codes():
    teams = _build_teams()
    players = _synthetic_players(teams)
    cfg = GlobalConfig(seed=42)
    params = fit_dc_params([], teams, cfg)
    runs = simulate_tournament(5, params, teams, players, cfg, build_rng(cfg))
    valid_codes = {t.code for t in teams}
    assert all(r.champion in valid_codes for r in runs)
    assert all(not any(ch.isdigit() for ch in r.champion) for r in runs)
    summary = summarize_runs(runs)
    assert set(summary.keys()).issubset(valid_codes)


def test_same_seed_deterministic_champion_output():
    teams = _build_teams()
    players = _synthetic_players(teams)
    cfg1 = GlobalConfig(seed=99)
    cfg2 = GlobalConfig(seed=99)
    params1 = fit_dc_params([], teams, cfg1)
    params2 = fit_dc_params([], teams, cfg2)
    runs1 = simulate_tournament(3, params1, teams, players, cfg1, build_rng(cfg1))
    runs2 = simulate_tournament(3, params2, teams, players, cfg2, build_rng(cfg2))
    assert [r.champion for r in runs1] == [r.champion for r in runs2]
