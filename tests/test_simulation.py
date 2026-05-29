from src.models.data_models import GlobalConfig, Team
from src.models.dixon_coles import fit_dc_params
from src.simulation.knockout import simulate_knockout
from src.utils.rng import build_rng


def _build_2026_style_teams() -> list[Team]:
    teams: list[Team] = []
    for gi, group in enumerate("ABCDEFGHIJKL"):
        for pos in range(4):
            code = f"{group}{chr(65 + pos)}X"
            teams.append(
                Team(
                    code=code,
                    name=code,
                    confederation="SYN",
                    elo=1600 - gi * 3 - pos,
                    fifa_rank=gi * 4 + pos + 1,
                    is_host=False,
                    group=group,
                )
            )
    return teams


def test_champion_is_present():
    teams = _build_2026_style_teams()
    cfg = GlobalConfig()
    params = fit_dc_params([], teams, cfg)
    qualified = [t.code for t in teams[:16]]
    champion, runner_up, third, fourth, matches = simulate_knockout(
        qualified, params, build_rng(cfg)
    )
    assert champion
    assert runner_up
    assert third
    assert fourth
    assert matches
