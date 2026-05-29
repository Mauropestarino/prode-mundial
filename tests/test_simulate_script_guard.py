import importlib.util
from pathlib import Path

import pytest

from src.models.data_models import Team


def _load_sim_script_module():
    script_path = Path("scripts/03_simulate_tournament.py").resolve()
    spec = importlib.util.spec_from_file_location("simulate_script", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _build_full_real_teams() -> list[Team]:
    teams: list[Team] = []
    codes = [
        "ARG","BRA","FRA","ESP","ENG","GER","ITA","NED","POR","BEL","URU","CRO",
        "USA","MEX","CAN","JPN","KOR","MAR","SEN","NGA","GHA","CIV","EGY","TUN",
        "AUS","IRN","KSA","QAT","UAE","POL","SUI","AUT","DEN","SWE","NOR","TUR",
        "COL","ECU","PER","CHI","PAR","BOL","VEN","CMR","MLI","COD","ALG","ZAF",
    ]
    idx = 0
    for g in "ABCDEFGHIJKL":
        for _ in range(4):
            c = codes[idx]
            idx += 1
            teams.append(Team(code=c, name=c, confederation="SYN", elo=1600, fifa_rank=idx, is_host=False, group=g))
    return teams


def test_less_than_48_raises():
    mod = _load_sim_script_module()
    teams = _build_full_real_teams()[:4]
    with pytest.raises(RuntimeError):
        mod.validate_production_teams(teams)


def test_synthetic_codes_raise():
    mod = _load_sim_script_module()
    teams = _build_full_real_teams()
    teams[0] = Team(code="AAX", name="AAX", confederation="SYN", elo=1600, fifa_rank=1, is_host=False, group="A")
    with pytest.raises(RuntimeError):
        mod.validate_production_teams(teams)


def test_full_real_dataset_passes():
    mod = _load_sim_script_module()
    teams = _build_full_real_teams()
    mod.validate_production_teams(teams)
