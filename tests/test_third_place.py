import pytest

from src.simulation.third_place import (
    InvalidThirdPlaceCombinationError,
    assign_third_place_slots,
    select_best_thirds,
)


def _build_ranked_groups() -> dict[str, list[str]]:
    ranked: dict[str, list[str]] = {}
    for g in "ABCDEFGHIJKL":
        ranked[g] = [f"{g}1", f"{g}2", f"{g}3", f"{g}4"]
    return ranked


def _build_standings() -> dict[str, dict[str, int]]:
    standings: dict[str, dict[str, int]] = {}
    target = set("ABCDFHJL")
    for g in "ABCDEFGHIJKL":
        t = f"{g}3"
        if g in target:
            standings[t] = {"pts": 4, "gd": 1, "gf": 3}
        else:
            standings[t] = {"pts": 1, "gd": -1, "gf": 1}
    return standings


def test_deterministic_assignment_and_exact_eight():
    ranked = _build_ranked_groups()
    standings = _build_standings()
    out = select_best_thirds(ranked, standings, None)
    assert len(out) == 8
    assert set(out.keys()) == {"74", "77", "79", "80", "83", "84", "87", "88"}
    assert len(set(out.values())) == 8


def test_same_groups_same_bracket():
    ranked = _build_ranked_groups()
    standings = _build_standings()
    out1 = select_best_thirds(ranked, standings, None)
    out2 = select_best_thirds(ranked, standings, None)
    assert out1 == out2


def test_less_than_eight_raises():
    with pytest.raises(InvalidThirdPlaceCombinationError):
        assign_third_place_slots([("A", "A3")] * 7)


def test_duplicate_groups_raises():
    with pytest.raises(InvalidThirdPlaceCombinationError):
        assign_third_place_slots(
            [("A", "A3"), ("A", "B3"), ("C", "C3"), ("D", "D3"), ("F", "F3"), ("H", "H3"), ("J", "J3"), ("L", "L3")]
        )


def test_more_than_eight_raises():
    with pytest.raises(InvalidThirdPlaceCombinationError):
        assign_third_place_slots(
            [
                ("A", "A3"),
                ("B", "B3"),
                ("C", "C3"),
                ("D", "D3"),
                ("E", "E3"),
                ("F", "F3"),
                ("G", "G3"),
                ("H", "H3"),
                ("I", "I3"),
            ]
        )
