"""
tests/test_third_place.py
Updated to use correct R32 slot numbers from official FIFA matchups.

Correct slots where group winners face third-placed teams:
  74 (1E), 77 (1I), 79 (1A), 80 (1L), 81 (1D), 82 (1G), 85 (1B), 87 (1K)
"""
import pytest

from src.simulation.third_place import (
    InvalidThirdPlaceCombinationError,
    assign_third_place_slots,
    select_best_thirds,
)

# Correct slot set — was {"74","77","79","80","83","84","87","88"} (wrong)
CORRECT_SLOTS = {"74", "77", "79", "80", "81", "82", "85", "87"}


def _build_ranked_groups() -> dict[str, list[str]]:
    ranked: dict[str, list[str]] = {}
    for g in "ABCDEFGHIJKL":
        ranked[g] = [f"{g}1", f"{g}2", f"{g}3", f"{g}4"]
    return ranked


def _build_standings(target_groups: set[str] | None = None) -> dict[str, dict[str, int]]:
    """Build standings where target_groups' thirds qualify with 4 pts, rest with 1."""
    if target_groups is None:
        target_groups = set("ABCDFHJL")
    standings: dict[str, dict[str, int]] = {}
    for g in "ABCDEFGHIJKL":
        t = f"{g}3"
        if g in target_groups:
            standings[t] = {"pts": 4, "gd": 1, "gf": 3}
        else:
            standings[t] = {"pts": 1, "gd": -1, "gf": 1}
    return standings


# ── select_best_thirds ───────────────────────────────────────────────────────

def test_returns_correct_slot_keys():
    ranked   = _build_ranked_groups()
    standings = _build_standings()
    out = select_best_thirds(ranked, standings, combinations=None)
    assert set(out.keys()) == CORRECT_SLOTS


def test_returns_exactly_eight_teams():
    ranked   = _build_ranked_groups()
    standings = _build_standings()
    out = select_best_thirds(ranked, standings, combinations=None)
    assert len(out) == 8


def test_all_eight_teams_are_unique():
    ranked   = _build_ranked_groups()
    standings = _build_standings()
    out = select_best_thirds(ranked, standings, combinations=None)
    assert len(set(out.values())) == 8


def test_same_inputs_same_output():
    """Assignment must be deterministic."""
    ranked   = _build_ranked_groups()
    standings = _build_standings()
    out1 = select_best_thirds(ranked, standings, combinations=None)
    out2 = select_best_thirds(ranked, standings, combinations=None)
    assert out1 == out2


def test_combo_table_lookup_used_when_provided():
    """When the combo table has the exact combination, it must be used."""
    ranked   = _build_ranked_groups()
    # Force exactly groups A,B,C,D,E,F,G,H to qualify
    standings = _build_standings(target_groups=set("ABCDEFGH"))
    key = "ABCDEFGH"
    fake_table = {
        key: {
            "74": "A", "77": "B", "79": "C", "80": "D",
            "81": "E", "82": "F", "85": "G", "87": "H",
        }
    }
    out = select_best_thirds(ranked, standings, combinations=fake_table)
    assert out["74"] == "A3"   # group A third-placed team
    assert out["77"] == "B3"
    assert set(out.keys()) == CORRECT_SLOTS


# ── assign_third_place_slots ─────────────────────────────────────────────────

def test_less_than_eight_raises():
    with pytest.raises(InvalidThirdPlaceCombinationError):
        assign_third_place_slots([("A", "A3")] * 7)


def test_more_than_eight_raises():
    pairs = [(chr(65 + i), f"{chr(65+i)}3") for i in range(9)]
    with pytest.raises(InvalidThirdPlaceCombinationError):
        assign_third_place_slots(pairs)


def test_duplicate_groups_raises():
    pairs = [
        ("A", "A3"), ("A", "B3"), ("C", "C3"), ("D", "D3"),
        ("F", "F3"), ("H", "H3"), ("J", "J3"), ("L", "L3"),
    ]
    with pytest.raises(InvalidThirdPlaceCombinationError):
        assign_third_place_slots(pairs)


def test_duplicate_teams_raises():
    pairs = [
        ("A", "X3"), ("B", "X3"), ("C", "C3"), ("D", "D3"),
        ("E", "E3"), ("F", "F3"), ("G", "G3"), ("H", "H3"),
    ]
    with pytest.raises(InvalidThirdPlaceCombinationError):
        assign_third_place_slots(pairs)


def test_valid_eight_returns_correct_slot_keys():
    pairs = [(chr(65 + i), f"{chr(65+i)}3") for i in range(8)]
    out = assign_third_place_slots(pairs)
    assert set(out.keys()) == CORRECT_SLOTS