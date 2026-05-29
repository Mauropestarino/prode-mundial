"""
src/simulation/third_place.py
Assigns the 8 best third-placed teams to their official R32 bracket slots.

Slot → Group winner that faces the 3rd-place team (official FIFA R32 matchups):
  "74" → 1E  |  "77" → 1I  |  "79" → 1A  |  "80" → 1L
  "81" → 1D  |  "82" → 1G  |  "85" → 1B  |  "87" → 1K

Source: Wikipedia - 2026 FIFA World Cup knockout stage (verified against
        Annex C of the official FIFA 2026 Competition Regulations).
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class InvalidThirdPlaceCombinationError(Exception):
    """Raised when third-place assignment inputs are invalid."""


# Official match slots where a group winner faces a best-third-placed team.
# Corrected from prior version (was {"83","84","88"} — wrong match numbers).
SLOTS: list[str] = ["74", "77", "79", "80", "81", "82", "85", "87"]

# Maps each slot to which group winner occupies it (for bracket building).
SLOT_TO_WINNER: dict[str, str] = {
    "74": "1E", "77": "1I", "79": "1A", "80": "1L",
    "81": "1D", "82": "1G", "85": "1B", "87": "1K",
}

_COMBINATIONS_PATH = Path("config/third_place_combinations.json")
_combinations_cache: dict[str, dict[str, str]] | None = None


def _load_combinations() -> dict[str, dict[str, str]]:
    """Load the 495-combination table from config (lazy, cached)."""
    global _combinations_cache
    if _combinations_cache is not None:
        return _combinations_cache
    if _COMBINATIONS_PATH.exists():
        _combinations_cache = json.loads(_COMBINATIONS_PATH.read_text(encoding="utf-8"))
        logger.info("Loaded %d third-place combinations.", len(_combinations_cache))
    else:
        logger.warning(
            "third_place_combinations.json not found at %s — "
            "using rank-order fallback for slot assignment.",
            _COMBINATIONS_PATH,
        )
        _combinations_cache = {}
    return _combinations_cache


def assign_third_place_slots(
    sorted_thirds: list[tuple[str, str]],
    combinations: dict[str, dict[str, str]] | None = None,
) -> dict[str, str]:
    """
    Map the 8 best third-placed teams to their official R32 bracket slots.

    Args:
        sorted_thirds: List of (group_letter, team_code) sorted best-first.
                       Must have exactly 8 entries with unique groups and teams.
        combinations:  The 495-entry lookup table (slot → group_letter).
                       If None, falls back to rank-order assignment.

    Returns:
        Dict mapping slot string → team_code, e.g. {"74": "ESP", "77": "BRA", ...}
    """
    if len(sorted_thirds) != 8:
        raise InvalidThirdPlaceCombinationError(
            f"Expected exactly 8 third-place teams, got {len(sorted_thirds)}"
        )
    groups = [g for g, _ in sorted_thirds]
    teams  = [t for _, t in sorted_thirds]
    if len(set(groups)) != 8:
        raise InvalidThirdPlaceCombinationError("Duplicated qualifying third-place groups.")
    if len(set(teams)) != 8:
        raise InvalidThirdPlaceCombinationError("Duplicated third-place team codes.")

    combo_table = combinations if combinations is not None else _load_combinations()
    combo_key = "".join(sorted(groups))

    if combo_table and combo_key in combo_table:
        # Official FIFA lookup: slot → group_letter → team_code
        slot_to_group = combo_table[combo_key]
        group_to_team = {g: t for g, t in sorted_thirds}
        assigned: dict[str, str] = {}
        for slot in SLOTS:
            g = slot_to_group.get(slot)
            if g is None or g not in group_to_team:
                raise InvalidThirdPlaceCombinationError(
                    f"Combination {combo_key}: slot {slot} maps to group {g!r} "
                    "which is not in the qualifying set."
                )
            assigned[slot] = group_to_team[g]
    else:
        # Fallback: assign in rank order (used when combo table is incomplete).
        # This is less accurate but never crashes.
        if combo_table:
            logger.debug("Combination key %s not in table — using rank-order fallback.", combo_key)
        assigned = {slot: sorted_thirds[i][1] for i, slot in enumerate(SLOTS)}

    if len(set(assigned.values())) != 8:
        raise InvalidThirdPlaceCombinationError("Duplicate team in final slot assignment.")
    return assigned


def select_best_thirds(
    ranked_groups: dict[str, list[str]],
    standings: dict[str, dict[str, int]],
    combinations: dict[str, dict[str, str]] | None = None,
) -> dict[str, str]:
    """
    Identify the 8 best third-placed teams across all 12 groups and assign
    them to their official R32 bracket slots.

    Args:
        ranked_groups:  Dict group_letter → [1st, 2nd, 3rd, 4th] team codes.
        standings:      Dict team_code → {"pts": int, "gd": int, "gf": int}.
        combinations:   Optional pre-loaded 495-entry combo table.

    Returns:
        Dict slot_string → team_code for the 8 qualifying third-placed teams.
    """
    thirds = [
        (g, teams[2])
        for g, teams in ranked_groups.items()
        if len(teams) >= 3
    ]
    thirds_sorted = sorted(
        thirds,
        key=lambda x: (
            standings[x[1]]["pts"],
            standings[x[1]]["gd"],
            standings[x[1]]["gf"],
            x[0],  # group letter as deterministic tiebreak
        ),
        reverse=True,
    )[:8]

    return assign_third_place_slots(thirds_sorted, combinations)