from __future__ import annotations

class InvalidThirdPlaceCombinationError(Exception):
    """Raised when third-place assignment inputs are invalid."""


SLOTS = ["74", "77", "79", "80", "83", "84", "87", "88"]


def assign_third_place_slots(sorted_thirds: list[tuple[str, str]]) -> dict[str, str]:
    if len(sorted_thirds) != 8:
        raise InvalidThirdPlaceCombinationError(
            f"Expected exactly 8 third-place teams, got {len(sorted_thirds)}"
        )
    groups = [g for g, _ in sorted_thirds]
    if len(set(groups)) != 8:
        raise InvalidThirdPlaceCombinationError("Duplicated qualifying third-place groups detected")
    teams = [t for _, t in sorted_thirds]
    if len(set(teams)) != 8:
        raise InvalidThirdPlaceCombinationError("Duplicated third-place teams detected")
    assigned = {slot: sorted_thirds[i][1] for i, slot in enumerate(SLOTS)}
    if len(set(assigned.values())) != 8:
        raise InvalidThirdPlaceCombinationError("Duplicate team assignment detected")
    return assigned


def select_best_thirds(
    ranked_groups: dict[str, list[str]],
    standings: dict[str, dict[str, int]],
    combinations: dict[str, dict[str, str]] | None = None,
) -> dict[str, str]:
    _ = combinations
    thirds = [(g, teams[2]) for g, teams in ranked_groups.items() if len(teams) >= 3]
    thirds_sorted = sorted(
        thirds,
        key=lambda x: (
            standings[x[1]]["pts"],
            standings[x[1]]["gd"],
            standings[x[1]]["gf"],
            x[0],  # deterministic tie-break fallback
        ),
        reverse=True,
    )[:8]
    return assign_third_place_slots(thirds_sorted)
