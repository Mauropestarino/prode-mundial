import json
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@dataclass
class SimSanity:
    avg_goals: float
    draw_rate: float
    top_champions: list[tuple[str, float]]
    goals_mean: float
    goals_std: float
    avg_matches_per_team: float


def build_sanity_from_runs(path: str = "output/simulation_runs.json") -> SimSanity:
    runs = json.loads(Path(path).read_text(encoding="utf-8"))
    if not runs:
        raise ValueError("No simulation runs found.")

    champions = Counter(r["champion"] for r in runs)
    n_runs = len(runs)
    top_champions = [(t, c / n_runs) for t, c in champions.most_common(10)]

    goals_per_match: list[int] = []
    draws = 0
    team_match_counts: defaultdict[str, int] = defaultdict(int)

    for run in runs:
        for m in run.get("all_matches", []):
            total_goals = int(m["home_goals"]) + int(m["away_goals"])
            goals_per_match.append(total_goals)
            if int(m["home_goals"]) == int(m["away_goals"]):
                draws += 1
            team_match_counts[m["home_team"]] += 1
            team_match_counts[m["away_team"]] += 1

    if not goals_per_match:
        raise ValueError("No matches found in simulation runs.")

    avg_goals = sum(goals_per_match) / len(goals_per_match)
    draw_rate = draws / len(goals_per_match)
    goals_mean = statistics.mean(goals_per_match)
    goals_std = statistics.pstdev(goals_per_match)
    avg_matches_per_team = (
        (statistics.mean(team_match_counts.values()) / n_runs) if team_match_counts else 0.0
    )

    return SimSanity(
        avg_goals=avg_goals,
        draw_rate=draw_rate,
        top_champions=top_champions,
        goals_mean=goals_mean,
        goals_std=goals_std,
        avg_matches_per_team=avg_matches_per_team,
    )


def sanity_report(sim: SimSanity) -> None:
    print("=== CORE METRICS ===")
    print("Avg goals:", round(sim.avg_goals, 4))
    print("Draw rate:", round(sim.draw_rate, 4))

    print("\n=== CHAMPIONS ===")
    for t, p in sim.top_champions[:10]:
        print(t, round(p, 4))

    print("\n=== GOALS DISTRIBUTION ===")
    print("Mean:", round(sim.goals_mean, 4))
    print("Std:", round(sim.goals_std, 4))

    print("\n=== KNOCKOUT ===")
    print("Avg matches per team:", round(sim.avg_matches_per_team, 4))


if __name__ == "__main__":
    sim = build_sanity_from_runs()
    sanity_report(sim)
