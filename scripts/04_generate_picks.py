import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.strategy.pick_selector import PickCandidate, select_optimal_picks, validate_picks_coherence


def main() -> None:
    candidates = [
        PickCandidate("champion", "ARG", 0.19, 0.23, 1.42, 0.77),
        PickCandidate("champion", "FRA", 0.18, 0.28, 1.31, 0.66),
        PickCandidate("top_scorer", "ARG Striker", 0.14, 0.11, 1.58, 0.81),
        PickCandidate("exact_score", "BRA 2-1 ESP", 0.07, 0.02, 2.42, 1.31),
    ]
    picks = select_optimal_picks(candidates, mode="aggressive")[:3]
    warnings = validate_picks_coherence(picks)
    payload = {
        "picks": [asdict(p) for p in picks],
        "warnings": warnings,
    }
    Path("output").mkdir(exist_ok=True)
    Path("output/picks.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    Path("output/report.md").write_text(
        "# Prode Report\n\n"
        f"- Picks generated: {len(picks)}\n"
        f"- Warnings: {len(warnings)}\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
