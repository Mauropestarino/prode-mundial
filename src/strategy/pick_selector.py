from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PickCandidate:
    market: str
    selection: str
    model_prob: float
    pool_share: float
    ev: float
    leverage: float


def select_optimal_picks(candidates: list[PickCandidate], mode: str = "aggressive") -> list[PickCandidate]:
    if mode == "aggressive":
        return sorted(candidates, key=lambda c: (c.ev, c.leverage, -c.pool_share), reverse=True)
    return sorted(candidates, key=lambda c: c.ev, reverse=True)


def validate_picks_coherence(picks: list[PickCandidate]) -> list[str]:
    warnings: list[str] = []
    champions = [p for p in picks if p.market == "champion"]
    top_scorers = [p for p in picks if p.market == "top_scorer"]
    if champions and top_scorers:
        champion = champions[0].selection
        scorer = top_scorers[0].selection
        if champion not in scorer:
            warnings.append("Posible incoherencia: goleador no alineado con pick de campeon.")
    chalky = [p for p in picks if p.pool_share > 0.35]
    if len(chalky) >= 3:
        warnings.append("Picks excesivamente chalky: demasiada popularidad del pool.")
    return warnings
