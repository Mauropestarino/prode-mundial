from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class GlobalConfig:
    seed: int = 42
    n_simulations: int = 10_000
    decay_xi_pre2022: float = 0.0019
    decay_xi_post2022: float = 0.0008
    home_advantage_default: float = 0.25
    regularization_lambda: float = 0.1
    mode: str = "aggressive"
    pool_temperature: float = 1.4
    pool_favorite_bias: float = 0.15
    pool_round_score_bias: float = 0.10
    lambda_aggressive: float = 0.5
    dynamic_refit_every_matchdays: int = 2
    surprise_alpha_discount: float = 0.5
    top_scorer_distribution_temperature: float = 1.0


@dataclass
class Team:
    code: str
    name: str
    confederation: str
    elo: float
    fifa_rank: int
    is_host: bool
    host_cities: list[str] = field(default_factory=list)
    group: str = ""
    data_count: int = 0


@dataclass
class HistoricalMatch:
    date: str
    home_team: str
    away_team: str
    home_goals: int
    away_goals: int
    tournament: str
    neutral: bool
    weight: float = 1.0


@dataclass
class DCParams:
    attack: dict[str, float]
    defense: dict[str, float]
    intercept: float
    home_advantage: float
    rho: float
    teams: list[str]
    fit_date: str
    n_matches: int


@dataclass
class MatchResult:
    home_team: str
    away_team: str
    home_goals: int
    away_goals: int
    phase: str
    venue: str
    went_to_et: bool = False
    went_to_pens: bool = False
    pen_winner: str = ""


@dataclass
class SimulationRun:
    run_id: int
    champion: str
    runner_up: str
    third: str
    fourth: str
    team_phase_reached: dict[str, str]
    top_scorer: str
    top_scorer_goals: int
    player_goals: dict[str, int]
    all_matches: list[MatchResult] = field(default_factory=list)


@dataclass
class Player:
    name: str
    team: str
    position: str
    age_2026: int
    goals_per_match: float
    matches_last24m: int
    is_penalty_taker: bool
    creative_role: bool
    market_value_eur_m: float
    popularity_score: float
