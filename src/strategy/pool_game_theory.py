from __future__ import annotations

import numpy as np

from src.models.data_models import GlobalConfig


def compute_pool_distribution(
    score_matrix: np.ndarray, config: GlobalConfig, favorite_is_home: bool
) -> np.ndarray:
    temp = max(0.2, config.pool_temperature)
    p = np.power(score_matrix, 1.0 / temp)
    if favorite_is_home:
        for i in range(p.shape[0]):
            for j in range(p.shape[1]):
                if i > j:
                    p[i, j] *= (1.0 + config.pool_favorite_bias)
    for i in range(p.shape[0]):
        for j in range(p.shape[1]):
            if (i in {0, 1, 2}) and (j in {0, 1, 2}):
                p[i, j] *= (1.0 + config.pool_round_score_bias)
    p /= p.sum()
    return p


def compute_pick_ev(
    model_prob: float,
    pool_share: float,
    points_if_hit: float,
    config: GlobalConfig,
) -> float:
    ev_raw = model_prob * points_if_hit
    return ev_raw * (1.0 - config.lambda_aggressive * pool_share)
