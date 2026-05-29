from __future__ import annotations

import numpy as np

from src.models.data_models import GlobalConfig


def build_rng(config: GlobalConfig) -> np.random.Generator:
    return np.random.default_rng(config.seed)
