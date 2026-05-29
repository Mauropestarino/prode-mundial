from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.models.data_models import GlobalConfig


def load_config(path: str | Path | None = None) -> GlobalConfig:
    if path is None:
        return GlobalConfig()
    cfg_path = Path(path)
    data: dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8"))
    config = GlobalConfig(**data)
    if config.n_simulations <= 0:
        raise ValueError("n_simulations must be > 0")
    if config.mode not in {"aggressive", "balanced", "conservative"}:
        raise ValueError("mode must be one of aggressive/balanced/conservative")
    return config
