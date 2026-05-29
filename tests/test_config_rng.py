from src.models.data_models import GlobalConfig
from src.utils.rng import build_rng


def test_rng_is_deterministic():
    cfg = GlobalConfig(seed=123)
    r1 = build_rng(cfg).integers(0, 1000, size=5).tolist()
    r2 = build_rng(cfg).integers(0, 1000, size=5).tolist()
    assert r1 == r2
