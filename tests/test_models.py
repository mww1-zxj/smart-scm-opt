import numpy as np

from src.models import baseline_forecasts, metrics


def test_metrics_perfect_prediction():
    y = np.array([10.0, 20.0, 30.0])
    m = metrics(y, y)
    assert m["MAE"] == 0 and m["WAPE"] == 0 and m["Bias"] == 0


def test_metrics_wape():
    y = np.array([100.0, 100.0])
    m = metrics(y, np.array([110.0, 90.0]))
    assert m["MAE"] == 10
    assert abs(m["WAPE"] - 0.1) < 1e-9


class _FakeSD:
    def __init__(self):
        rng = np.random.default_rng(0)
        self.demand = rng.poisson(50, size=(5, 200)).astype(float)
        import pandas as pd
        self.dates = pd.date_range("2025-01-01", periods=200, freq="D")
        self.series = pd.DataFrame({"sku_id": [f"S{i}" for i in range(5)],
                                    "warehouse": ["华北仓"] * 5})


def test_baselines_shape_and_nonnegative():
    sd = _FakeSD()
    out = baseline_forecasts(sd, origin=199, horizon=30)
    assert set(out) == {"移动平均MA28", "季节朴素", "指数平滑SES"}
    for pred in out.values():
        assert pred.shape == (5, 30)
        assert (pred >= 0).all()
