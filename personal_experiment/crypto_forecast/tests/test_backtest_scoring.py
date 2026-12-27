"""Backtest scoring on SYNTHETIC candles and hand-made persisted forecasts."""
import json

import numpy as np
import pandas as pd

from src.data import candles
from src.evaluation import backtest

CFG = {
    "venue": "coinbase", "assets": {"BTC": "BTC-USD"}, "gap_policy": "strict", "max_filled_bars": 0,
    "runs": {"daily": {"interval": "1d", "lookback": 10, "horizons": [3]}},
    "backtest": {"validation": ["2025-01-01", "2025-07-01"], "test": ["2025-07-01", "2026-01-01"],
                 "origin_every": {"1d": "7D"}, "baselines": ["persistence"]},
}


def write_fixture(tmp_path, p0):
    t = pd.date_range("2024-12-01", periods=400, freq="1D", tz="UTC")
    c = np.full(len(t), p0)
    raw = pd.DataFrame({"open_time": t, "open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1.0})
    df = candles.finalize(raw, "1d", pd.Timestamp("2027-01-01", tz="UTC"))
    candles.save(df, {}, candles.data_path(tmp_path / "data", "coinbase", "BTC-USD", "1d"))
    origin = pd.Timestamp("2025-03-05", tz="UTC")
    fdir = tmp_path / "out" / "daily" / "forecasts"
    fdir.mkdir(parents=True)
    kronos = np.zeros((1, 4, 3, 6), np.float32)
    kronos[..., 3] = np.float32(p0 * 1.02)
    np.savez_compressed(fdir / "x.npz", kronos=kronos, assets=np.array(["BTC"]), p0=np.array([p0]),
                        filled=np.array([0]), clip_rate=np.array([0.0]),
                        **{"base__BTC|persistence": np.full((5, 3), p0, np.float32)},
                        meta=json.dumps({"origin": str(origin), "max_context_close_time": str(origin)}))
    return dict(CFG, data_dir=str(tmp_path / "data"))


def test_persistence_ties_are_not_counted_as_moves(tmp_path):
    p0 = 49181.35  # not exactly representable in float32
    assert float(np.float32(p0)) != p0
    cfg = write_fixture(tmp_path, p0)
    df = backtest.score(cfg, "daily", tmp_path / "out")
    pers = df[df["model"] == "persistence"].iloc[0]
    assert pers["p_up"] == 0.0          # flat paths never end above the last close
    assert abs(pers["crps"]) < 1e-6     # realized price is flat too (float32 rounding only)
    kr = df[df["model"] == "kronos"].iloc[0]
    assert kr["p_up"] == 1.0 and kr["split"] == "validation"
