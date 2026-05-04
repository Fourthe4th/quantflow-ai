import pandas as pd
from fastapi.testclient import TestClient
from app.main import app
from app.data.ingestion import clean_ohlcv
from app.features.engineering import add_features
from app.strategies.rules import sma_crossover_signal, rsi_mean_reversion_signal, combined_rule_signal
from app.backtesting.engine import run_backtest
from app.backtesting.metrics import max_drawdown
from app.risk.engine import RiskEngine

client = TestClient(app)


def sample_df(n=260):
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    close = pd.Series(range(100, 100 + n)).astype(float)
    return pd.DataFrame(
        {
            "timestamp": dates,
            "open": close - 1,
            "high": close + 2,
            "low": close - 2,
            "close": close,
            "volume": 1000,
        }
    )


def test_health_endpoint():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_clean_ohlcv_removes_bad_rows():
    df = sample_df(5)
    df.loc[1, "close"] = None
    cleaned = clean_ohlcv(df)
    assert len(cleaned) == 4


def test_clean_ohlcv_required_columns():
    try:
        clean_ohlcv(pd.DataFrame({"close": [1]}))
        assert False
    except ValueError:
        assert True


def test_feature_generation_has_target():
    feat = add_features(sample_df(), horizon=1)
    assert "target" in feat.columns
    assert "rsi_14" in feat.columns


def test_feature_generation_has_all_return_windows():
    feat = add_features(sample_df(), horizon=1)
    for c in ["return_1", "return_3", "return_7", "return_30"]:
        assert c in feat.columns


def test_sma_strategy_signal_binary():
    feat = add_features(sample_df(), horizon=1)
    sig = sma_crossover_signal(feat)
    assert set(sig.unique()).issubset({0, 1})


def test_rsi_strategy_signal_binary():
    feat = add_features(sample_df(), horizon=1)
    sig = rsi_mean_reversion_signal(feat)
    assert set(sig.unique()).issubset({0, 1})


def test_combined_strategy_signal_binary():
    feat = add_features(sample_df(), horizon=1)
    sig = combined_rule_signal(feat)
    assert set(sig.unique()).issubset({0, 1})


def test_risk_position_sizing():
    risk = RiskEngine()
    result = risk.position_size(account_equity=10000, stop_loss_distance=0.03, price=50000)
    assert result["position_value"] <= 2000
    assert result["quantity"] > 0


def test_risk_blocks_drawdown():
    risk = RiskEngine()
    assert risk.allow_new_trade(drawdown=0.25, open_positions=0) is False


def test_risk_blocks_open_position_limit():
    risk = RiskEngine()
    assert risk.allow_new_trade(drawdown=0.01, open_positions=1) is False


def test_max_drawdown():
    equity = pd.Series([100, 110, 90, 120])
    assert max_drawdown(equity) > 0


def test_backtest_returns_metrics():
    feat = add_features(sample_df(), horizon=1)
    feat["signal"] = 1
    result = run_backtest(feat)
    assert "metrics" in result
    assert "equity_curve" in result


def test_backtest_tracks_fees():
    feat = add_features(sample_df(), horizon=1)
    feat["signal"] = 1
    result = run_backtest(feat)
    assert result["metrics"]["fees_paid"] >= 0


def test_backtest_has_benchmark():
    feat = add_features(sample_df(), horizon=1)
    feat["signal"] = 1
    result = run_backtest(feat)
    assert "benchmark_return" in result["metrics"]
