import numpy as np
import pandas as pd


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(period).mean()
    avg_loss = loss.rolling(period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high_low = df["high"] - df["low"]
    high_close = (df["high"] - df["close"].shift()).abs()
    low_close = (df["low"] - df["close"].shift()).abs()
    true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return true_range.rolling(period).mean()


def add_features(df: pd.DataFrame, horizon: int = 1, threshold: float = 0.01) -> pd.DataFrame:
    out = df.copy().sort_values("timestamp")

    for n in [1, 3, 7, 30]:
        out[f"return_{n}"] = out["close"].pct_change(n)

    out["sma_20"] = out["close"].rolling(20).mean()
    out["sma_50"] = out["close"].rolling(50).mean()
    out["sma_200"] = out["close"].rolling(200).mean()
    out["ema_12"] = out["close"].ewm(span=12, adjust=False).mean()
    out["ema_26"] = out["close"].ewm(span=26, adjust=False).mean()

    out["rsi_14"] = rsi(out["close"], 14)

    out["macd"] = out["ema_12"] - out["ema_26"]
    out["macd_signal"] = out["macd"].ewm(span=9, adjust=False).mean()

    low_14 = out["low"].rolling(14).min()
    high_14 = out["high"].rolling(14).max()
    out["stoch_osc"] = 100 * (out["close"] - low_14) / (high_14 - low_14)

    out["atr_14"] = atr(out, 14)
    out["rolling_volatility_20"] = out["return_1"].rolling(20).std()
    out["bb_mid"] = out["close"].rolling(20).mean()
    out["bb_std"] = out["close"].rolling(20).std()
    out["bb_upper"] = out["bb_mid"] + 2 * out["bb_std"]
    out["bb_lower"] = out["bb_mid"] - 2 * out["bb_std"]

    out["volume_ma_20"] = out["volume"].rolling(20).mean()
    out["volume_spike_ratio"] = out["volume"] / out["volume_ma_20"]

    out["price_above_sma_200"] = (out["close"] > out["sma_200"]).astype(int)
    out["sma_50_200_crossover"] = (out["sma_50"] > out["sma_200"]).astype(int)

    out["future_return"] = out["close"].shift(-horizon) / out["close"] - 1
    out["target"] = (out["future_return"] > threshold).astype(int)

    return out.dropna().reset_index(drop=True)


FEATURE_COLUMNS = [
    "return_1",
    "return_3",
    "return_7",
    "return_30",
    "sma_20",
    "sma_50",
    "sma_200",
    "ema_12",
    "ema_26",
    "rsi_14",
    "macd",
    "macd_signal",
    "stoch_osc",
    "atr_14",
    "rolling_volatility_20",
    "bb_upper",
    "bb_lower",
    "volume_ma_20",
    "volume_spike_ratio",
    "price_above_sma_200",
    "sma_50_200_crossover",
]
