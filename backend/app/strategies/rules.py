import pandas as pd


def buy_and_hold_signal(df: pd.DataFrame) -> pd.Series:
    return pd.Series(1, index=df.index, name="signal")


def sma_crossover_signal(df: pd.DataFrame) -> pd.Series:
    signal = ((df["sma_50"] > df["sma_200"]) & (df["close"] > df["sma_200"])).astype(int)
    return signal.rename("signal")


def rsi_mean_reversion_signal(df: pd.DataFrame) -> pd.Series:
    signal = ((df["rsi_14"] < 35) & (df["price_above_sma_200"] == 1)).astype(int)
    return signal.rename("signal")


def combined_rule_signal(df: pd.DataFrame) -> pd.Series:
    signal = (
        ((df["sma_50"] > df["sma_200"]) & (df["rsi_14"] < 70) & (df["macd"] > df["macd_signal"]))
        | ((df["rsi_14"] < 35) & (df["price_above_sma_200"] == 1))
    ).astype(int)
    return signal.rename("signal")
