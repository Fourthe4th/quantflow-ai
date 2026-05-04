import os
import time
from datetime import datetime, timezone, timedelta

import pandas as pd
import requests
import yfinance as yf
from sqlalchemy.dialects.postgresql import insert

from app.database.models import Candle
from app.monitoring.logger import get_logger

logger = get_logger(__name__)

RAW_DIR = "storage/raw"
CLEAN_DIR = "storage/cleaned"

COINBASE_PRODUCTS_URL = "https://api.exchange.coinbase.com/products/BTC-USD/candles"


def _iso(dt: datetime) -> str:
    return dt.replace(microsecond=0).isoformat()


def _parse_start(start: str) -> datetime:
    return pd.to_datetime(start, utc=True).to_pydatetime()


def _coinbase_granularity(timeframe: str) -> int:
    if timeframe == "1d":
        return 86400
    if timeframe == "1h":
        return 3600
    if timeframe == "15m":
        return 900
    if timeframe == "4h":
        # Coinbase does not support 4h directly; fetch 1h and resample.
        return 3600
    raise ValueError("timeframe must be one of: 1d, 4h, 1h, 15m")


def fetch_btc_coinbase(start: str = "2014-09-17", timeframe: str = "1d") -> pd.DataFrame:
    """
    Public Coinbase Exchange candles.
    No API key required.

    Coinbase returns rows as:
    [time, low, high, open, close, volume]

    Max ~300 candles per request, so we page through history.
    """
    granularity = _coinbase_granularity(timeframe)
    start_dt = _parse_start(start)
    end_dt = datetime.now(timezone.utc)

    # Safety cap for v1. 15m full history is huge/slow.
    if timeframe == "15m":
        min_start = end_dt - timedelta(days=90)
        if start_dt < min_start:
            logger.info("15m requested; limiting v1 fetch to last 90 days for speed.")
            start_dt = min_start

    rows = []
    cursor = start_dt
    max_span = timedelta(seconds=granularity * 300)

    headers = {
        "User-Agent": "QuantFlowAI/1.0",
        "Accept": "application/json",
    }

    logger.info(f"Fetching BTC-USD Coinbase candles timeframe={timeframe} start={start_dt}")

    while cursor < end_dt:
        batch_end = min(cursor + max_span, end_dt)

        params = {
            "start": _iso(cursor),
            "end": _iso(batch_end),
            "granularity": granularity,
        }

        response = requests.get(
            COINBASE_PRODUCTS_URL,
            params=params,
            headers=headers,
            timeout=30,
        )

        if response.status_code == 429:
            time.sleep(1.5)
            continue

        if response.status_code >= 400:
            raise RuntimeError(
                f"Coinbase candle request failed: HTTP {response.status_code}: {response.text[:300]}"
            )

        data = response.json()

        if isinstance(data, dict) and "message" in data:
            raise RuntimeError(f"Coinbase candle error: {data['message']}")

        for item in data:
            if len(item) >= 6:
                ts, low, high, open_, close, volume = item[:6]
                rows.append(
                    {
                        "timestamp": datetime.fromtimestamp(ts, tz=timezone.utc),
                        "open": open_,
                        "high": high,
                        "low": low,
                        "close": close,
                        "volume": volume,
                    }
                )

        cursor = batch_end
        time.sleep(0.05)

    if not rows:
        raise RuntimeError("No BTC data returned by Coinbase public candles.")

    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert(None)
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

    if timeframe == "4h":
        df = (
            df.set_index("timestamp")
            .resample("4h")
            .agg(
                {
                    "open": "first",
                    "high": "max",
                    "low": "min",
                    "close": "last",
                    "volume": "sum",
                }
            )
            .dropna()
            .reset_index()
        )

    return df[["timestamp", "open", "high", "low", "close", "volume"]]


def _normalize_yahoo_columns(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [str(c[0]).lower() for c in df.columns]
    else:
        df.columns = [str(c).lower() for c in df.columns]
    return df


def fetch_btc_yahoo(start: str = "2014-09-17", interval: str = "1d") -> pd.DataFrame:
    logger.info(f"Fetching BTC-USD from Yahoo Finance interval={interval} start={start}")

    df = yf.download(
        tickers="BTC-USD",
        start=start,
        interval=interval,
        auto_adjust=False,
        progress=False,
        threads=False,
    )

    if df is None or df.empty:
        raise RuntimeError(
            f"No BTC data returned by Yahoo Finance for interval={interval}, start={start}."
        )

    df = _normalize_yahoo_columns(df)
    df = df.reset_index()
    df.columns = [str(c).lower() for c in df.columns]

    date_col = None
    for candidate in ["datetime", "date", "index"]:
        if candidate in df.columns:
            date_col = candidate
            break

    if date_col is None:
        raise RuntimeError(f"Could not find timestamp column. Columns returned: {list(df.columns)}")

    df = df.rename(columns={date_col: "timestamp"})

    required = ["timestamp", "open", "high", "low", "close", "volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise RuntimeError(f"Yahoo data missing columns: {missing}. Columns returned: {list(df.columns)}")

    return df[required]


def clean_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    required = ["timestamp", "open", "high", "low", "close", "volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True).dt.tz_convert(None)

    for col in ["open", "high", "low", "close", "volume"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out = out.dropna(subset=required)
    out = out.drop_duplicates(subset=["timestamp"])
    out = out.sort_values("timestamp")
    out = out[out["close"] > 0]
    out = out[out["high"] >= out[["open", "close"]].max(axis=1)]
    out = out[out["low"] <= out[["open", "close"]].min(axis=1)]
    out = out.reset_index(drop=True)

    if out.empty:
        raise RuntimeError("Cleaned OHLCV data is empty after validation.")

    return out


def persist_csv(df: pd.DataFrame, asset: str, timeframe: str, source: str):
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(CLEAN_DIR, exist_ok=True)

    raw_path = f"{RAW_DIR}/{asset}_{timeframe}_{source}.csv"
    clean_path = f"{CLEAN_DIR}/{asset}_{timeframe}_{source}.csv"

    df.to_csv(raw_path, index=False)
    clean = clean_ohlcv(df)
    clean.to_csv(clean_path, index=False)

    return raw_path, clean_path, clean


def upsert_candles(db, df: pd.DataFrame, asset: str, timeframe: str, source: str) -> int:
    rows = []

    for _, r in df.iterrows():
        ts = r["timestamp"]
        if hasattr(ts, "to_pydatetime"):
            ts = ts.to_pydatetime()

        rows.append(
            {
                "asset": asset,
                "timeframe": timeframe,
                "source": source,
                "timestamp": ts,
                "open": float(r["open"]),
                "high": float(r["high"]),
                "low": float(r["low"]),
                "close": float(r["close"]),
                "volume": float(r["volume"]),
            }
        )

    if not rows:
        return 0

    stmt = insert(Candle).values(rows)
    stmt = stmt.on_conflict_do_update(
        constraint="uq_asset_tf_ts",
        set_={
            "open": stmt.excluded.open,
            "high": stmt.excluded.high,
            "low": stmt.excluded.low,
            "close": stmt.excluded.close,
            "volume": stmt.excluded.volume,
            "source": stmt.excluded.source,
        },
    )

    db.execute(stmt)
    db.commit()

    return len(rows)


def ingest_btc(db=None, timeframe: str = "1d", start: str = "2014-09-17", source: str = "coinbase"):
    if timeframe not in ["1d", "4h", "1h", "15m"]:
        raise ValueError("timeframe must be one of: 1d, 4h, 1h, 15m")

    if source == "yahoo":
        interval_map = {
            "1d": "1d",
            "4h": "1h",
            "1h": "1h",
            "15m": "15m",
        }
        df = fetch_btc_yahoo(start=start, interval=interval_map[timeframe])
        source_name = "yahoo"
    else:
        df = fetch_btc_coinbase(start=start, timeframe=timeframe)
        source_name = "coinbase"

    clean = clean_ohlcv(df)
    raw_path, clean_path, clean = persist_csv(clean, "BTC-USD", timeframe, source_name)

    inserted = 0
    if db is not None:
        inserted = upsert_candles(db, clean, "BTC-USD", timeframe, source_name)

    return {
        "asset": "BTC-USD",
        "timeframe": timeframe,
        "source": source_name,
        "rows": len(clean),
        "db_rows_upserted": inserted,
        "raw_path": raw_path,
        "clean_path": clean_path,
        "first_timestamp": str(clean["timestamp"].min()),
        "last_timestamp": str(clean["timestamp"].max()),
    }


def load_clean_csv(timeframe: str = "1d") -> pd.DataFrame:
    coinbase_path = f"{CLEAN_DIR}/BTC-USD_{timeframe}_coinbase.csv"
    yahoo_path = f"{CLEAN_DIR}/BTC-USD_{timeframe}_yahoo.csv"

    if os.path.exists(coinbase_path):
        path = coinbase_path
    elif os.path.exists(yahoo_path):
        path = yahoo_path
    else:
        ingest_btc(None, timeframe=timeframe, source="coinbase")
        path = coinbase_path

    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    return df