import math
from fastapi import APIRouter, Depends, Query, HTTPException
from sqlalchemy.orm import Session

from app.database.db import get_db
from app.database.models import BacktestRun, Signal
from app.database.repositories import (
    save_backtest_run,
    backtest_run_summary,
    backtest_run_detail,
    save_signal,
    signal_summary,
    save_model_training_run,
)
from app.data.ingestion import ingest_btc, load_clean_csv
from app.features.engineering import add_features
from app.strategies.rules import (
    buy_and_hold_signal,
    sma_crossover_signal,
    rsi_mean_reversion_signal,
    combined_rule_signal,
)
from app.backtesting.engine import run_backtest
from app.models.ml import train_models, latest_ml_signal, add_historical_ml_signals
from app.core.config import settings

router = APIRouter()

LAST_BACKTEST = {}
LAST_SIGNAL = {}


def finite_float(value, default=0.0):
    try:
        if value is None:
            return default
        value = float(value)
        if math.isnan(value) or math.isinf(value):
            return default
        return value
    except Exception:
        return default


def finite_int(value, default=0):
    try:
        if value is None:
            return default
        return int(value)
    except Exception:
        return default


def clean_json(value):
    if isinstance(value, dict):
        return {k: clean_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean_json(v) for v in value]
    if isinstance(value, tuple):
        return [clean_json(v) for v in value]
    if isinstance(value, float):
        return finite_float(value)
    return value


def horizon_for_timeframe(timeframe: str) -> int:
    return {"1d": 1, "4h": 4, "1h": 12, "15m": 48}.get(timeframe, 1)


def fail(exc: Exception):
    raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {str(exc)}")


def build_strategy_frame(strategy: str, timeframe: str):
    df = load_clean_csv(timeframe=timeframe)
    feat = add_features(df, horizon=horizon_for_timeframe(timeframe))

    if strategy == "buy_and_hold":
        feat["signal"] = buy_and_hold_signal(feat)
    elif strategy == "sma_crossover":
        feat["signal"] = sma_crossover_signal(feat)
    elif strategy == "rsi_mean_reversion":
        feat["signal"] = rsi_mean_reversion_signal(feat)
    elif strategy == "combined_rule":
        feat["signal"] = combined_rule_signal(feat)
    elif strategy == "ml_random_forest":
        feat = add_historical_ml_signals(feat, model_name="random_forest", threshold=0.55)
    elif strategy == "ml_logistic_regression":
        feat = add_historical_ml_signals(feat, model_name="logistic_regression", threshold=0.55)
    elif strategy == "ml_xgboost":
        feat = add_historical_ml_signals(feat, model_name="xgboost", threshold=0.55)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    return feat


def execute_backtest(strategy: str, timeframe: str):
    feat = build_strategy_frame(strategy=strategy, timeframe=timeframe)

    return run_backtest(
        feat,
        starting_capital=settings.starting_capital,
        fee=settings.trading_fee,
        slippage=settings.slippage,
        stop_loss=settings.stop_loss,
        take_profit=settings.take_profit,
        max_drawdown_cutoff=settings.max_drawdown_cutoff,
        cooldown_candles=settings.cooldown_candles,
        max_position_size=settings.max_position_size,
    )


@router.get("/health")
def health():
    return {"status": "ok", "service": "QuantFlow AI"}


@router.post("/market-data/ingest")
def ingest_market_data(
    timeframe: str = Query("1d", pattern="^(1d|4h|1h|15m)$"),
    start: str = "2014-09-17",
    db: Session = Depends(get_db),
):
    try:
        return ingest_btc(db=db, timeframe=timeframe, start=start)
    except Exception as exc:
        fail(exc)


@router.get("/market-data/btc")
def get_market_data(timeframe: str = "1d", limit: int = 500):
    try:
        df = load_clean_csv(timeframe=timeframe)
        return df.tail(limit).to_dict(orient="records")
    except Exception as exc:
        fail(exc)


@router.get("/features/btc")
def get_features(timeframe: str = "1d", limit: int = 300):
    try:
        df = load_clean_csv(timeframe=timeframe)
        feat = add_features(df, horizon=horizon_for_timeframe(timeframe))
        return clean_json(feat.tail(limit).to_dict(orient="records"))
    except Exception as exc:
        fail(exc)


@router.get("/backtests")
def get_latest_backtest():
    return clean_json(LAST_BACKTEST or {"message": "No backtest run yet."})


@router.post("/backtests/run")
def run_backtest_endpoint(
    strategy: str = "combined_rule",
    timeframe: str = "1d",
    persist: bool = True,
    db: Session = Depends(get_db),
):
    try:
        result = execute_backtest(strategy=strategy, timeframe=timeframe)

        global LAST_BACKTEST
        LAST_BACKTEST = {
            "strategy": strategy,
            "timeframe": timeframe,
            **result,
        }

        if persist:
            saved = save_backtest_run(
                db,
                strategy=strategy,
                timeframe=timeframe,
                result=result,
                settings=settings,
            )
            LAST_BACKTEST["backtest_run_id"] = saved.id

        return clean_json(LAST_BACKTEST)
    except Exception as exc:
        fail(exc)


@router.get("/backtests/history")
def get_backtest_history(limit: int = 25, db: Session = Depends(get_db)):
    try:
        runs = (
            db.query(BacktestRun)
            .order_by(BacktestRun.created_at.desc())
            .limit(limit)
            .all()
        )
        return clean_json([backtest_run_summary(r) for r in runs])
    except Exception as exc:
        fail(exc)


@router.get("/backtests/compare")
def compare_strategies(timeframe: str = "1d", include_ml: bool = False):
    base_strategies = [
        "buy_and_hold",
        "sma_crossover",
        "rsi_mean_reversion",
        "combined_rule",
    ]

    ml_strategies = [
        "ml_random_forest",
        "ml_logistic_regression",
        "ml_xgboost",
    ]

    strategies = base_strategies + ml_strategies if include_ml else base_strategies
    results = []

    for strategy in strategies:
        try:
            result = execute_backtest(strategy=strategy, timeframe=timeframe)
            m = result.get("metrics", {}) or {}

            row = {
                "strategy": strategy,
                "timeframe": timeframe,
                "total_return": finite_float(m.get("total_return")),
                "annualized_return": finite_float(m.get("annualized_return")),
                "sharpe_ratio": finite_float(m.get("sharpe_ratio")),
                "sortino_ratio": finite_float(m.get("sortino_ratio")),
                "max_drawdown": finite_float(m.get("max_drawdown")),
                "win_rate": finite_float(m.get("win_rate")),
                "profit_factor": finite_float(m.get("profit_factor")),
                "number_of_trades": finite_int(m.get("number_of_trades")),
                "fees_paid": finite_float(m.get("fees_paid")),
                "exposure_time": finite_float(m.get("exposure_time")),
                "benchmark_return": finite_float(m.get("benchmark_return")),
                "error": None,
            }

            results.append(row)

        except Exception as strategy_exc:
            results.append(
                {
                    "strategy": strategy,
                    "timeframe": timeframe,
                    "total_return": -999.0,
                    "annualized_return": 0.0,
                    "sharpe_ratio": 0.0,
                    "sortino_ratio": 0.0,
                    "max_drawdown": 0.0,
                    "win_rate": 0.0,
                    "profit_factor": 0.0,
                    "number_of_trades": 0,
                    "fees_paid": 0.0,
                    "exposure_time": 0.0,
                    "benchmark_return": 0.0,
                    "error": f"{type(strategy_exc).__name__}: {str(strategy_exc)}",
                }
            )

    results = sorted(results, key=lambda x: finite_float(x.get("total_return"), -999.0), reverse=True)
    valid_results = [r for r in results if not r.get("error")]

    return clean_json(
        {
            "timeframe": timeframe,
            "include_ml": include_ml,
            "results": results,
            "best_strategy": valid_results[0]["strategy"] if valid_results else None,
        }
    )


@router.get("/backtests/{backtest_id}")
def get_backtest_detail(backtest_id: int, db: Session = Depends(get_db)):
    try:
        run = db.query(BacktestRun).filter(BacktestRun.id == backtest_id).first()
        if not run:
            raise HTTPException(status_code=404, detail="Backtest run not found")
        return clean_json(backtest_run_detail(run))
    except HTTPException:
        raise
    except Exception as exc:
        fail(exc)


@router.post("/models/train")
def train_model_endpoint(timeframe: str = "1d", db: Session = Depends(get_db)):
    try:
        df = load_clean_csv(timeframe=timeframe)
        feat = add_features(df, horizon=horizon_for_timeframe(timeframe))
        report = train_models(feat)
        saved = save_model_training_run(db, timeframe=timeframe, report=report)
        return clean_json({"training_run_id": saved.id, "report": report})
    except Exception as exc:
        fail(exc)


@router.get("/signals/latest")
def get_latest_signal():
    return clean_json(LAST_SIGNAL or {"message": "No signal generated yet."})


@router.post("/signals/generate")
def generate_signal(
    timeframe: str = "1d",
    model_name: str = "random_forest",
    persist: bool = True,
    db: Session = Depends(get_db),
):
    try:
        df = load_clean_csv(timeframe=timeframe)
        feat = add_features(df, horizon=horizon_for_timeframe(timeframe))
        signal = latest_ml_signal(feat, model_name=model_name)

        global LAST_SIGNAL
        LAST_SIGNAL = signal

        if persist:
            saved = save_signal(db, signal_payload=signal, timeframe=timeframe)
            LAST_SIGNAL["signal_id"] = saved.id

        return clean_json(LAST_SIGNAL)
    except Exception as exc:
        fail(exc)


@router.get("/signals/history")
def get_signal_history(limit: int = 25, db: Session = Depends(get_db)):
    try:
        rows = db.query(Signal).order_by(Signal.created_at.desc()).limit(limit).all()
        return clean_json([signal_summary(r) for r in rows])
    except Exception as exc:
        fail(exc)


@router.get("/portfolio")
def get_portfolio():
    if not LAST_BACKTEST:
        return {
            "cash": settings.starting_capital,
            "btc_position": 0,
            "equity": settings.starting_capital,
            "exposure": 0,
        }

    latest = LAST_BACKTEST["equity_curve"][-1]
    exposure = 1 if latest["btc_position"] > 0 else 0

    return clean_json(
        {
            "cash": latest["cash"],
            "btc_position": latest["btc_position"],
            "equity": latest["equity"],
            "exposure": exposure,
        }
    )


@router.get("/trades")
def get_trades():
    return clean_json(LAST_BACKTEST.get("trades", []))


@router.get("/metrics")
def get_metrics():
    return clean_json(LAST_BACKTEST.get("metrics", {}))