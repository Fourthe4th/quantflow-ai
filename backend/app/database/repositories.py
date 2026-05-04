from typing import Any

from sqlalchemy.orm import Session

from app.database.models import BacktestRun, Trade, Signal, ModelTrainingRun


def safe_metric(metrics: dict[str, Any], key: str, default=0.0):
    value = metrics.get(key, default)
    try:
        if value is None:
            return default
        return float(value)
    except Exception:
        return default


def save_backtest_run(
    db: Session,
    *,
    strategy: str,
    timeframe: str,
    result: dict,
    settings,
    asset: str = "BTC-USD",
    data_source: str = "coinbase",
) -> BacktestRun:
    metrics = result.get("metrics", {}) or {}
    trades = result.get("trades", []) or []
    equity_curve = result.get("equity_curve", []) or []

    run = BacktestRun(
        strategy=strategy,
        timeframe=timeframe,
        asset=asset,
        data_source=data_source,
        starting_capital=float(settings.starting_capital),
        fee=float(settings.trading_fee),
        slippage=float(settings.slippage),
        stop_loss=float(settings.stop_loss),
        take_profit=float(settings.take_profit) if settings.take_profit is not None else None,
        max_drawdown_cutoff=float(settings.max_drawdown_cutoff),
        max_position_size=float(settings.max_position_size),
        total_return=safe_metric(metrics, "total_return"),
        annualized_return=safe_metric(metrics, "annualized_return"),
        sharpe_ratio=safe_metric(metrics, "sharpe_ratio"),
        sortino_ratio=safe_metric(metrics, "sortino_ratio"),
        max_drawdown=safe_metric(metrics, "max_drawdown"),
        win_rate=safe_metric(metrics, "win_rate"),
        profit_factor=safe_metric(metrics, "profit_factor"),
        number_of_trades=int(metrics.get("number_of_trades", 0) or 0),
        fees_paid=safe_metric(metrics, "fees_paid"),
        exposure_time=safe_metric(metrics, "exposure_time"),
        benchmark_return=safe_metric(metrics, "benchmark_return"),
        metrics_json=metrics,
        equity_curve_json=equity_curve,
    )

    db.add(run)
    db.flush()

    for t in trades:
        trade = Trade(
            backtest_run_id=run.id,
            strategy=strategy,
            timeframe=timeframe,
            asset=asset,
            entry_timestamp=str(t.get("entry_timestamp", "")),
            exit_timestamp=str(t.get("exit_timestamp")) if t.get("exit_timestamp") else None,
            entry_price=float(t.get("entry_price", 0) or 0),
            exit_price=float(t.get("exit_price", 0) or 0) if t.get("exit_price") is not None else None,
            quantity=float(t.get("quantity", 0) or 0),
            position_value=float(t.get("position_value", 0) or 0),
            entry_fee=float(t.get("entry_fee", 0) or 0),
            pnl=float(t.get("pnl", 0) or 0) if t.get("pnl") is not None else None,
            return_pct=float(t.get("return_pct", 0) or 0) if t.get("return_pct") is not None else None,
            exit_reason=t.get("exit_reason"),
            raw_json=t,
        )
        db.add(trade)

    db.commit()
    db.refresh(run)
    return run


def backtest_run_summary(run: BacktestRun) -> dict:
    return {
        "id": run.id,
        "strategy": run.strategy,
        "timeframe": run.timeframe,
        "asset": run.asset,
        "data_source": run.data_source,
        "total_return": run.total_return,
        "annualized_return": run.annualized_return,
        "sharpe_ratio": run.sharpe_ratio,
        "sortino_ratio": run.sortino_ratio,
        "max_drawdown": run.max_drawdown,
        "win_rate": run.win_rate,
        "profit_factor": run.profit_factor,
        "number_of_trades": run.number_of_trades,
        "fees_paid": run.fees_paid,
        "exposure_time": run.exposure_time,
        "benchmark_return": run.benchmark_return,
        "created_at": run.created_at.isoformat() if run.created_at else None,
    }


def backtest_run_detail(run: BacktestRun) -> dict:
    return {
        **backtest_run_summary(run),
        "metrics": run.metrics_json or {},
        "equity_curve": run.equity_curve_json or [],
        "trades": [
            {
                "id": t.id,
                "entry_timestamp": t.entry_timestamp,
                "exit_timestamp": t.exit_timestamp,
                "entry_price": t.entry_price,
                "exit_price": t.exit_price,
                "quantity": t.quantity,
                "position_value": t.position_value,
                "entry_fee": t.entry_fee,
                "pnl": t.pnl,
                "return_pct": t.return_pct,
                "exit_reason": t.exit_reason,
            }
            for t in run.trades
        ],
    }


def save_signal(
    db: Session,
    *,
    signal_payload: dict,
    timeframe: str,
    asset: str = "BTC-USD",
) -> Signal:
    row = Signal(
        model_name=signal_payload.get("model", "unknown"),
        timeframe=timeframe,
        asset=asset,
        signal=int(signal_payload.get("signal", 0)),
        confidence=float(signal_payload.get("confidence", 0) or 0),
        close=float(signal_payload.get("close", 0) or 0),
        signal_timestamp=str(signal_payload.get("timestamp", "")),
        reason_json=signal_payload.get("reason_features", {}),
        raw_json=signal_payload,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def signal_summary(row: Signal) -> dict:
    return {
        "id": row.id,
        "model": row.model_name,
        "timeframe": row.timeframe,
        "asset": row.asset,
        "signal": row.signal,
        "confidence": row.confidence,
        "close": row.close,
        "timestamp": row.signal_timestamp,
        "reason_features": row.reason_json or {},
        "created_at": row.created_at.isoformat() if row.created_at else None,
    }


def save_model_training_run(
    db: Session,
    *,
    timeframe: str,
    report: dict,
    asset: str = "BTC-USD",
) -> ModelTrainingRun:
    row = ModelTrainingRun(
        timeframe=timeframe,
        asset=asset,
        report_json=report,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row