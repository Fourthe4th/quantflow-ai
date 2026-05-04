import math
import pandas as pd
from app.backtesting.metrics import calculate_metrics
from app.risk.engine import RiskEngine, RiskConfig


def safe_number(value, default=0.0):
    try:
        value = float(value)
        if math.isnan(value) or math.isinf(value):
            return default
        return value
    except Exception:
        return default


def run_backtest(
    df: pd.DataFrame,
    signal_col: str = "signal",
    starting_capital: float = 10_000,
    fee: float = 0.001,
    slippage: float = 0.001,
    stop_loss: float = 0.03,
    take_profit: float | None = 0.06,
    max_drawdown_cutoff: float = 0.20,
    cooldown_candles: int = 2,
    max_position_size: float = 0.20,
) -> dict:
    data = df.copy().sort_values("timestamp").reset_index(drop=True)

    if data.empty:
        raise ValueError("Backtest data is empty.")

    cash = float(starting_capital)
    position_qty = 0.0
    entry_price = 0.0
    entry_cost_basis = 0.0
    cooldown = 0
    fees_paid = 0.0
    trades = []
    equity_rows = []

    risk = RiskEngine(
        RiskConfig(
            max_position_size=max_position_size,
            max_drawdown_stop=max_drawdown_cutoff,
        )
    )

    peak_equity = float(starting_capital)

    for _, row in data.iterrows():
        price = safe_number(row["close"])
        timestamp = str(row["timestamp"])
        signal = int(row.get(signal_col, 0))

        if price <= 0:
            continue

        market_value = position_qty * price
        equity = cash + market_value
        peak_equity = max(peak_equity, equity)
        drawdown = 1 - equity / peak_equity if peak_equity > 0 else 0.0

        exit_reason = None

        if position_qty > 0:
            if price <= entry_price * (1 - stop_loss):
                exit_reason = "stop_loss"
            elif take_profit is not None and price >= entry_price * (1 + take_profit):
                exit_reason = "take_profit"
            elif signal == 0:
                exit_reason = "signal_exit"
            elif drawdown >= max_drawdown_cutoff:
                exit_reason = "max_drawdown_cutoff"

            if exit_reason:
                exit_price = price * (1 - slippage)
                proceeds = position_qty * exit_price
                exit_fee = proceeds * fee
                net_proceeds = proceeds - exit_fee
                cash += net_proceeds
                fees_paid += exit_fee

                pnl = net_proceeds - entry_cost_basis

                if trades:
                    trades[-1].update(
                        {
                            "exit_timestamp": timestamp,
                            "exit_price": safe_number(exit_price),
                            "exit_reason": exit_reason,
                            "pnl": safe_number(pnl),
                            "return_pct": safe_number(pnl / entry_cost_basis if entry_cost_basis > 0 else 0),
                        }
                    )

                if pnl < 0:
                    cooldown = int(cooldown_candles)

                position_qty = 0.0
                entry_price = 0.0
                entry_cost_basis = 0.0

        if cooldown > 0:
            cooldown -= 1

        if position_qty == 0 and signal == 1 and cooldown == 0:
            current_equity = cash
            current_drawdown = 1 - current_equity / peak_equity if peak_equity > 0 else 0.0

            if risk.allow_new_trade(current_drawdown, open_positions=0):
                sizing = risk.position_size(current_equity, stop_loss, price)
                position_value = min(
                    safe_number(sizing["position_value"]),
                    current_equity * max_position_size,
                )

                entry_price = price * (1 + slippage)
                qty = position_value / entry_price
                entry_fee = position_value * fee
                total_cost = position_value + entry_fee

                if total_cost <= cash and qty > 0:
                    cash -= total_cost
                    fees_paid += entry_fee
                    position_qty = qty
                    entry_cost_basis = total_cost

                    trades.append(
                        {
                            "entry_timestamp": timestamp,
                            "entry_price": safe_number(entry_price),
                            "quantity": safe_number(qty),
                            "position_value": safe_number(position_value),
                            "entry_fee": safe_number(entry_fee),
                            "cash_after_entry": safe_number(cash),
                        }
                    )

        market_value = position_qty * price
        equity = cash + market_value
        peak_equity = max(peak_equity, equity)

        equity_rows.append(
            {
                "timestamp": timestamp,
                "equity": safe_number(equity),
                "cash": safe_number(cash),
                "btc_position": safe_number(position_qty),
                "in_position": 1 if position_qty > 0 else 0,
                "drawdown": safe_number(1 - equity / peak_equity if peak_equity > 0 else 0),
            }
        )

    if not equity_rows:
        raise ValueError("Backtest produced no equity rows.")

    equity_curve = pd.DataFrame(equity_rows)
    benchmark_return = safe_number(data["close"].iloc[-1] / data["close"].iloc[0] - 1)

    metrics = calculate_metrics(
        equity_curve=equity_curve,
        trades=trades,
        starting_capital=starting_capital,
        benchmark_return=benchmark_return,
        fees_paid=fees_paid,
    )

    return {
        "metrics": metrics,
        "trades": trades,
        "equity_curve": equity_curve.to_dict(orient="records"),
    }