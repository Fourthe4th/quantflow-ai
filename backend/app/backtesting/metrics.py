import numpy as np
import pandas as pd


def max_drawdown(equity: pd.Series) -> float:
    peak = equity.cummax()
    dd = equity / peak - 1
    return abs(float(dd.min()))


def calculate_metrics(equity_curve: pd.DataFrame, trades: list[dict], starting_capital: float, benchmark_return: float, fees_paid: float) -> dict:
    equity = equity_curve["equity"]
    returns = equity.pct_change().replace([np.inf, -np.inf], np.nan).dropna()

    total_return = float(equity.iloc[-1] / starting_capital - 1)
    periods = max(len(equity), 1)
    annualized_return = float((1 + total_return) ** (365 / periods) - 1) if total_return > -1 else -1

    sharpe = float((returns.mean() / returns.std()) * np.sqrt(365)) if returns.std() and returns.std() > 0 else 0.0
    downside = returns[returns < 0]
    sortino = float((returns.mean() / downside.std()) * np.sqrt(365)) if len(downside) > 1 and downside.std() > 0 else 0.0

    closed = [t for t in trades if "pnl" in t]
    wins = [t for t in closed if t["pnl"] > 0]
    losses = [t for t in closed if t["pnl"] <= 0]

    gross_profit = sum(t["pnl"] for t in wins)
    gross_loss = abs(sum(t["pnl"] for t in losses))
    profit_factor = float(gross_profit / gross_loss) if gross_loss > 0 else float("inf") if gross_profit > 0 else 0.0

    exposure_time = float(equity_curve["in_position"].mean()) if "in_position" in equity_curve else 0.0

    return {
        "total_return": total_return,
        "annualized_return": annualized_return,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "max_drawdown": max_drawdown(equity),
        "win_rate": len(wins) / len(closed) if closed else 0.0,
        "profit_factor": profit_factor,
        "average_win": float(np.mean([t["pnl"] for t in wins])) if wins else 0.0,
        "average_loss": float(np.mean([t["pnl"] for t in losses])) if losses else 0.0,
        "number_of_trades": len(closed),
        "fees_paid": fees_paid,
        "exposure_time": exposure_time,
        "benchmark_return": benchmark_return,
    }
