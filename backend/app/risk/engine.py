from dataclasses import dataclass


@dataclass
class RiskConfig:
    risk_per_trade: float = 0.01
    max_daily_loss: float = 0.03
    max_weekly_loss: float = 0.07
    max_drawdown_stop: float = 0.20
    max_open_positions: int = 1
    max_position_size: float = 0.20
    max_portfolio_exposure: float = 0.80


class RiskEngine:
    def __init__(self, config: RiskConfig | None = None):
        self.config = config or RiskConfig()

    def position_size(self, account_equity: float, stop_loss_distance: float, price: float) -> dict:
        if stop_loss_distance <= 0:
            raise ValueError("stop_loss_distance must be positive")
        if price <= 0:
            raise ValueError("price must be positive")

        risk_dollars = account_equity * self.config.risk_per_trade
        raw_position_value = risk_dollars / stop_loss_distance
        max_position_value = account_equity * self.config.max_position_size
        position_value = min(raw_position_value, max_position_value)
        quantity = position_value / price

        return {
            "risk_dollars": risk_dollars,
            "position_value": position_value,
            "quantity": quantity,
            "max_position_value": max_position_value,
        }

    def allow_new_trade(self, drawdown: float, open_positions: int, daily_loss: float = 0, weekly_loss: float = 0) -> bool:
        if drawdown >= self.config.max_drawdown_stop:
            return False
        if open_positions >= self.config.max_open_positions:
            return False
        if daily_loss >= self.config.max_daily_loss:
            return False
        if weekly_loss >= self.config.max_weekly_loss:
            return False
        return True
