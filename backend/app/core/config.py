from pydantic import BaseModel
from pydantic_settings import BaseSettings
import os


class Settings(BaseSettings):
    database_url: str = os.getenv(
        "DATABASE_URL",
        "postgresql+psycopg2://quantflow:quantflow@localhost:5432/quantflow",
    )
    app_env: str = os.getenv("APP_ENV", "development")
    starting_capital: float = float(os.getenv("STARTING_CAPITAL", "10000"))
    trading_fee: float = float(os.getenv("TRADING_FEE", "0.001"))
    slippage: float = float(os.getenv("SLIPPAGE", "0.001"))
    max_position_size: float = float(os.getenv("MAX_POSITION_SIZE", "0.20"))
    max_portfolio_exposure: float = float(os.getenv("MAX_PORTFOLIO_EXPOSURE", "0.80"))
    stop_loss: float = float(os.getenv("STOP_LOSS", "0.03"))
    take_profit: float = float(os.getenv("TAKE_PROFIT", "0.06"))
    max_drawdown_cutoff: float = float(os.getenv("MAX_DRAWDOWN_CUTOFF", "0.20"))
    cooldown_candles: int = int(os.getenv("COOLDOWN_CANDLES", "2"))
    risk_per_trade: float = float(os.getenv("RISK_PER_TRADE", "0.01"))
    max_daily_loss: float = float(os.getenv("MAX_DAILY_LOSS", "0.03"))
    max_weekly_loss: float = float(os.getenv("MAX_WEEKLY_LOSS", "0.07"))
    max_open_positions: int = int(os.getenv("MAX_OPEN_POSITIONS", "1"))


settings = Settings()
