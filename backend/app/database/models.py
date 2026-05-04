from sqlalchemy import Column, Integer, String, Float, DateTime, UniqueConstraint, ForeignKey, JSON
from sqlalchemy.orm import relationship
from datetime import datetime

from app.database.db import Base


class Candle(Base):
    __tablename__ = "candles"

    id = Column(Integer, primary_key=True, index=True)
    asset = Column(String, index=True, nullable=False)
    timeframe = Column(String, index=True, nullable=False)
    source = Column(String, nullable=False)
    timestamp = Column(DateTime, index=True, nullable=False)
    open = Column(Float, nullable=False)
    high = Column(Float, nullable=False)
    low = Column(Float, nullable=False)
    close = Column(Float, nullable=False)
    volume = Column(Float, nullable=False)

    __table_args__ = (
        UniqueConstraint("asset", "timeframe", "timestamp", name="uq_asset_tf_ts"),
    )


class BacktestRun(Base):
    __tablename__ = "backtest_runs"

    id = Column(Integer, primary_key=True, index=True)
    strategy = Column(String, index=True, nullable=False)
    timeframe = Column(String, index=True, nullable=False)
    asset = Column(String, default="BTC-USD", nullable=False)
    data_source = Column(String, default="coinbase", nullable=False)

    starting_capital = Column(Float, nullable=False)
    fee = Column(Float, nullable=False)
    slippage = Column(Float, nullable=False)
    stop_loss = Column(Float, nullable=False)
    take_profit = Column(Float, nullable=True)
    max_drawdown_cutoff = Column(Float, nullable=False)
    max_position_size = Column(Float, nullable=False)

    total_return = Column(Float, default=0.0)
    annualized_return = Column(Float, default=0.0)
    sharpe_ratio = Column(Float, default=0.0)
    sortino_ratio = Column(Float, default=0.0)
    max_drawdown = Column(Float, default=0.0)
    win_rate = Column(Float, default=0.0)
    profit_factor = Column(Float, default=0.0)
    number_of_trades = Column(Integer, default=0)
    fees_paid = Column(Float, default=0.0)
    exposure_time = Column(Float, default=0.0)
    benchmark_return = Column(Float, default=0.0)

    metrics_json = Column(JSON, nullable=True)
    equity_curve_json = Column(JSON, nullable=True)

    created_at = Column(DateTime, default=datetime.utcnow, index=True)

    trades = relationship("Trade", back_populates="backtest_run", cascade="all, delete-orphan")


class Trade(Base):
    __tablename__ = "trades"

    id = Column(Integer, primary_key=True, index=True)
    backtest_run_id = Column(Integer, ForeignKey("backtest_runs.id"), nullable=False, index=True)

    strategy = Column(String, index=True, nullable=False)
    timeframe = Column(String, index=True, nullable=False)
    asset = Column(String, default="BTC-USD", nullable=False)

    entry_timestamp = Column(String, nullable=False)
    exit_timestamp = Column(String, nullable=True)
    entry_price = Column(Float, nullable=False)
    exit_price = Column(Float, nullable=True)
    quantity = Column(Float, nullable=False)
    position_value = Column(Float, nullable=False)
    entry_fee = Column(Float, default=0.0)
    pnl = Column(Float, nullable=True)
    return_pct = Column(Float, nullable=True)
    exit_reason = Column(String, nullable=True)

    raw_json = Column(JSON, nullable=True)

    created_at = Column(DateTime, default=datetime.utcnow, index=True)

    backtest_run = relationship("BacktestRun", back_populates="trades")


class Signal(Base):
    __tablename__ = "signals"

    id = Column(Integer, primary_key=True, index=True)
    model_name = Column(String, index=True, nullable=False)
    timeframe = Column(String, index=True, nullable=False)
    asset = Column(String, default="BTC-USD", nullable=False)

    signal = Column(Integer, nullable=False)
    confidence = Column(Float, nullable=False)
    close = Column(Float, nullable=False)
    signal_timestamp = Column(String, nullable=False)

    reason_json = Column(JSON, nullable=True)
    raw_json = Column(JSON, nullable=True)

    created_at = Column(DateTime, default=datetime.utcnow, index=True)


class ModelTrainingRun(Base):
    __tablename__ = "model_training_runs"

    id = Column(Integer, primary_key=True, index=True)
    timeframe = Column(String, index=True, nullable=False)
    asset = Column(String, default="BTC-USD", nullable=False)

    report_json = Column(JSON, nullable=False)

    created_at = Column(DateTime, default=datetime.utcnow, index=True)