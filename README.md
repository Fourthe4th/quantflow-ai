# QuantFlow AI — BTC Trading Research & Automation Platform

QuantFlow AI is a full-stack BTC trading research platform built for software engineering, data engineering, AI/ML, cloud, and fintech portfolio value.

## Stack

- Backend: Python, FastAPI, Pandas, NumPy, Scikit-learn, XGBoost, SQLAlchemy
- Database: PostgreSQL
- Frontend: React, Tailwind, Recharts
- Infrastructure: Docker, Docker Compose, GitHub Actions
- Market Data: Yahoo Finance BTC-USD v1, with extension points for Coinbase, CoinGecko, Binance
- Monitoring: structured logging, health checks

## Features

- BTC historical data ingestion
- Raw and cleaned OHLCV storage
- Technical feature engineering
- Rule-based strategies
- ML strategy training
- Realistic backtesting with fees, slippage, stop loss, take profit, cooldowns, max drawdown cutoff
- Risk engine with position sizing
- FastAPI endpoints
- React dashboard
- Dockerized local deployment
- CI tests

## Local Start

```bash
docker compose up --build
http://localhost:5173
docker compose exec backend pytest -q
