# Scubertech AI Platform

Multi-agent Indian Equities & F&O Trading, Backtesting, and Risk Management Platform built on shared **Common Services**.

## Architecture

- **User Interface:** `streamlit_app.py` (Streamlit Cloud Dashboard, Client Accounts, HITL Order Book) + `api/main.py` (FastAPI backend ready for React)
- **AI Agent Orchestrator (`agents/orchestrator.py`):**
  1. `market_intel_agent` — NIFTY / BANKNIFTY / INDIAVIX regime + optional NSE MCP bridge
  2. `stock_scanner_agent` — NSE momentum & breakout scanner (EMA, RSI, ATR)
  3. `options_strategy_agent` — Live-spot option chain, Black-Scholes Greeks & defined-risk spreads
  4. `backtesting_agent` — Custom Pandas/NumPy strategy engine (CAGR, Sharpe, Sortino, Max Drawdown)
  5. `risk_management_agent` — Hard pre-trade & RBAC governance gate
  6. `execution_agent` — Stages risk-approved tickets for Human-in-the-Loop confirmation (`PAPER`, `DHANHQ`, `OPENALGO`)
- **Common Services (`common_services/`):**
  - `database.py` (PostgreSQL via `DATABASE_URL` or zero-setup SQLite fallback)
  - `cache.py` (Redis via `REDIS_URL` or in-memory TTL cache fallback)
  - `market_data.py`, `strategy_engine.py`, `risk_controls.py`, `broker_clients.py`

## Run Locally

```bash
uv sync
uv run streamlit run streamlit_app.py
```

## Deploy to Streamlit Cloud

1. Push this repo to GitHub (`main` branch, entry file `streamlit_app.py`).
2. In Streamlit Community Cloud → **Advanced settings → Secrets**, paste `GROQ_API_KEY` (and optionally `DEEPSEEK_API_KEY`, `DATABASE_URL`, `REDIS_URL`, `DHAN_CLIENT_ID`, `DHAN_ACCESS_TOKEN`, `OPENALGO_HOST`, `OPENALGO_API_KEY`, `NSE_MCP_URL`).
