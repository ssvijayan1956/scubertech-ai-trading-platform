"""
FastAPI Backend Service Layer for Scubertech AI Platform.

Exposes Common Services and the 6-Agent LangGraph Orchestrator over REST/JSON
so a React frontend can plug into the same platform alongside Streamlit Cloud.

Run locally:
    uv run uvicorn api.main:app --reload --port 8000
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from agents.orchestrator import build_platform_graph
from common_services.broker_clients import (
    broker_connection_status,
    cancel_staged_order,
    dispatch_order_after_human_approval,
)
from common_services.cache import cache_backend_name
from common_services.database import (
    database_backend_name,
    list_audit_logs,
    list_client_accounts,
    list_orders,
)
from common_services.strategy_engine import run_backtest, scan_universe

app = FastAPI(title="Scubertech AI Platform API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class OrchestrateRequest(BaseModel):
    request: str
    account_id: str = "CL-ALPHA-01"
    stage_order_requested: bool = True
    provider: str = "auto"


class BacktestRequest(BaseModel):
    symbol: str = "RELIANCE.NS"
    strategy: str = "EMA Crossover (20/50)"
    initial_capital: float = 1_000_000.0


@app.get("/health")
def health():
    return {
        "status": "ok",
        "database": database_backend_name(),
        "cache": cache_backend_name(),
        "brokers": broker_connection_status(),
    }


@app.get("/accounts")
def accounts():
    return {"accounts": list_client_accounts()}


@app.get("/market/scan")
def market_scan(top_n: int = 10):
    return {"results": scan_universe()[:top_n]}


@app.post("/backtest")
def backtest(body: BacktestRequest):
    return run_backtest(
        symbol=body.symbol,
        strategy=body.strategy,
        initial_capital=body.initial_capital,
    )


@app.post("/orchestrate")
def orchestrate(body: OrchestrateRequest):
    graph = build_platform_graph(provider=body.provider)  # type: ignore[arg-type]
    return graph.invoke(
        {
            "request": body.request,
            "account_id": body.account_id,
            "stage_order_requested": body.stage_order_requested,
            "workflow_mode": "",
            "target_symbol": "",
            "plan_rationale": "",
            "tasks": [],
            "agent_reports": [],
            "risk_verdict": {},
            "staged_order": {},
            "final_brief": "",
            "timings": [],
            "trace": [],
        }
    )


@app.get("/orders")
def orders(account_id: str | None = None):
    return {"orders": list_orders(account_id=account_id)}


@app.post("/orders/{order_id}/execute")
def execute_order(order_id: str):
    try:
        return {"order": dispatch_order_after_human_approval(order_id)}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/orders/{order_id}/cancel")
def cancel_order(order_id: str):
    try:
        return {"order": cancel_staged_order(order_id)}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/audit-logs")
def audit_logs(account_id: str | None = None):
    return {"logs": list_audit_logs(account_id=account_id)}
