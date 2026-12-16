"""End-to-end structural & Common Services tests for Scubertech AI Platform."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agents.orchestrator import build_platform_graph
from agents.tools import (
    BACKTEST_TOOLS,
    EXECUTION_TOOLS,
    MARKET_INTEL_TOOLS,
    OPTIONS_TOOLS,
    RISK_TOOLS,
    SCANNER_TOOLS,
    get_tool_audit,
    init_tool_audit,
)
from api.main import app
from common_services.broker_clients import cancel_staged_order, dispatch_order_after_human_approval
from common_services.cache import cache_get, cache_set
from common_services.database import init_db, list_audit_logs, list_client_accounts, stage_order
from common_services.market_data import fetch_option_chain
from common_services.risk_controls import evaluate_trade_risk
from common_services.strategy_engine import build_options_strategy, run_backtest, scan_universe


def test_common_services():
    init_db()
    accts = list_client_accounts()
    assert len(accts) >= 3

    cache_set("test:key", {"ok": True}, ttl_seconds=30)
    assert cache_get("test:key") == {"ok": True}

    oc = fetch_option_chain("NIFTY", days_to_expiry=7)
    assert oc["spot_price"] > 0 and len(oc["chain"]) == 11

    strat = build_options_strategy("NIFTY", "Neutral / Range-Bound", 7)
    assert len(strat["legs"]) == 4

    scan = scan_universe(["RELIANCE.NS", "TCS.NS"])
    assert len(scan) == 2

    bt = run_backtest("RELIANCE.NS", strategy="EMA Crossover (20/50)", period="6mo")
    assert "sharpe_ratio" in bt and len(bt["equity_curve"]) > 10


def test_risk_and_hitl_order_flow():
    # Trader account within risk limit -> approved
    ok_risk = evaluate_trade_risk("CL-ALPHA-01", estimated_risk_inr=20_000.0, estimated_margin_inr=120_000.0, requested_lots=1)
    assert ok_risk["approved"] is True

    # Analyst account -> vetoed by RBAC
    bad_role = evaluate_trade_risk("CL-HNI-02", estimated_risk_inr=10_000.0, estimated_margin_inr=80_000.0, requested_lots=1)
    assert bad_role["approved"] is False

    # Excess lots -> vetoed
    too_many = evaluate_trade_risk("CL-ALPHA-01", estimated_risk_inr=20_000.0, estimated_margin_inr=120_000.0, requested_lots=25)
    assert too_many["approved"] is False

    # Stage & HITL Paper execution
    staged = stage_order(
        account_id="CL-ALPHA-01",
        symbol="NIFTY",
        instrument_type="OPTIDX",
        side="SELL",
        quantity=75,
        order_type="LIMIT",
        limit_price=125.0,
        strategy_name="Iron Condor",
        broker_target="PAPER",
        risk_approved=True,
        risk_notes="Test approval",
    )
    assert staged["status"] == "PENDING_HUMAN_APPROVAL"
    executed = dispatch_order_after_human_approval(staged["order_id"])
    assert executed["status"] == "EXECUTED_PAPER"

    # Cancel flow
    staged2 = stage_order(
        account_id="CL-ALPHA-01",
        symbol="RELIANCE.NS",
        instrument_type="EQ",
        side="BUY",
        quantity=10,
        order_type="LIMIT",
        limit_price=1290.0,
        strategy_name="Momentum",
        broker_target="PAPER",
        risk_approved=True,
        risk_notes="Cancel test",
    )
    cancelled = cancel_staged_order(staged2["order_id"])
    assert cancelled["status"] == "CANCELLED_BY_HUMAN"
    assert len(list_audit_logs("CL-ALPHA-01")) > 0


def test_graph_and_fastapi():
    init_tool_audit()
    assert len(MARKET_INTEL_TOOLS) == 2
    assert len(SCANNER_TOOLS) == 2
    assert len(OPTIONS_TOOLS) == 2
    assert len(BACKTEST_TOOLS) == 1
    assert len(RISK_TOOLS) == 2
    assert len(EXECUTION_TOOLS) == 1
    assert get_tool_audit() == []

    g = build_platform_graph(provider="groq", groq_api_key="gsk_test_topology")
    nodes = set(g.get_graph().nodes.keys())
    expected = {
        "orchestrator",
        "market_intel_agent",
        "stock_scanner_agent",
        "options_strategy_agent",
        "backtesting_agent",
        "risk_management_agent",
        "execution_agent",
        "final_brief",
    }
    assert expected.issubset(nodes), f"Missing nodes: {expected - nodes}"

    routes = {r.path for r in app.routes}
    assert "/health" in routes and "/orchestrate" in routes and "/backtest" in routes


if __name__ == "__main__":
    test_common_services()
    test_risk_and_hitl_order_flow()
    test_graph_and_fastapi()
    print("[OK] All Scubertech AI Platform tests passed!")
