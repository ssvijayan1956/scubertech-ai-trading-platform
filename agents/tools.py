"""
Scoped LangChain tools for each of the 6 specialized Scubertech AI Platform agents.
"""

import contextvars
import json
import threading
from typing import Any

from langchain_core.tools import tool

from common_services.database import get_client_account, stage_order
from common_services.market_data import (
    LOT_SIZES,
    fetch_ohlcv,
    fetch_option_chain,
    query_nse_mcp_snapshot,
)
from common_services.risk_controls import evaluate_trade_risk
from common_services.strategy_engine import (
    build_options_strategy,
    compute_indicators,
    run_backtest,
    scan_universe,
)

_AUDIT_LOCK = threading.Lock()
_AUDIT_VAR: contextvars.ContextVar[list[dict[str, Any]] | None] = contextvars.ContextVar(
    "scubertech_platform_tool_audit", default=None
)


def init_tool_audit() -> list[dict[str, Any]]:
    log: list[dict[str, Any]] = []
    _AUDIT_VAR.set(log)
    return log


def get_tool_audit() -> list[dict[str, Any]]:
    log = _AUDIT_VAR.get()
    if log is None:
        return []
    with _AUDIT_LOCK:
        return list(log)


def _record(agent_name: str, tool_name: str, tool_input: str, output: str) -> str:
    log = _AUDIT_VAR.get()
    if log is not None:
        with _AUDIT_LOCK:
            log.append(
                {
                    "agent": agent_name,
                    "tool": tool_name,
                    "input": tool_input,
                    "output": output[:1200],
                }
            )
    return output


# =============================================================================
# 1. MARKET INTELLIGENCE AGENT TOOLS
# =============================================================================
@tool
def get_index_regime_tool(index_name: str = "NIFTY") -> str:
    """Fetch NIFTY / BANKNIFTY / INDIAVIX regime, EMA trend, RSI, and realized volatility."""
    snapshots = {}
    for idx in ("NIFTY", "BANKNIFTY", "INDIAVIX"):
        df, src = fetch_ohlcv(idx, period="6mo")
        ind = compute_indicators(df)
        last = ind.iloc[-1]
        prev = ind.iloc[-2]
        price = float(last["Close"])
        chg = ((price / float(prev["Close"])) - 1.0) * 100.0
        ema20 = float(last["EMA20"])
        ema50 = float(last["EMA50"])
        regime = "Bullish" if price > ema20 > ema50 else ("Bearish" if price < ema20 < ema50 else "Range-Bound")
        snapshots[idx] = {
            "ltp": round(price, 2),
            "chg_1d_pct": round(chg, 2),
            "ema20": round(ema20, 2),
            "ema50": round(ema50, 2),
            "rsi14": round(float(last["RSI14"]), 1),
            "regime": regime,
            "source": src,
        }
    return _record("market_intel_agent", "get_index_regime_tool", index_name, json.dumps(snapshots, indent=2))


@tool
def check_nse_mcp_quote_tool(symbol: str = "NIFTY") -> str:
    """Check optional NSE MCP server quote if configured, or summarize latest NSE benchmark feed."""
    mcp_res = query_nse_mcp_snapshot(symbol)
    if mcp_res is not None:
        return _record("market_intel_agent", "check_nse_mcp_quote_tool", symbol, json.dumps(mcp_res, indent=2))
    df, src = fetch_ohlcv(symbol, period="3mo")
    ret_5d = ((float(df["Close"].iloc[-1]) / float(df["Close"].iloc[-6])) - 1.0) * 100.0
    payload = {
        "symbol": symbol,
        "nse_mcp_active": False,
        "fallback_source": src,
        "latest_close": round(float(df["Close"].iloc[-1]), 2),
        "return_5d_pct": round(ret_5d, 2),
    }
    return _record("market_intel_agent", "check_nse_mcp_quote_tool", symbol, json.dumps(payload, indent=2))


# =============================================================================
# 2. STOCK SCANNER AGENT TOOLS
# =============================================================================
@tool
def scan_nse_momentum_tool(top_n: int = 5) -> str:
    """Scan NSE large-cap universe and return top technical momentum & breakout setups."""
    rows = scan_universe()[: max(1, min(int(top_n), 10))]
    return _record("stock_scanner_agent", "scan_nse_momentum_tool", f"top_n={top_n}", json.dumps(rows, indent=2))


@tool
def get_stock_technicals_tool(symbol: str) -> str:
    """Compute EMA20, EMA50, RSI14, ATR14, and suggested SL/Target for one NSE stock."""
    rows = scan_universe([symbol])
    return _record("stock_scanner_agent", "get_stock_technicals_tool", symbol, json.dumps(rows[0], indent=2))


# =============================================================================
# 3. OPTIONS STRATEGY AGENT TOOLS
# =============================================================================
@tool
def get_option_chain_tool(underlying: str = "NIFTY", days_to_expiry: int = 7) -> str:
    """Fetch option chain with PCR, ATM strike, IV skew, and Black-Scholes Greeks."""
    oc = fetch_option_chain(underlying=underlying, days_to_expiry=days_to_expiry)
    return _record(
        "options_strategy_agent",
        "get_option_chain_tool",
        f"{underlying}, dte={days_to_expiry}",
        json.dumps(oc, indent=2),
    )


@tool
def design_options_structure_tool(
    underlying: str = "NIFTY",
    outlook: str = "Neutral / Range-Bound",
    days_to_expiry: int = 7,
) -> str:
    """Design a defined-risk F&O options strategy (Bull Call Spread, Bear Put Spread, Iron Condor, or Straddle)."""
    strat = build_options_strategy(underlying=underlying, outlook=outlook, days_to_expiry=days_to_expiry)
    return _record(
        "options_strategy_agent",
        "design_options_structure_tool",
        f"{underlying}, outlook={outlook}, dte={days_to_expiry}",
        json.dumps(strat, indent=2),
    )


# =============================================================================
# 4. BACKTESTING AGENT TOOLS
# =============================================================================
@tool
def run_strategy_backtest_tool(
    symbol: str = "RELIANCE.NS",
    strategy: str = "EMA Crossover (20/50)",
    initial_capital: float = 1000000.0,
) -> str:
    """Run Pandas/NumPy backtest and return CAGR, Sharpe, Sortino, Max Drawdown %, Win Rate, and Profit Factor."""
    res = run_backtest(symbol=symbol, strategy=strategy, initial_capital=initial_capital, period="1y")
    summary = {k: v for k, v in res.items() if k != "equity_curve"}
    return _record(
        "backtesting_agent",
        "run_strategy_backtest_tool",
        f"{symbol}, {strategy}",
        json.dumps(summary, indent=2),
    )


# =============================================================================
# 5. RISK MANAGEMENT AGENT TOOLS
# =============================================================================
@tool
def get_client_risk_profile_tool(account_id: str) -> str:
    """Retrieve client account capital, RBAC role, max risk per trade %, and max lots cap."""
    acct = get_client_account(account_id)
    payload = acct if acct is not None else {"error": f"Account {account_id} not found"}
    return _record("risk_management_agent", "get_client_risk_profile_tool", account_id, json.dumps(payload, indent=2))


@tool
def evaluate_trade_risk_tool(
    account_id: str,
    estimated_risk_inr: float,
    estimated_margin_inr: float,
    requested_lots: int = 1,
    india_vix: float = 14.5,
) -> str:
    """Run deterministic pre-trade risk & RBAC permission evaluation for a proposed trade."""
    verdict = evaluate_trade_risk(
        account_id=account_id,
        estimated_risk_inr=estimated_risk_inr,
        estimated_margin_inr=estimated_margin_inr,
        requested_lots=requested_lots,
        india_vix=india_vix,
    )
    return _record(
        "risk_management_agent",
        "evaluate_trade_risk_tool",
        f"acct={account_id}, risk={estimated_risk_inr}, margin={estimated_margin_inr}, lots={requested_lots}",
        json.dumps(verdict, indent=2),
    )


# =============================================================================
# 6. EXECUTION AGENT TOOLS
# =============================================================================
@tool
def stage_broker_order_tool(
    account_id: str,
    symbol: str,
    instrument_type: str,
    side: str,
    lots: int,
    order_type: str,
    limit_price: float,
    strategy_name: str,
    risk_approved: bool,
    risk_notes: str,
) -> str:
    """Stage a risk-checked order ticket into the platform Order Book for Human-in-the-Loop confirmation."""
    acct = get_client_account(account_id) or {}
    broker_target = str(acct.get("broker_mode", "PAPER"))
    lot_sz = LOT_SIZES.get(symbol.upper(), LOT_SIZES.get(f"{symbol.upper()}.NS", 1))
    qty = max(1, int(lots)) * (lot_sz if "OPT" in instrument_type.upper() else 1)
    order = stage_order(
        account_id=account_id,
        symbol=symbol,
        instrument_type=instrument_type,
        side=side,
        quantity=qty,
        order_type=order_type,
        limit_price=limit_price,
        strategy_name=strategy_name,
        broker_target=broker_target,
        risk_approved=risk_approved,
        risk_notes=risk_notes,
    )
    return _record(
        "execution_agent",
        "stage_broker_order_tool",
        f"{account_id} {side} {symbol} x{qty}",
        json.dumps(order, indent=2),
    )


MARKET_INTEL_TOOLS = [get_index_regime_tool, check_nse_mcp_quote_tool]
SCANNER_TOOLS = [scan_nse_momentum_tool, get_stock_technicals_tool]
OPTIONS_TOOLS = [get_option_chain_tool, design_options_structure_tool]
BACKTEST_TOOLS = [run_strategy_backtest_tool]
RISK_TOOLS = [get_client_risk_profile_tool, evaluate_trade_risk_tool]
EXECUTION_TOOLS = [stage_broker_order_tool]
