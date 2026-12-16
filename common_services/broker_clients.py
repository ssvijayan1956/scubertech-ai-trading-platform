"""
Broker Integration Adapters (Paper Ledger, DhanHQ v2, OpenAlgo) & Notifications.
"""

import uuid
from typing import Any

import requests

from common_services.config import resolve_secret
from common_services.database import get_order, log_audit, update_order_status


def broker_connection_status() -> dict[str, bool]:
    return {
        "paper_ledger": True,
        "dhanhq_configured": bool(resolve_secret("DHAN_CLIENT_ID") and resolve_secret("DHAN_ACCESS_TOKEN")),
        "openalgo_configured": bool(resolve_secret("OPENALGO_HOST") and resolve_secret("OPENALGO_API_KEY")),
        "nse_mcp_configured": bool(resolve_secret("NSE_MCP_URL")),
    }


def dispatch_order_after_human_approval(order_id: str) -> dict[str, Any]:
    """
    Execute a staged order ONLY after Human-in-the-Loop approval.
    Routes to Paper Ledger, DhanHQ v2 API, or OpenAlgo API depending on broker_target.
    """
    order = get_order(order_id)
    if order is None:
        raise ValueError(f"Order '{order_id}' not found.")
    if not order["risk_approved"]:
        raise ValueError(f"Order '{order_id}' was vetoed by Risk Controls and cannot execute.")
    if order["status"] not in ("PENDING_HUMAN_APPROVAL",):
        raise ValueError(f"Order '{order_id}' is in status '{order['status']}', not pending approval.")

    target = str(order["broker_target"]).upper()
    account_id = order["account_id"]

    if "DHAN" in target and "PAPER" not in target:
        client_id = resolve_secret("DHAN_CLIENT_ID")
        token = resolve_secret("DHAN_ACCESS_TOKEN")
        if not (client_id and token):
            raise ValueError("DHAN_CLIENT_ID / DHAN_ACCESS_TOKEN not configured for live DhanHQ order.")
        payload = {
            "dhanClientId": client_id,
            "transactionType": order["side"],
            "exchangeSegment": "NSE_FNO" if "OPT" in order["instrument_type"] else "NSE_EQ",
            "productType": "MARGIN",
            "orderType": order["order_type"],
            "validity": "DAY",
            "tradingSymbol": order["symbol"],
            "quantity": int(order["quantity"]),
            "price": float(order["limit_price"]) if order["order_type"] == "LIMIT" else 0.0,
        }
        resp = requests.post(
            "https://api.dhan.co/v2/orders",
            headers={"access-token": token, "Content-Type": "application/json"},
            json=payload,
            timeout=6,
        )
        if not resp.ok:
            raise RuntimeError(f"DhanHQ error {resp.status_code}: {resp.text}")
        data = resp.json()
        ref = str(data.get("orderId", f"DHAN-{uuid.uuid4().hex[:6].upper()}"))
        updated = update_order_status(order_id, "EXECUTED_DHANHQ", ref)
        log_audit(account_id, "Human + Broker", "EXECUTE_DHANHQ", {"order_id": order_id, "ref": ref})
        return updated  # type: ignore[return-value]

    if "OPENALGO" in target and "PAPER" not in target:
        host = resolve_secret("OPENALGO_HOST").rstrip("/")
        api_key = resolve_secret("OPENALGO_API_KEY")
        if not (host and api_key):
            raise ValueError("OPENALGO_HOST / OPENALGO_API_KEY not configured for live OpenAlgo order.")
        payload = {
            "apikey": api_key,
            "strategy": order["strategy_name"],
            "symbol": order["symbol"],
            "action": order["side"],
            "exchange": "NFO" if "OPT" in order["instrument_type"] else "NSE",
            "pricetype": order["order_type"],
            "product": "NRML" if "OPT" in order["instrument_type"] else "CNC",
            "quantity": str(order["quantity"]),
            "price": str(order["limit_price"]),
        }
        resp = requests.post(f"{host}/api/v1/placeorder", json=payload, timeout=6)
        if not resp.ok:
            raise RuntimeError(f"OpenAlgo error {resp.status_code}: {resp.text}")
        data = resp.json()
        ref = str(data.get("orderid", f"OA-{uuid.uuid4().hex[:6].upper()}"))
        updated = update_order_status(order_id, "EXECUTED_OPENALGO", ref)
        log_audit(account_id, "Human + Broker", "EXECUTE_OPENALGO", {"order_id": order_id, "ref": ref})
        return updated  # type: ignore[return-value]

    # Default safe Paper Execution
    ref = f"PAPER-{uuid.uuid4().hex[:8].upper()}"
    updated = update_order_status(order_id, "EXECUTED_PAPER", ref)
    log_audit(account_id, "Human + Paper Broker", "EXECUTE_PAPER", {"order_id": order_id, "ref": ref})
    return updated  # type: ignore[return-value]


def cancel_staged_order(order_id: str) -> dict[str, Any]:
    order = get_order(order_id)
    if order is None:
        raise ValueError(f"Order '{order_id}' not found.")
    updated = update_order_status(order_id, "CANCELLED_BY_HUMAN", "-")
    log_audit(order["account_id"], "Human Trader", "CANCEL_ORDER", {"order_id": order_id})
    return updated  # type: ignore[return-value]
