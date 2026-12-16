"""
Pre-Trade Risk Controls & RBAC Permission Gate for Scubertech AI Platform.
"""

from typing import Any

from common_services.database import get_client_account, log_audit


def evaluate_trade_risk(
    account_id: str,
    estimated_risk_inr: float,
    estimated_margin_inr: float,
    requested_lots: int = 1,
    india_vix: float = 15.0,
) -> dict[str, Any]:
    """
    Deterministic pre-trade risk check enforced by the Risk Management Agent.
    Returns hard approval/veto verdict, max allowed lots, and violated rules.
    """
    acct = get_client_account(account_id)
    if acct is None:
        return {
            "approved": False,
            "account_id": account_id,
            "risk_score": 100,
            "max_allowed_lots": 0,
            "violations": [f"Unknown client account '{account_id}'."],
            "summary": "VETOED: Client account does not exist.",
        }

    capital = float(acct["capital_inr"])
    max_risk_pct = float(acct["max_risk_per_trade_pct"])
    max_lots_cap = int(acct["max_lots"])
    role = str(acct["role"]).lower()

    max_risk_inr = capital * (max_risk_pct / 100.0)
    violations: list[str] = []

    if role not in ("trader", "admin"):
        violations.append(
            f"Account role '{role}' lacks execution permission ('trader' role required)."
        )

    if requested_lots > max_lots_cap:
        violations.append(
            f"Requested {requested_lots} lot(s) exceeds account cap of {max_lots_cap} lot(s)."
        )

    if estimated_risk_inr > max_risk_inr:
        violations.append(
            f"Trade max loss ₹{estimated_risk_inr:,.0f} exceeds {max_risk_pct:.1f}% risk limit (₹{max_risk_inr:,.0f})."
        )

    if estimated_margin_inr > capital * 0.70:
        violations.append(
            f"Margin ₹{estimated_margin_inr:,.0f} exceeds 70% capital utilization ceiling (₹{capital * 0.70:,.0f})."
        )

    # Volatility regime throttle
    vix_factor = 0.5 if india_vix > 22.0 else (0.75 if india_vix > 18.0 else 1.0)
    if india_vix > 24.0:
        violations.append(f"India VIX {india_vix:.1f} > 24.0 triggers high-volatility exposure freeze.")

    if estimated_risk_inr > 0:
        lots_by_risk = int((max_risk_inr * vix_factor) // (estimated_risk_inr / max(requested_lots, 1)))
    else:
        lots_by_risk = max_lots_cap
    max_allowed_lots = max(0, min(max_lots_cap, lots_by_risk))

    risk_pct_of_cap = (estimated_risk_inr / max(capital, 1.0)) * 100.0
    risk_score = int(min(100, max(10, risk_pct_of_cap * 18 + (india_vix - 12.0) * 2)))
    approved = len(violations) == 0 and max_allowed_lots >= 1

    summary = (
        f"APPROVED (Risk Score {risk_score}/100, Max Allowed Lots: {max_allowed_lots})"
        if approved
        else "VETOED: " + "; ".join(violations)
    )
    log_audit(
        account_id,
        "Risk Controls Engine",
        "PRE_TRADE_RISK_CHECK",
        {"approved": approved, "risk_score": risk_score, "violations": violations},
    )
    return {
        "approved": approved,
        "account_id": account_id,
        "client_name": acct["client_name"],
        "role": acct["role"],
        "capital_inr": capital,
        "max_risk_inr": round(max_risk_inr, 2),
        "estimated_risk_inr": round(estimated_risk_inr, 2),
        "estimated_margin_inr": round(estimated_margin_inr, 2),
        "risk_score": risk_score,
        "max_allowed_lots": max_allowed_lots,
        "violations": violations,
        "summary": summary,
    }
