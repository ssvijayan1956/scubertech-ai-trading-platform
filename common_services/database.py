"""
Persistence layer for Scubertech AI Platform Common Services.

Supports PostgreSQL (`DATABASE_URL` via psycopg) when configured, with automatic
zero-setup SQLite fallback so Streamlit Cloud runs cleanly out of the box.

Tables:
  - client_accounts : Client capitals, RBAC roles, risk limits, broker mode
  - orders          : Staged / Paper / Live order book with Risk verdict & HITL status
  - positions       : Client open holdings & paper portfolio ledger
  - audit_logs      : Immutable cross-agent governance & execution audit log
"""

import json
import os
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from typing import Any

from common_services.config import resolve_secret

_DB_LOCK = threading.Lock()
_DEFAULT_SQLITE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "scubertech_platform.db",
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _pg_url() -> str:
    return resolve_secret("DATABASE_URL")


def database_backend_name() -> str:
    url = _pg_url()
    if url:
        try:
            import psycopg  # type: ignore  # noqa: F401

            return "PostgreSQL (External)"
        except Exception:
            return "SQLite (PostgreSQL URL set, psycopg unavailable)"
    return "SQLite (Zero-Setup Local/Cloud)"


def _connect():
    url = _pg_url()
    if url:
        try:
            import psycopg  # type: ignore

            return ("pg", psycopg.connect(url))
        except Exception:
            pass
    conn = sqlite3.connect(_DEFAULT_SQLITE_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return ("sqlite", conn)


def _adapt_sql(kind: str, sql: str) -> str:
    if kind == "pg":
        return sql.replace("?", "%s")
    return sql


def init_db() -> None:
    with _DB_LOCK:
        kind, conn = _connect()
        try:
            cur = conn.cursor()
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS client_accounts (
                    account_id TEXT PRIMARY KEY,
                    client_name TEXT NOT NULL,
                    role TEXT NOT NULL,
                    capital_inr REAL NOT NULL,
                    max_risk_per_trade_pct REAL NOT NULL,
                    max_daily_loss_pct REAL NOT NULL,
                    max_lots INTEGER NOT NULL,
                    broker_mode TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS orders (
                    order_id TEXT PRIMARY KEY,
                    account_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    instrument_type TEXT NOT NULL,
                    side TEXT NOT NULL,
                    quantity INTEGER NOT NULL,
                    order_type TEXT NOT NULL,
                    limit_price REAL NOT NULL,
                    strategy_name TEXT NOT NULL,
                    broker_target TEXT NOT NULL,
                    risk_approved INTEGER NOT NULL,
                    risk_notes TEXT NOT NULL,
                    status TEXT NOT NULL,
                    broker_ref TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_logs (
                    log_id TEXT PRIMARY KEY,
                    account_id TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    action TEXT NOT NULL,
                    details TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

            # Seed realistic client accounts if empty
            cur.execute("SELECT COUNT(*) FROM client_accounts")
            count = cur.fetchone()[0]
            if count == 0:
                seeds = [
                    (
                        "CL-ALPHA-01",
                        "Scubertech Prop Alpha Desk",
                        "trader",
                        2500000.0,
                        2.0,
                        3.5,
                        10,
                        "PAPER",
                        _now_iso(),
                    ),
                    (
                        "CL-HNI-02",
                        "Kaveri HNI Advisory",
                        "analyst",
                        1000000.0,
                        1.5,
                        2.5,
                        5,
                        "PAPER",
                        _now_iso(),
                    ),
                    (
                        "CL-DHAN-03",
                        "Scubertech Quant Execution",
                        "trader",
                        5000000.0,
                        1.0,
                        2.0,
                        20,
                        "DHANHQ_PAPER",
                        _now_iso(),
                    ),
                ]
                for row in seeds:
                    cur.execute(
                        _adapt_sql(
                            kind,
                            """
                            INSERT INTO client_accounts (
                                account_id, client_name, role, capital_inr,
                                max_risk_per_trade_pct, max_daily_loss_pct,
                                max_lots, broker_mode, created_at
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """,
                        ),
                        row,
                    )
                conn.commit()
        finally:
            conn.close()


def _rows_to_dicts(kind: str, cur, rows) -> list[dict[str, Any]]:
    if kind == "sqlite":
        return [dict(r) for r in rows]
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r)) for r in rows]


def list_client_accounts() -> list[dict[str, Any]]:
    init_db()
    with _DB_LOCK:
        kind, conn = _connect()
        try:
            cur = conn.cursor()
            cur.execute("SELECT * FROM client_accounts ORDER BY account_id")
            return _rows_to_dicts(kind, cur, cur.fetchall())
        finally:
            conn.close()


def get_client_account(account_id: str) -> dict[str, Any] | None:
    init_db()
    with _DB_LOCK:
        kind, conn = _connect()
        try:
            cur = conn.cursor()
            cur.execute(
                _adapt_sql(kind, "SELECT * FROM client_accounts WHERE account_id = ?"),
                (account_id,),
            )
            rows = _rows_to_dicts(kind, cur, cur.fetchall())
            return rows[0] if rows else None
        finally:
            conn.close()


def create_client_account(
    account_id: str,
    client_name: str,
    role: str,
    capital_inr: float,
    max_risk_per_trade_pct: float,
    max_daily_loss_pct: float,
    max_lots: int,
    broker_mode: str = "PAPER",
) -> dict[str, Any]:
    init_db()
    clean_id = account_id.strip().upper()
    with _DB_LOCK:
        kind, conn = _connect()
        try:
            cur = conn.cursor()
            cur.execute(
                _adapt_sql(
                    kind,
                    """
                    INSERT INTO client_accounts (
                        account_id, client_name, role, capital_inr,
                        max_risk_per_trade_pct, max_daily_loss_pct,
                        max_lots, broker_mode, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                ),
                (
                    clean_id,
                    client_name.strip(),
                    role,
                    float(capital_inr),
                    float(max_risk_per_trade_pct),
                    float(max_daily_loss_pct),
                    int(max_lots),
                    broker_mode,
                    _now_iso(),
                ),
            )
            conn.commit()
        finally:
            conn.close()
    log_audit(clean_id, "Admin/Client", "CREATE_ACCOUNT", {"role": role, "capital_inr": capital_inr})
    return get_client_account(clean_id)  # type: ignore[return-value]


def stage_order(
    account_id: str,
    symbol: str,
    instrument_type: str,
    side: str,
    quantity: int,
    order_type: str,
    limit_price: float,
    strategy_name: str,
    broker_target: str,
    risk_approved: bool,
    risk_notes: str,
) -> dict[str, Any]:
    init_db()
    order_id = f"ORD-{uuid.uuid4().hex[:8].upper()}"
    now = _now_iso()
    status = "PENDING_HUMAN_APPROVAL" if risk_approved else "REJECTED_BY_RISK"
    with _DB_LOCK:
        kind, conn = _connect()
        try:
            cur = conn.cursor()
            cur.execute(
                _adapt_sql(
                    kind,
                    """
                    INSERT INTO orders (
                        order_id, account_id, symbol, instrument_type, side,
                        quantity, order_type, limit_price, strategy_name,
                        broker_target, risk_approved, risk_notes, status,
                        broker_ref, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                ),
                (
                    order_id,
                    account_id,
                    symbol,
                    instrument_type,
                    side,
                    int(quantity),
                    order_type,
                    float(limit_price),
                    strategy_name,
                    broker_target,
                    1 if risk_approved else 0,
                    risk_notes,
                    status,
                    "-",
                    now,
                    now,
                ),
            )
            conn.commit()
        finally:
            conn.close()
    log_audit(
        account_id,
        "Execution Agent",
        "STAGE_ORDER",
        {"order_id": order_id, "symbol": symbol, "status": status, "qty": quantity},
    )
    return get_order(order_id)  # type: ignore[return-value]


def get_order(order_id: str) -> dict[str, Any] | None:
    init_db()
    with _DB_LOCK:
        kind, conn = _connect()
        try:
            cur = conn.cursor()
            cur.execute(_adapt_sql(kind, "SELECT * FROM orders WHERE order_id = ?"), (order_id,))
            rows = _rows_to_dicts(kind, cur, cur.fetchall())
            return rows[0] if rows else None
        finally:
            conn.close()


def update_order_status(order_id: str, status: str, broker_ref: str = "-") -> dict[str, Any] | None:
    init_db()
    now = _now_iso()
    with _DB_LOCK:
        kind, conn = _connect()
        try:
            cur = conn.cursor()
            cur.execute(
                _adapt_sql(
                    kind,
                    "UPDATE orders SET status = ?, broker_ref = ?, updated_at = ? WHERE order_id = ?",
                ),
                (status, broker_ref, now, order_id),
            )
            conn.commit()
        finally:
            conn.close()
    return get_order(order_id)


def list_orders(account_id: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
    init_db()
    with _DB_LOCK:
        kind, conn = _connect()
        try:
            cur = conn.cursor()
            if account_id:
                cur.execute(
                    _adapt_sql(
                        kind,
                        "SELECT * FROM orders WHERE account_id = ? ORDER BY created_at DESC LIMIT ?",
                    ),
                    (account_id, limit),
                )
            else:
                cur.execute(
                    _adapt_sql(kind, "SELECT * FROM orders ORDER BY created_at DESC LIMIT ?"),
                    (limit,),
                )
            return _rows_to_dicts(kind, cur, cur.fetchall())
        finally:
            conn.close()


def log_audit(account_id: str, actor: str, action: str, details: Any) -> None:
    init_db()
    log_id = f"AUD-{uuid.uuid4().hex[:8].upper()}"
    detail_str = details if isinstance(details, str) else json.dumps(details, default=str)
    with _DB_LOCK:
        kind, conn = _connect()
        try:
            cur = conn.cursor()
            cur.execute(
                _adapt_sql(
                    kind,
                    """
                    INSERT INTO audit_logs (log_id, account_id, actor, action, details, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                ),
                (log_id, account_id, actor, action, detail_str, _now_iso()),
            )
            conn.commit()
        finally:
            conn.close()


def list_audit_logs(account_id: str | None = None, limit: int = 80) -> list[dict[str, Any]]:
    init_db()
    with _DB_LOCK:
        kind, conn = _connect()
        try:
            cur = conn.cursor()
            if account_id:
                cur.execute(
                    _adapt_sql(
                        kind,
                        "SELECT * FROM audit_logs WHERE account_id = ? ORDER BY created_at DESC LIMIT ?",
                    ),
                    (account_id, limit),
                )
            else:
                cur.execute(
                    _adapt_sql(kind, "SELECT * FROM audit_logs ORDER BY created_at DESC LIMIT ?"),
                    (limit,),
                )
            return _rows_to_dicts(kind, cur, cur.fetchall())
        finally:
            conn.close()
