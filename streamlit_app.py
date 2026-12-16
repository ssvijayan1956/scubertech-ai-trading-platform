"""
Scubertech AI Platform — Streamlit Cloud Command Center

User Interface for the 6-Agent Trading, Backtesting, Risk & Execution Platform:
  - Client Accounts & RBAC Permissions
  - AI Agent Orchestrator (LangGraph) + 6 Specialized Agents
  - Common Services (NSE Market Data, PostgreSQL/SQLite, Redis/TTL Cache, Strategy Engine, Audit Logs)
  - Human-in-the-Loop (HITL) Broker Staging (Paper, DhanHQ, OpenAlgo)

Run locally:
    uv run streamlit run streamlit_app.py
"""

import json
import time
from datetime import datetime

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from agents.orchestrator import build_platform_graph
from agents.tools import get_tool_audit, init_tool_audit
from common_services.broker_clients import (
    broker_connection_status,
    cancel_staged_order,
    dispatch_order_after_human_approval,
)
from common_services.cache import cache_backend_name
from common_services.config import (
    DEEPSEEK_MODEL,
    GROQ_MODEL,
    resolve_active_provider,
    resolve_secret,
)
from common_services.database import (
    create_client_account,
    database_backend_name,
    init_db,
    list_audit_logs,
    list_client_accounts,
    list_orders,
)
from common_services.market_data import NSE_UNIVERSE, fetch_option_chain
from common_services.strategy_engine import build_options_strategy, run_backtest, scan_universe

st.set_page_config(
    page_title="Scubertech AI Platform",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_db()

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.2rem; padding-bottom: 2rem; }
    .stMetric {
        background: rgba(128, 128, 128, 0.07);
        padding: 0.7rem 0.9rem;
        border-radius: 0.6rem;
        border: 1px solid rgba(128, 128, 128, 0.16);
    }
    .agent-card {
        border: 1px solid rgba(128, 128, 128, 0.25);
        border-radius: 0.6rem;
        padding: 0.85rem 1rem;
        margin-bottom: 0.5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_mermaid(mermaid_code: str, height: int = 580) -> None:
    html = f"""
    <div style="background:#0f172a; border-radius:10px; padding:16px; overflow:auto;">
      <pre class="mermaid" style="margin:0; text-align:center;">{mermaid_code}</pre>
    </div>
    <script type="module">
      import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs';
      mermaid.initialize({{ startOnLoad: true, theme: 'dark', securityLevel: 'loose' }});
    </script>
    """
    components.html(html, height=height, scrolling=True)
    with st.expander("View raw Mermaid definition"):
        st.code(mermaid_code, language="mermaid")


def run_orchestrator_stream(
    provider_id: str,
    model_name: str,
    request_text: str,
    account_id: str,
    stage_order_requested: bool,
    groq_override: str,
    deepseek_override: str,
    temperature: float,
    reasoning_effort: str,
):
    init_tool_audit()
    t0 = time.perf_counter()
    graph = build_platform_graph(
        provider=provider_id,  # type: ignore[arg-type]
        groq_api_key=groq_override or None,
        deepseek_api_key=deepseek_override or None,
        temperature=temperature,
        reasoning_effort=reasoning_effort,
    )
    init_state = {
        "request": request_text.strip(),
        "account_id": account_id,
        "stage_order_requested": stage_order_requested,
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
    final_state = dict(init_state)

    with st.status(
        f"Orchestrating 6-Agent Desk on **{provider_id.upper()} (`{model_name}`)**...",
        expanded=True,
    ) as box:
        for event in graph.stream(init_state, stream_mode="updates"):
            for _, node_out in event.items():
                if not isinstance(node_out, dict):
                    continue
                for k, v in node_out.items():
                    if k in ("agent_reports", "timings", "trace") and isinstance(v, list):
                        final_state[k] = final_state.get(k, []) + v
                    else:
                        final_state[k] = v
                for line in node_out.get("trace", []):
                    st.write(f"• {line}")
        wall_s = round(time.perf_counter() - t0, 2)
        rv = final_state.get("risk_verdict", {})
        risk_lbl = "APPROVED" if rv.get("approved") else "RISK VETOED"
        box.update(
            label=f"Completed in {wall_s}s ({provider_id.upper()}) — Risk Gate: {risk_lbl}",
            state="complete",
            expanded=False,
        )

    return final_state, get_tool_audit(), wall_s


# =============================================================================
# SIDEBAR: CLIENT ACCOUNT, PROVIDER & COMMON SERVICES STATUS
# =============================================================================
accounts = list_client_accounts()
account_map = {a["account_id"]: a for a in accounts}

with st.sidebar:
    st.markdown("## 📈 Scubertech AI Platform")
    st.caption("Common Platform · Independent Multi-Agent Trading Desk")

    selected_acct_id = st.selectbox(
        "Active Client Account",
        options=list(account_map.keys()),
        format_func=lambda aid: f"{aid} — {account_map[aid]['client_name']} ({account_map[aid]['role']})",
    )
    active_acct = account_map[selected_acct_id]
    st.info(
        f"**Role:** `{active_acct['role']}` · **Broker:** `{active_acct['broker_mode']}`\n\n"
        f"**Capital:** ₹{active_acct['capital_inr']:,.0f}\n\n"
        f"**Limits:** {active_acct['max_risk_per_trade_pct']}% risk/trade · Max {active_acct['max_lots']} lots"
    )

    st.divider()
    provider_label = st.selectbox(
        "LLM Provider Mode",
        options=[
            "Auto (Groq primary → DeepSeek fallback)",
            f"Groq ({GROQ_MODEL})",
            f"DeepSeek ({DEEPSEEK_MODEL})",
        ],
    )
    provider_mode = (
        "auto"
        if provider_label.startswith("Auto")
        else ("groq" if provider_label.startswith("Groq") else "deepseek")
    )
    groq_override = st.text_input("Override Groq Key (optional)", type="password")
    deepseek_override = st.text_input("Override DeepSeek Key (optional)", type="password")

    has_groq = bool(resolve_secret("GROQ_API_KEY", groq_override))
    has_ds = bool(resolve_secret("DEEPSEEK_API_KEY", deepseek_override))
    st.caption(f"LLM Keys: Groq {'✅' if has_groq else '❌'} · DeepSeek {'✅' if has_ds else '❌'}")

    temperature = st.slider("Temperature", 0.0, 0.4, 0.0, 0.05)
    reasoning_effort = st.selectbox("Reasoning Effort (Groq)", ["low", "medium"], index=0)

    st.divider()
    st.markdown("### 🔌 Common Services")
    b_stat = broker_connection_status()
    st.caption(f"DB: `{database_backend_name()}`")
    st.caption(f"Cache: `{cache_backend_name()}`")
    st.caption(
        f"Integrations: Paper ✅ · DhanHQ {'✅' if b_stat['dhanhq_configured'] else '⚪'} · "
        f"OpenAlgo {'✅' if b_stat['openalgo_configured'] else '⚪'} · NSE MCP {'✅' if b_stat['nse_mcp_configured'] else '⚪'}"
    )


# =============================================================================
# HEADER & NAVIGATION TABS
# =============================================================================
st.title("Scubertech AI Platform · Multi-Agent Trading & Risk Desk")
st.caption(
    "Orchestrating **Market Intelligence**, **Stock Scanner**, **Options Strategy**, "
    "**Backtesting**, **Risk Management**, and **Execution** over shared Common Services."
)

tab_desk, tab_scan, tab_bt, tab_ops, tab_arch = st.tabs(
    [
        "🤖 AI Agent Orchestrator",
        "📊 Market Scanner & Options",
        "🧪 Strategy Backtester",
        "🛡️ Risk, HITL Orders & Accounts",
        "🗺️ Platform Architecture & API",
    ]
)


# =============================================================================
# TAB 1: AI AGENT ORCHESTRATOR DESK
# =============================================================================
with tab_desk:
    presets = {
        "Full NIFTY Options & Backtest Desk (with Risk & Order Staging)": (
            "Assess current NIFTY, BANKNIFTY, and India VIX regime, scan NSE large-cap momentum leaders, "
            "design a defined-risk weekly NIFTY options strategy, backtest EMA Crossover (20/50) on NIFTY, "
            "run Risk Management checks for my active client account, and stage a 1-lot trade ticket."
        ),
        "Equity Momentum + Backtest Validation (RELIANCE.NS)": (
            "Scan top NSE momentum stocks, evaluate RELIANCE.NS technicals and backtest 20D Breakout + ATR Stop "
            "on RELIANCE.NS, then run Risk Management validation and stage an equity limit order if approved."
        ),
        "Stress Test Risk Veto (Oversized 25-Lot Trade)": (
            "Design an aggressive NIFTY Long ATM Straddle for 25 lots and attempt to stage it for execution. "
            "Verify whether the Risk Management Agent enforces lot/capital limits and vetoes excess risk."
        ),
        "Custom Trading Desk Objective": "",
    }
    preset_choice = st.selectbox("Select Trading Desk Workflow", options=list(presets.keys()))
    prompt_val = presets[preset_choice]

    col_q, col_opt = st.columns([4, 1])
    with col_q:
        user_prompt = st.text_area(
            "Desk Instruction",
            value=prompt_val,
            height=105,
            placeholder="Ask the 6-agent desk to scan NSE stocks, structure options, backtest, and run risk...",
        )
    with col_opt:
        stage_order_flag = st.checkbox(
            "Stage Order Ticket (HITL)",
            value=True,
            help="When checked and approved by the Risk Agent, Execution Agent stages an order awaiting your manual click.",
        )
        run_btn = st.button("🚀 Launch 6-Agent Desk", type="primary", use_container_width=True)

    if run_btn:
        if not user_prompt.strip():
            st.warning("Enter an instruction for the Orchestrator.")
        else:
            try:
                prov_id, mod_name, _ = resolve_active_provider(
                    provider=provider_mode,  # type: ignore[arg-type]
                    groq_api_key=groq_override,
                    deepseek_api_key=deepseek_override,
                )
            except ValueError as err:
                st.error(str(err))
                prov_id = None

            if prov_id:
                used_fallback = False
                try:
                    res_state, t_audit, wall_s = run_orchestrator_stream(
                        provider_id=prov_id,
                        model_name=mod_name,
                        request_text=user_prompt,
                        account_id=selected_acct_id,
                        stage_order_requested=stage_order_flag,
                        groq_override=groq_override,
                        deepseek_override=deepseek_override,
                        temperature=temperature,
                        reasoning_effort=reasoning_effort,
                    )
                except Exception as exc:
                    can_fb = provider_mode == "auto" and prov_id == "groq" and has_ds
                    if can_fb:
                        st.warning(
                            f"Groq (`{GROQ_MODEL}`) failed ({str(exc)[:140]}). Falling back to DeepSeek (`{DEEPSEEK_MODEL}`)..."
                        )
                        try:
                            used_fallback = True
                            prov_id = "deepseek"
                            mod_name = DEEPSEEK_MODEL
                            res_state, t_audit, wall_s = run_orchestrator_stream(
                                provider_id="deepseek",
                                model_name=DEEPSEEK_MODEL,
                                request_text=user_prompt,
                                account_id=selected_acct_id,
                                stage_order_requested=stage_order_flag,
                                groq_override=groq_override,
                                deepseek_override=deepseek_override,
                                temperature=temperature,
                                reasoning_effort=reasoning_effort,
                            )
                        except Exception as fb_err:
                            st.error(f"DeepSeek fallback failed: {fb_err}")
                            res_state = None
                    else:
                        st.error(f"Orchestration failed: {exc}")
                        res_state = None

                if res_state is not None:
                    st.session_state["desk_result"] = res_state
                    st.session_state["desk_audit"] = t_audit
                    st.session_state["desk_wall"] = wall_s
                    st.session_state["desk_provider"] = f"{prov_id} ({mod_name})"
                    st.session_state["desk_fb"] = used_fallback
                    st.session_state["desk_ts"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if "desk_result" in st.session_state:
        r = st.session_state["desk_result"]
        t_audit = st.session_state.get("desk_audit", [])
        wall_s = st.session_state.get("desk_wall", 0.0)
        timings = r.get("timings", [])
        seq_s = round(sum(t.get("seconds", 0.0) for t in timings), 2)
        saved_s = round(max(0.0, seq_s - wall_s), 2)
        rv = r.get("risk_verdict", {})

        st.divider()
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Workflow", r.get("workflow_mode", "—"))
        k2.metric("Target", r.get("target_symbol", "—"))
        k3.metric("Tool Calls", len(t_audit))
        k4.metric("Wall Time", f"{wall_s}s", delta=f"-{saved_s}s parallel" if saved_s > 0.1 else None)
        k5.metric(
            "Risk Gate",
            "APPROVED" if rv.get("approved") else "VETOED",
            delta=f"Score {rv.get('risk_score', '—')}/100",
        )

        if rv.get("approved"):
            st.success(f"Risk Management Agent Approved: {rv.get('reason')}")
        else:
            st.error(f"Risk Management Agent Vetoed Execution: {rv.get('reason')}")

        st.subheader("📋 Executive Trading Desk Brief")
        st.markdown(r.get("final_brief", "_No brief produced._"))

        if "last_order_msg" in st.session_state:
            st.success(st.session_state.pop("last_order_msg"))

        pending_desk_orders = [
            o for o in list_orders(account_id=selected_acct_id, limit=20)
            if o["status"] == "PENDING_HUMAN_APPROVAL"
        ]
        if pending_desk_orders:
            st.subheader("⏳ Human-in-the-Loop Approval Queue")
            for ord_row in pending_desk_orders:
                with st.container(border=True):
                    c_inf, c_b1, c_b2 = st.columns([4, 1.2, 1])
                    with c_inf:
                        st.markdown(
                            f"**{ord_row['order_id']}** · **{ord_row['side']} {ord_row['quantity']} {ord_row['symbol']}** "
                            f"({ord_row['instrument_type']} @ ₹{ord_row['limit_price']}) · Target `{ord_row['broker_target']}`"
                        )
                        st.caption(f"Strategy: {ord_row['strategy_name']} · {ord_row['risk_notes']}")
                    with c_b1:
                        if st.button("✅ Approve & Execute", key=f"desk_app_{ord_row['order_id']}", type="primary", use_container_width=True):
                            try:
                                updated = dispatch_order_after_human_approval(ord_row["order_id"])
                                st.session_state["last_order_msg"] = (
                                    f"Executed {updated['order_id']}: {updated['status']} (Ref: {updated['broker_ref']})"
                                )
                                st.rerun()
                            except Exception as ex:
                                st.error(str(ex))
                    with c_b2:
                        if st.button("❌ Cancel", key=f"desk_can_{ord_row['order_id']}", use_container_width=True):
                            cancel_staged_order(ord_row["order_id"])
                            st.session_state["last_order_msg"] = f"Cancelled order {ord_row['order_id']}."
                            st.rerun()

        st.subheader("🧩 Individual Agent Reports & Scoped Tool Calls")
        for rep in r.get("agent_reports", []):
            with st.expander(f"{rep['label']} (`{rep['agent_id']}`)", expanded=False):
                st.markdown(rep["report"])
                calls = [c for c in t_audit if c["agent"] == rep["agent_id"]]
                for c in calls:
                    st.code(f"{c['tool']}({c['input']})\n-> {c['output']}", language="json")

        with st.expander("🧭 Orchestrator Trace & Node Timings", expanded=False):
            for step in r.get("trace", []):
                st.markdown(f"- {step}")
            if timings:
                st.dataframe(pd.DataFrame(timings), use_container_width=True, hide_index=True)


# =============================================================================
# TAB 2: MARKET SCANNER & OPTIONS DESK
# =============================================================================
with tab_scan:
    st.subheader("NSE Momentum & Breakout Scanner")
    if st.button("🔄 Refresh NSE Universe Scan"):
        st.cache_data.clear()

    scan_rows = scan_universe()
    scan_df = pd.DataFrame(scan_rows)
    st.dataframe(scan_df, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Live-Spot Option Chain & Strategy Builder")
    oc_col1, oc_col2, oc_col3 = st.columns(3)
    with oc_col1:
        oc_underlying = st.selectbox("Underlying", ["NIFTY", "BANKNIFTY", "RELIANCE", "HDFCBANK", "TCS"])
    with oc_col2:
        oc_outlook = st.selectbox(
            "Market Outlook",
            ["Neutral / Range-Bound", "Bullish", "Bearish", "High Volatility / Breakout"],
        )
    with oc_col3:
        oc_dte = st.slider("Days to Expiry", 1, 30, 7)

    oc_data = fetch_option_chain(underlying=oc_underlying, days_to_expiry=oc_dte)
    strat_data = build_options_strategy(underlying=oc_underlying, outlook=oc_outlook, days_to_expiry=oc_dte)

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Spot Price", f"₹{oc_data['spot_price']:,.2f}")
    s2.metric("ATM Strike", f"₹{oc_data['atm_strike']:,.0f}")
    s3.metric("Put-Call Ratio (OI)", oc_data["pcr_oi"])
    s4.metric("Lot Size", oc_data["lot_size"])

    st.markdown(f"**Recommended Structure: `{strat_data['strategy_name']}`**")
    for leg in strat_data["legs"]:
        st.markdown(f"- {leg}")
    st.caption(
        f"Max Profit/Lot: ₹{strat_data['max_profit_per_lot_inr']} · "
        f"Max Loss/Lot: ₹{strat_data['max_loss_per_lot_inr']} · "
        f"Breakeven: {strat_data['breakeven']} · "
        f"Est Margin/Lot: ₹{strat_data['estimated_margin_per_lot_inr']:,.0f}"
    )
    st.dataframe(pd.DataFrame(oc_data["chain"]), use_container_width=True, hide_index=True)


# =============================================================================
# TAB 3: CUSTOM PANDAS/NUMPY STRATEGY BACKTESTER
# =============================================================================
with tab_bt:
    st.subheader("Custom Pandas / NumPy Strategy Backtesting Engine")
    bt1, bt2, bt3, bt4 = st.columns(4)
    with bt1:
        bt_sym = st.selectbox(
            "Symbol",
            ["NIFTY", "BANKNIFTY"] + [item["symbol"] for item in NSE_UNIVERSE],
        )
    with bt2:
        bt_strat = st.selectbox(
            "Strategy",
            ["EMA Crossover (20/50)", "RSI Mean Reversion (14)", "20D Breakout + ATR Stop"],
        )
    with bt3:
        bt_cap = st.number_input("Initial Capital (₹)", min_value=100_000, value=1_000_000, step=100_000)
    with bt4:
        bt_period = st.selectbox("Lookback Period", ["6mo", "1y", "2y"], index=1)

    bt_res = run_backtest(
        symbol=bt_sym,
        strategy=bt_strat,
        initial_capital=float(bt_cap),
        period=bt_period,
    )

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Total Return", f"{bt_res['total_return_pct']}%", delta=f"B&H {bt_res['buy_hold_return_pct']}%")
    m2.metric("CAGR", f"{bt_res['cagr_pct']}%")
    m3.metric("Sharpe Ratio", bt_res["sharpe_ratio"])
    m4.metric("Sortino Ratio", bt_res["sortino_ratio"])
    m5.metric("Max Drawdown", f"{bt_res['max_drawdown_pct']}%")
    m6.metric("Win Rate", f"{bt_res['win_rate_pct']}% ({bt_res['num_trades']} trades)")

    curve_df = pd.DataFrame(bt_res["equity_curve"])
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=curve_df["Date"], y=curve_df["Strategy Equity"], name="Strategy Equity", line=dict(color="#22c55e", width=2.5))
    )
    fig.add_trace(
        go.Scatter(x=curve_df["Date"], y=curve_df["Buy & Hold Equity"], name="Buy & Hold", line=dict(color="#94a3b8", dash="dot"))
    )
    fig.update_layout(
        title=f"{bt_sym} — {bt_strat} ({bt_res['data_source']})",
        template="plotly_dark",
        height=390,
        margin=dict(l=20, r=20, t=45, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)


# =============================================================================
# TAB 4: RISK, HUMAN-IN-THE-LOOP ORDERS & CLIENT ACCOUNTS
# =============================================================================
with tab_ops:
    st.subheader("Human-in-the-Loop (HITL) Order Book")
    st.caption("Orders staged by the Execution Agent require explicit human approval before routing to Paper / DhanHQ / OpenAlgo.")

    all_orders = list_orders(limit=40)
    pending_orders = [o for o in all_orders if o["status"] == "PENDING_HUMAN_APPROVAL"]

    if pending_orders:
        for ord_row in pending_orders:
            with st.container(border=True):
                c_info, c_act1, c_act2 = st.columns([4, 1, 1])
                with c_info:
                    st.markdown(
                        f"**{ord_row['order_id']}** · Account `{ord_row['account_id']}` · "
                        f"**{ord_row['side']} {ord_row['quantity']} {ord_row['symbol']}** "
                        f"({ord_row['instrument_type']} @ ₹{ord_row['limit_price']}) · Target `{ord_row['broker_target']}`"
                    )
                    st.caption(f"Strategy: {ord_row['strategy_name']} · Risk: {ord_row['risk_notes']}")
                with c_act1:
                    if st.button("✅ Approve", key=f"app_{ord_row['order_id']}", use_container_width=True):
                        try:
                            updated = dispatch_order_after_human_approval(ord_row["order_id"])
                            st.success(f"Executed: {updated['status']} ({updated['broker_ref']})")
                            st.rerun()
                        except Exception as ex:
                            st.error(str(ex))
                with c_act2:
                    if st.button("❌ Cancel", key=f"can_{ord_row['order_id']}", use_container_width=True):
                        cancel_staged_order(ord_row["order_id"])
                        st.info("Order cancelled.")
                        st.rerun()
    else:
        st.info("No orders currently awaiting human approval.")

    if all_orders:
        st.markdown("#### Full Order History")
        st.dataframe(pd.DataFrame(all_orders), use_container_width=True, hide_index=True)

    st.divider()
    col_acct, col_audit = st.columns([1, 1.4])
    with col_acct:
        st.subheader("Client Accounts & Permissions")
        st.dataframe(pd.DataFrame(accounts), use_container_width=True, hide_index=True)
        with st.form("create_client_acct_form"):
            st.markdown("**Add New Client Account**")
            new_id = st.text_input("Account ID", placeholder="CL-PROP-04")
            new_name = st.text_input("Client Name", placeholder="Scubertech Momentum Fund")
            new_role = st.selectbox("RBAC Role", ["trader", "analyst", "viewer"])
            new_cap = st.number_input("Capital (₹)", min_value=100_000, value=1_500_000, step=100_000)
            new_risk = st.number_input("Max Risk / Trade %", min_value=0.5, max_value=5.0, value=1.5, step=0.5)
            new_lots = st.number_input("Max Lots", min_value=1, max_value=50, value=5)
            new_broker = st.selectbox("Broker Mode", ["PAPER", "DHANHQ_PAPER", "DHANHQ", "OPENALGO"])
            submitted = st.form_submit_button("Create Account")
            if submitted:
                if not new_id.strip() or not new_name.strip():
                    st.warning("Account ID and Client Name are required.")
                else:
                    try:
                        create_client_account(
                            account_id=new_id,
                            client_name=new_name,
                            role=new_role,
                            capital_inr=float(new_cap),
                            max_risk_per_trade_pct=float(new_risk),
                            max_daily_loss_pct=3.0,
                            max_lots=int(new_lots),
                            broker_mode=new_broker,
                        )
                        st.success(f"Created account {new_id.upper()}.")
                        st.rerun()
                    except Exception as ex:
                        st.error(f"Could not create account: {ex}")

    with col_audit:
        st.subheader("Immutable Cross-Agent Audit Logs")
        logs = list_audit_logs(limit=40)
        if logs:
            st.dataframe(pd.DataFrame(logs), use_container_width=True, hide_index=True)


# =============================================================================
# TAB 5: PLATFORM ARCHITECTURE & FASTAPI SPEC
# =============================================================================
with tab_arch:
    st.subheader("Scubertech AI Platform Architecture")
    st.markdown(
        """
        - **User Interface:** Responsive Streamlit Cloud Dashboard (`streamlit_app.py`) + Client Account RBAC
        - **AI Agent Orchestrator (`agents/orchestrator.py`):** LangGraph coordinating 6 independent agents in parallel + gated execution
        - **Common Services (`common_services/`):**
          - `market_data.py`: NSE/BSE OHLCV (`yfinance`), optional `NSE_MCP_URL`, DhanHQ Option Chain & Black-Scholes Greeks
          - `database.py`: Pluggable PostgreSQL (`DATABASE_URL`) with SQLite fallback
          - `cache.py`: Pluggable Redis (`REDIS_URL`) with In-Memory TTL Cache fallback
          - `strategy_engine.py`: Pandas/NumPy Indicators, Momentum Scanner, Backtester & Options Builder
          - `risk_controls.py`: Hard Pre-Trade Risk & RBAC Gate
          - `broker_clients.py`: Paper Ledger, DhanHQ v2, OpenAlgo REST adapters
        - **FastAPI Layer (`api/main.py`):** Ready for React frontend migration (`/health`, `/accounts`, `/market/scan`, `/backtest`, `/orchestrate`, `/orders`, `/audit-logs`)
        """
    )

    try:
        preview_g = build_platform_graph(
            provider="groq",
            groq_api_key="gsk_preview_only",
        )
        render_mermaid(preview_g.get_graph().draw_mermaid(), height=580)
    except Exception as ex:
        st.warning(f"Graph preview unavailable: {ex}")
