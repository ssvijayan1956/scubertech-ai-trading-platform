"""
Scubertech AI Platform — 6-Agent LangGraph Orchestrator.

Workflow:
  START
    -> orchestrator (classifies workflow, checks client account, fans out parallel specialists)
    -> [market_intel_agent | stock_scanner_agent | options_strategy_agent | backtesting_agent] (parallel via Send)
    -> risk_management_agent (Hard Pre-Trade Risk & RBAC Gate)
    -> (approved & stage_order ? execution_agent : final_brief)
    -> final_brief -> END
"""

import operator
import time
from typing import Annotated, Any, Literal

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from agents.tools import (
    BACKTEST_TOOLS,
    EXECUTION_TOOLS,
    MARKET_INTEL_TOOLS,
    OPTIONS_TOOLS,
    RISK_TOOLS,
    SCANNER_TOOLS,
)
from common_services.config import get_chat_model
from common_services.database import get_client_account, log_audit


# =============================================================================
# STRUCTURED SCHEMAS
# =============================================================================
class SpecialistTask(BaseModel):
    agent_name: Literal[
        "market_intel_agent",
        "stock_scanner_agent",
        "options_strategy_agent",
        "backtesting_agent",
    ] = Field(description="Which Level-2 trading specialist agent to dispatch in parallel.")
    instruction: str = Field(description="Specific task instruction for that specialist.")


class OrchestrationPlan(BaseModel):
    workflow_mode: Literal["full_desk", "market_scan", "options_desk", "backtest_only"] = Field(
        description="Classified trading workflow mode."
    )
    target_symbol: str = Field(
        description="Primary NSE ticker or index (e.g. NIFTY, BANKNIFTY, RELIANCE.NS, HDFCBANK.NS)."
    )
    rationale: str = Field(description="One sentence explaining the parallel agent dispatch.")
    tasks: list[SpecialistTask] = Field(
        description="2 to 4 distinct parallel specialist tasks."
    )


class RiskGateVerdict(BaseModel):
    approved: bool = Field(
        description="True ONLY if the Risk Management tools confirm account RBAC, capital, margin, and VIX rules pass."
    )
    risk_score: int = Field(description="0-100 risk score returned by evaluate_trade_risk_tool.")
    symbol: str = Field(description="Recommended NSE equity or F&O symbol for staging.")
    instrument_type: Literal["OPTIDX", "OPTSTK", "EQ"] = Field(
        description="Instrument segment."
    )
    side: Literal["BUY", "SELL"] = Field(description="Order direction.")
    lots: int = Field(description="Recommended number of lots or shares within risk limits.")
    limit_price: float = Field(description="Indicative limit price in INR.")
    strategy_name: str = Field(description="Strategy label.")
    reason: str = Field(description="Exact risk approval or veto reason.")


# =============================================================================
# GRAPH STATES
# =============================================================================
class PlatformState(TypedDict):
    request: str
    account_id: str
    stage_order_requested: bool
    workflow_mode: str
    target_symbol: str
    plan_rationale: str
    tasks: list[dict[str, str]]
    agent_reports: Annotated[list[dict[str, str]], operator.add]
    risk_verdict: dict[str, Any]
    staged_order: dict[str, Any]
    final_brief: str
    timings: Annotated[list[dict[str, Any]], operator.add]
    trace: Annotated[list[str], operator.add]


class SpecialistSlice(TypedDict):
    request: str
    account_id: str
    target_symbol: str
    instruction: str


# =============================================================================
# GRAPH BUILDER
# =============================================================================
def build_platform_graph(
    provider: Literal["auto", "groq", "deepseek"] = "auto",
    groq_api_key: str | None = None,
    deepseek_api_key: str | None = None,
    temperature: float = 0.0,
    reasoning_effort: str = "low",
):
    fast_llm, _, _ = get_chat_model(
        provider=provider,
        groq_api_key=groq_api_key,
        deepseek_api_key=deepseek_api_key,
        temperature=temperature,
        max_tokens=950,
        reasoning_effort=reasoning_effort,
    )
    synth_llm, _, _ = get_chat_model(
        provider=provider,
        groq_api_key=groq_api_key,
        deepseek_api_key=deepseek_api_key,
        temperature=min(temperature + 0.05, 0.4),
        max_tokens=1900,
        reasoning_effort=reasoning_effort,
    )

    planner_llm = fast_llm.with_structured_output(OrchestrationPlan)
    risk_struct_llm = fast_llm.with_structured_output(RiskGateVerdict)

    market_intel_exec = create_agent(
        model=fast_llm,
        tools=MARKET_INTEL_TOOLS,
        system_prompt=(
            "You are the Scubertech Market Intelligence Agent. Always call get_index_regime_tool "
            "(and check_nse_mcp_quote_tool when helpful) to assess NIFTY, BANKNIFTY, and INDIAVIX. "
            "Report only verified figures in 4-6 concise bullets."
        ),
    )

    scanner_exec = create_agent(
        model=fast_llm,
        tools=SCANNER_TOOLS,
        system_prompt=(
            "You are the Scubertech Stock Scanner Agent. Always call scan_nse_momentum_tool "
            "(and get_stock_technicals_tool for the primary symbol) to rank NSE setups with RSI, EMA, "
            "ATR stop-loss, and target levels. Report 4-6 concise bullets."
        ),
    )

    options_exec = create_agent(
        model=fast_llm,
        tools=OPTIONS_TOOLS,
        system_prompt=(
            "You are the Scubertech Options Strategy Agent. Always call get_option_chain_tool and "
            "design_options_structure_tool to propose a defined-risk F&O structure with exact legs, "
            "max profit, max loss per lot, breakeven, PCR, and margin. Report 4-6 concise bullets."
        ),
    )

    backtest_exec = create_agent(
        model=fast_llm,
        tools=BACKTEST_TOOLS,
        system_prompt=(
            "You are the Scubertech Backtesting Agent. Always call run_strategy_backtest_tool on "
            "the target NSE symbol/index and report Total Return %, CAGR %, Sharpe, Sortino, "
            "Max Drawdown %, Win Rate %, and Profit Factor. Report 4-6 concise bullets."
        ),
    )

    risk_exec = create_agent(
        model=fast_llm,
        tools=RISK_TOOLS,
        system_prompt=(
            "You are the Scubertech Risk Management Agent with HARD VETO power. "
            "Always call get_client_risk_profile_tool and evaluate_trade_risk_tool using the client's "
            "account_id and the proposed trade's max loss & margin. Never bypass risk violations."
        ),
    )

    execution_exec = create_agent(
        model=fast_llm,
        tools=EXECUTION_TOOLS,
        system_prompt=(
            "You are the Scubertech Execution Agent. Stage the approved trade ticket by calling "
            "stage_broker_order_tool so it enters PENDING_HUMAN_APPROVAL in the Order Book. "
            "Never execute live orders without human confirmation."
        ),
    )

    # -------------------------------------------------------------------------
    # Node 1: AI Agent Orchestrator
    # -------------------------------------------------------------------------
    def orchestrator(state: PlatformState) -> dict[str, Any]:
        t0 = time.perf_counter()
        acct = get_client_account(state["account_id"]) or {}
        plan = planner_llm.invoke(
            "You are the Scubertech AI Agent Orchestrator.\n"
            "Available Level-2 parallel specialists:\n"
            "- market_intel_agent: index regime (NIFTY, BANKNIFTY, INDIAVIX), NSE MCP check\n"
            "- stock_scanner_agent: scans NSE large-caps for momentum/breakouts/ATR levels\n"
            "- options_strategy_agent: live-spot option chain, Greeks, Iron Condor / Spreads\n"
            "- backtesting_agent: Pandas/NumPy historical strategy backtest (EMA, RSI, Breakout)\n\n"
            f"Client Account: {state['account_id']} (role={acct.get('role', 'analyst')}, "
            f"capital=₹{acct.get('capital_inr', 0):,.0f}, broker_mode={acct.get('broker_mode', 'PAPER')})\n"
            f"User Request:\n{state['request']}"
        )

        dedup: dict[str, list[str]] = {}
        for t in plan.tasks:
            dedup.setdefault(t.agent_name, []).append(t.instruction)

        if not dedup:
            dedup = {
                "market_intel_agent": ["Assess NIFTY, BANKNIFTY, and India VIX regime."],
                "stock_scanner_agent": ["Scan NSE large-caps and check target symbol technicals."],
                "options_strategy_agent": [f"Design a defined-risk options structure on {plan.target_symbol}."],
                "backtesting_agent": [f"Backtest EMA Crossover (20/50) on {plan.target_symbol}."],
            }

        clean_tasks = [
            {"agent_name": k, "instruction": " ".join(v)} for k, v in dedup.items()
        ]
        dt = round(time.perf_counter() - t0, 3)
        log_audit(
            state["account_id"],
            "AI Agent Orchestrator",
            "DISPATCH_PLAN",
            {"mode": plan.workflow_mode, "symbol": plan.target_symbol, "agents": list(dedup.keys())},
        )
        return {
            "workflow_mode": plan.workflow_mode,
            "target_symbol": plan.target_symbol,
            "plan_rationale": plan.rationale,
            "tasks": clean_tasks,
            "timings": [{"node": "orchestrator", "stage": "Orchestrator", "seconds": dt}],
            "trace": [
                f"[Orchestrator] ({dt}s) Mode `{plan.workflow_mode}` on `{plan.target_symbol}` -> parallel fan-out: {', '.join(dedup.keys())}"
            ],
        }

    def fan_out(state: PlatformState) -> list[Send]:
        return [
            Send(
                t["agent_name"],
                {
                    "request": state["request"],
                    "account_id": state["account_id"],
                    "target_symbol": state["target_symbol"],
                    "instruction": t["instruction"],
                },
            )
            for t in state["tasks"]
        ]

    # -------------------------------------------------------------------------
    # Level 2: Parallel Specialized Agents
    # -------------------------------------------------------------------------
    def _run_specialist(agent_id: str, label: str, executor, state: SpecialistSlice) -> dict[str, Any]:
        t0 = time.perf_counter()
        prompt = (
            f"Target Symbol: {state['target_symbol']}\n"
            f"Client Account: {state['account_id']}\n"
            f"Task Instruction: {state['instruction']}\n\n"
            f"User Objective: {state['request']}"
        )
        res = executor.invoke({"messages": [HumanMessage(content=prompt)]})
        text = res["messages"][-1].content.strip()
        dt = round(time.perf_counter() - t0, 3)
        return {
            "agent_reports": [{"agent_id": agent_id, "label": label, "report": text}],
            "timings": [{"node": agent_id, "stage": "Level-2 Parallel Specialist", "seconds": dt}],
            "trace": [f"[{label}] ({dt}s) Completed analysis via Common Services."],
        }

    def market_intel_agent(state: SpecialistSlice) -> dict[str, Any]:
        return _run_specialist("market_intel_agent", "Market Intelligence Agent", market_intel_exec, state)

    def stock_scanner_agent(state: SpecialistSlice) -> dict[str, Any]:
        return _run_specialist("stock_scanner_agent", "Stock Scanner Agent", scanner_exec, state)

    def options_strategy_agent(state: SpecialistSlice) -> dict[str, Any]:
        return _run_specialist("options_strategy_agent", "Options Strategy Agent", options_exec, state)

    def backtesting_agent(state: SpecialistSlice) -> dict[str, Any]:
        return _run_specialist("backtesting_agent", "Backtesting Agent", backtest_exec, state)

    # -------------------------------------------------------------------------
    # Level 3: Risk Management Agent (Hard Pre-Trade & RBAC Gate)
    # -------------------------------------------------------------------------
    def risk_management_agent(state: PlatformState) -> dict[str, Any]:
        t0 = time.perf_counter()
        evidence = "\n\n".join(f"### {r['label']}\n{r['report']}" for r in state["agent_reports"])
        risk_res = risk_exec.invoke(
            {
                "messages": [
                    HumanMessage(
                        content=(
                            f"Client Account ID: {state['account_id']}\n"
                            f"Primary Symbol: {state['target_symbol']}\n"
                            f"User Request: {state['request']}\n\n"
                            f"Specialist Evidence:\n{evidence}\n\n"
                            "Call get_client_risk_profile_tool and evaluate_trade_risk_tool using the "
                            "proposed strategy's estimated max loss & margin from the evidence."
                        )
                    )
                ]
            }
        )
        risk_narrative = risk_res["messages"][-1].content.strip()
        structured = risk_struct_llm.invoke(
            "Convert this Risk Management Agent evaluation into a strict RiskGateVerdict.\n"
            f"Risk Evaluation Output:\n{risk_narrative}"
        )
        verdict_dict = structured.model_dump()
        verdict_dict["narrative"] = risk_narrative
        dt = round(time.perf_counter() - t0, 3)
        badge = "APPROVED" if structured.approved else "VETOED"
        return {
            "risk_verdict": verdict_dict,
            "agent_reports": [
                {"agent_id": "risk_management_agent", "label": "Risk Management Agent", "report": risk_narrative}
            ],
            "timings": [{"node": "risk_management_agent", "stage": "Risk Gate", "seconds": dt}],
            "trace": [
                f"[Risk Management Agent] ({dt}s) {badge} (Risk Score {structured.risk_score}/100) — {structured.reason}"
            ],
        }

    def after_risk(state: PlatformState) -> str:
        rv = state.get("risk_verdict", {})
        if rv.get("approved") and state.get("stage_order_requested", True):
            return "execution_agent"
        return "final_brief"

    # -------------------------------------------------------------------------
    # Level 4: Execution Agent (Stages HITL Order Ticket)
    # -------------------------------------------------------------------------
    def execution_agent(state: PlatformState) -> dict[str, Any]:
        t0 = time.perf_counter()
        rv = state["risk_verdict"]
        exec_res = execution_exec.invoke(
            {
                "messages": [
                    HumanMessage(
                        content=(
                            f"Stage this risk-approved order ticket by calling stage_broker_order_tool:\n"
                            f"- account_id: {state['account_id']}\n"
                            f"- symbol: {rv.get('symbol', state['target_symbol'])}\n"
                            f"- instrument_type: {rv.get('instrument_type', 'OPTIDX')}\n"
                            f"- side: {rv.get('side', 'BUY')}\n"
                            f"- lots: {max(1, int(rv.get('lots', 1)))}\n"
                            f"- order_type: LIMIT\n"
                            f"- limit_price: {float(rv.get('limit_price', 100.0))}\n"
                            f"- strategy_name: {rv.get('strategy_name', 'Scubertech Multi-Agent Strategy')}\n"
                            f"- risk_approved: True\n"
                            f"- risk_notes: {rv.get('reason', 'Approved by Risk Agent')}"
                        )
                    )
                ]
            }
        )
        text = exec_res["messages"][-1].content.strip()
        dt = round(time.perf_counter() - t0, 3)
        return {
            "staged_order": {"summary": text},
            "agent_reports": [
                {"agent_id": "execution_agent", "label": "Execution Agent", "report": text}
            ],
            "timings": [{"node": "execution_agent", "stage": "Execution Staging", "seconds": dt}],
            "trace": [f"[Execution Agent] ({dt}s) Staged order ticket for Human-in-the-Loop approval."],
        }

    # -------------------------------------------------------------------------
    # Final Executive Briefing
    # -------------------------------------------------------------------------
    def final_brief(state: PlatformState) -> dict[str, Any]:
        t0 = time.perf_counter()
        evidence = "\n\n".join(f"### {r['label']}\n{r['report']}" for r in state["agent_reports"])
        reply = synth_llm.invoke(
            "You are the Scubertech AI Platform Chief Desk Officer.\n"
            "Synthesize ONLY the verified agent reports below into a crisp, mobile-friendly Trading Desk Brief.\n"
            "Include:\n"
            "1. **Market Regime & Scanner Leaders**\n"
            "2. **Recommended Options / Equity Trade & Backtest Edge**\n"
            "3. **Risk Management Verdict & Position Sizing**\n"
            "4. **Execution Ticket Status (Paper / HITL Queue)**\n\n"
            "UI rule: Do NOT ask the user to type or reply 'APPROVE' in text; instead note that "
            "they can click the **✅ Approve & Execute** button directly below the brief or in the "
            "**Risk, HITL Orders & Accounts** tab.\n\n"
            f"Client Account: {state['account_id']}\n"
            f"User Request: {state['request']}\n\n"
            f"Verified Agent Outputs:\n{evidence}"
        )
        dt = round(time.perf_counter() - t0, 3)
        return {
            "final_brief": reply.content.strip(),
            "timings": [{"node": "final_brief", "stage": "Desk Synthesis", "seconds": dt}],
            "trace": [f"[Desk Synthesis] ({dt}s) Compiled executive briefing."],
        }

    # -------------------------------------------------------------------------
    # Wire StateGraph
    # -------------------------------------------------------------------------
    builder = StateGraph(PlatformState)
    builder.add_node("orchestrator", orchestrator)
    builder.add_node("market_intel_agent", market_intel_agent)
    builder.add_node("stock_scanner_agent", stock_scanner_agent)
    builder.add_node("options_strategy_agent", options_strategy_agent)
    builder.add_node("backtesting_agent", backtesting_agent)
    builder.add_node("risk_management_agent", risk_management_agent)
    builder.add_node("execution_agent", execution_agent)
    builder.add_node("final_brief", final_brief)

    builder.add_edge(START, "orchestrator")
    builder.add_conditional_edges(
        "orchestrator",
        fan_out,
        [
            "market_intel_agent",
            "stock_scanner_agent",
            "options_strategy_agent",
            "backtesting_agent",
        ],
    )
    builder.add_edge("market_intel_agent", "risk_management_agent")
    builder.add_edge("stock_scanner_agent", "risk_management_agent")
    builder.add_edge("options_strategy_agent", "risk_management_agent")
    builder.add_edge("backtesting_agent", "risk_management_agent")
    builder.add_conditional_edges(
        "risk_management_agent",
        after_risk,
        {"execution_agent": "execution_agent", "final_brief": "final_brief"},
    )
    builder.add_edge("execution_agent", "final_brief")
    builder.add_edge("final_brief", END)

    return builder.compile()
