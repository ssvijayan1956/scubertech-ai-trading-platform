"""
Custom Pandas + NumPy Strategy & Backtesting Engine for Scubertech AI Platform.

Provides:
  - Technical indicator computation (EMA20, EMA50, RSI14, ATR14, 20D Breakout)
  - Momentum/mean-reversion NSE Universe Scanner
  - Custom bar-by-bar / vectorized Strategy Backtest Engine with Sharpe, Sortino,
    Max Drawdown, CAGR, Win Rate, Profit Factor, and Equity Curve output
  - Options Strategy Payoff & Risk Analyzer (Iron Condor, Bull Call Spread, Bear Put Spread, Long Straddle)
"""

import math
from typing import Any

import numpy as np
import pandas as pd

from common_services.market_data import NSE_UNIVERSE, fetch_ohlcv, fetch_option_chain


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    close = out["Close"]
    high = out["High"]
    low = out["Low"]

    out["EMA20"] = close.ewm(span=20, adjust=False).mean()
    out["EMA50"] = close.ewm(span=50, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0.0).rolling(14).mean()
    loss = (-delta.clip(upper=0.0)).rolling(14).mean()
    rs = gain / loss.replace(0.0, np.nan)
    out["RSI14"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["ATR14"] = tr.rolling(14).mean().bfill()
    out["High20"] = high.rolling(20).max().shift(1)
    out["Low20"] = low.rolling(20).min().shift(1)
    out["VolRatio"] = (out["Volume"] / out["Volume"].rolling(20).mean().replace(0.0, np.nan)).fillna(1.0)
    return out


def scan_universe(symbols: list[str] | None = None) -> list[dict[str, Any]]:
    """Scan NSE universe and return ranked technical setups."""
    universe = symbols or [item["symbol"] for item in NSE_UNIVERSE]
    sector_map = {item["symbol"]: item["sector"] for item in NSE_UNIVERSE}
    results = []

    for sym in universe:
        df, source = fetch_ohlcv(sym, period="6mo")
        ind = compute_indicators(df)
        latest = ind.iloc[-1]
        prev = ind.iloc[-2]

        price = float(latest["Close"])
        chg_1d = ((price / float(prev["Close"])) - 1.0) * 100.0
        ema20 = float(latest["EMA20"])
        ema50 = float(latest["EMA50"])
        rsi = float(latest["RSI14"])
        atr = float(latest["ATR14"])
        vol_ratio = float(latest["VolRatio"])

        score = 50
        signals = []
        if price > ema20 > ema50:
            score += 20
            signals.append("Bullish EMA20>EMA50 alignment")
        elif price < ema20 < ema50:
            score -= 20
            signals.append("Bearish EMA20<EMA50 alignment")

        if 52 <= rsi <= 68:
            score += 12
            signals.append(f"Healthy momentum RSI {rsi:.1f}")
        elif rsi > 72:
            score -= 5
            signals.append(f"Overbought RSI {rsi:.1f}")
        elif rsi < 35:
            score += 8
            signals.append(f"Oversold bounce candidate RSI {rsi:.1f}")

        if vol_ratio > 1.25:
            score += 10
            signals.append(f"Volume surge {vol_ratio:.2f}x")

        if pd.notna(latest["High20"]) and price >= float(latest["High20"]):
            score += 12
            signals.append("20D High Breakout")

        bias = "BULLISH" if score >= 62 else ("BEARISH" if score <= 42 else "NEUTRAL")
        stop_loss = round(price - 1.5 * atr, 2) if bias != "BEARISH" else round(price + 1.5 * atr, 2)
        target = round(price + 3.0 * atr, 2) if bias != "BEARISH" else round(price - 3.0 * atr, 2)

        results.append(
            {
                "symbol": sym,
                "sector": sector_map.get(sym, "NSE Equity"),
                "ltp": round(price, 2),
                "chg_1d_pct": round(chg_1d, 2),
                "rsi_14": round(rsi, 1),
                "ema_20": round(ema20, 2),
                "ema_50": round(ema50, 2),
                "atr_14": round(atr, 2),
                "vol_ratio": round(vol_ratio, 2),
                "score": int(max(0, min(100, score))),
                "bias": bias,
                "suggested_sl": stop_loss,
                "suggested_target": target,
                "signals": ", ".join(signals) if signals else "Consolidation",
                "source": source,
            }
        )

    results.sort(key=lambda r: r["score"], reverse=True)
    return results


def run_backtest(
    symbol: str,
    strategy: str = "EMA Crossover (20/50)",
    initial_capital: float = 1_000_000.0,
    period: str = "1y",
    slippage_bps: float = 5.0,
) -> dict[str, Any]:
    """Run custom Pandas/NumPy backtest with realistic transaction costs."""
    df, source = fetch_ohlcv(symbol, period=period)
    ind = compute_indicators(df).dropna().copy()

    if strategy == "RSI Mean Reversion (14)":
        raw_sig = np.where(ind["RSI14"] < 38, 1, np.where(ind["RSI14"] > 65, 0, np.nan))
        sig = pd.Series(raw_sig, index=ind.index).ffill().fillna(0).astype(int)
    elif strategy == "20D Breakout + ATR Stop":
        pos = np.zeros(len(ind), dtype=int)
        in_pos = 0
        trail_stop = 0.0
        for i in range(1, len(ind)):
            c = float(ind["Close"].iloc[i])
            h20 = float(ind["High20"].iloc[i]) if pd.notna(ind["High20"].iloc[i]) else c * 1.1
            atr = float(ind["ATR14"].iloc[i])
            if in_pos == 0 and c >= h20:
                in_pos = 1
                trail_stop = c - 2.0 * atr
            elif in_pos == 1:
                trail_stop = max(trail_stop, c - 2.0 * atr)
                if c < trail_stop:
                    in_pos = 0
            pos[i] = in_pos
        sig = pd.Series(pos, index=ind.index)
    else:
        # Default: EMA Crossover (20/50)
        sig = (ind["EMA20"] > ind["EMA50"]).astype(int)

    ind["Position"] = sig.shift(1).fillna(0)
    ind["AssetRet"] = ind["Close"].pct_change().fillna(0.0)
    turnover = ind["Position"].diff().abs().fillna(0.0)
    cost = turnover * (slippage_bps / 10_000.0)
    ind["StratRet"] = (ind["Position"] * ind["AssetRet"]) - cost
    ind["Equity"] = initial_capital * (1.0 + ind["StratRet"]).cumprod()
    ind["BuyHoldEquity"] = initial_capital * (1.0 + ind["AssetRet"]).cumprod()

    equity = ind["Equity"]
    total_return_pct = ((float(equity.iloc[-1]) / initial_capital) - 1.0) * 100.0
    bh_return_pct = ((float(ind["BuyHoldEquity"].iloc[-1]) / initial_capital) - 1.0) * 100.0
    n_days = max(len(ind), 1)
    cagr_pct = (((float(equity.iloc[-1]) / initial_capital) ** (252.0 / n_days)) - 1.0) * 100.0

    daily_ret = ind["StratRet"]
    vol_ann = float(daily_ret.std() * math.sqrt(252.0))
    sharpe = (float(daily_ret.mean()) * 252.0 - 0.065) / vol_ann if vol_ann > 1e-8 else 0.0
    downside = daily_ret[daily_ret < 0]
    downside_std = float(downside.std() * math.sqrt(252.0)) if len(downside) > 1 else 1e-8
    sortino = (float(daily_ret.mean()) * 252.0 - 0.065) / max(downside_std, 1e-8)

    running_max = equity.cummax()
    drawdown = (equity / running_max) - 1.0
    max_dd_pct = float(drawdown.min()) * 100.0

    # Extract trade-level win rate
    trades = []
    entry_eq = None
    for i in range(1, len(ind)):
        prev_p = int(ind["Position"].iloc[i - 1])
        curr_p = int(ind["Position"].iloc[i])
        if prev_p == 0 and curr_p == 1:
            entry_eq = float(equity.iloc[i - 1])
        elif prev_p == 1 and curr_p == 0 and entry_eq is not None:
            trades.append((float(equity.iloc[i]) / entry_eq) - 1.0)
            entry_eq = None
    if entry_eq is not None:
        trades.append((float(equity.iloc[-1]) / entry_eq) - 1.0)

    wins = [t for t in trades if t > 0]
    losses = [abs(t) for t in trades if t < 0]
    win_rate_pct = (len(wins) / len(trades) * 100.0) if trades else 0.0
    profit_factor = (sum(wins) / sum(losses)) if losses else (2.5 if wins else 0.0)

    curve_df = pd.DataFrame(
        {
            "Date": ind.index.strftime("%Y-%m-%d"),
            "Strategy Equity": equity.round(2).values,
            "Buy & Hold Equity": ind["BuyHoldEquity"].round(2).values,
            "Drawdown %": (drawdown * 100.0).round(2).values,
        }
    )

    return {
        "symbol": symbol,
        "strategy": strategy,
        "data_source": source,
        "bars": len(ind),
        "initial_capital": initial_capital,
        "final_equity": round(float(equity.iloc[-1]), 2),
        "total_return_pct": round(total_return_pct, 2),
        "buy_hold_return_pct": round(bh_return_pct, 2),
        "cagr_pct": round(cagr_pct, 2),
        "sharpe_ratio": round(sharpe, 2),
        "sortino_ratio": round(sortino, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "num_trades": len(trades),
        "win_rate_pct": round(win_rate_pct, 1),
        "profit_factor": round(profit_factor, 2),
        "equity_curve": curve_df.to_dict(orient="records"),
    }


def build_options_strategy(
    underlying: str = "NIFTY",
    outlook: str = "Neutral / Range-Bound",
    days_to_expiry: int = 7,
) -> dict[str, Any]:
    """Construct a defined-risk or hedged F&O options structure from live-spot option chain."""
    oc = fetch_option_chain(underlying=underlying, days_to_expiry=days_to_expiry)
    chain = oc["chain"]
    spot = oc["spot_price"]
    atm_idx = min(range(len(chain)), key=lambda i: abs(chain[i]["strike"] - spot))
    lot = oc["lot_size"]

    low_idx = max(0, atm_idx - 2)
    high_idx = min(len(chain) - 1, atm_idx + 2)
    wing_low = max(0, atm_idx - 4)
    wing_high = min(len(chain) - 1, atm_idx + 4)

    out_l = outlook.lower()
    if "bull" in out_l:
        buy_leg = chain[atm_idx]
        sell_leg = chain[high_idx]
        net_debit = round(max(buy_leg["ce_ltp"] - sell_leg["ce_ltp"], 5.0), 2)
        width = sell_leg["strike"] - buy_leg["strike"]
        max_profit = round((width - net_debit) * lot, 2)
        max_loss = round(net_debit * lot, 2)
        legs = [
            f"BUY 1x {oc['underlying']} {buy_leg['strike']} CE @ ₹{buy_leg['ce_ltp']} (Δ={buy_leg['ce_delta']})",
            f"SELL 1x {oc['underlying']} {sell_leg['strike']} CE @ ₹{sell_leg['ce_ltp']} (Δ={sell_leg['ce_delta']})",
        ]
        strategy_name = "Bull Call Spread"
        breakeven = f"₹{buy_leg['strike'] + net_debit:.1f}"
        est_margin = round(max_loss + width * lot * 0.25, 2)
    elif "bear" in out_l:
        buy_leg = chain[atm_idx]
        sell_leg = chain[low_idx]
        net_debit = round(max(buy_leg["pe_ltp"] - sell_leg["pe_ltp"], 5.0), 2)
        width = buy_leg["strike"] - sell_leg["strike"]
        max_profit = round((width - net_debit) * lot, 2)
        max_loss = round(net_debit * lot, 2)
        legs = [
            f"BUY 1x {oc['underlying']} {buy_leg['strike']} PE @ ₹{buy_leg['pe_ltp']} (Δ={buy_leg['pe_delta']})",
            f"SELL 1x {oc['underlying']} {sell_leg['strike']} PE @ ₹{sell_leg['pe_ltp']} (Δ={sell_leg['pe_delta']})",
        ]
        strategy_name = "Bear Put Spread"
        breakeven = f"₹{buy_leg['strike'] - net_debit:.1f}"
        est_margin = round(max_loss + width * lot * 0.25, 2)
    elif "vol" in out_l or "breakout" in out_l:
        atm = chain[atm_idx]
        net_debit = round(atm["ce_ltp"] + atm["pe_ltp"], 2)
        max_loss = round(net_debit * lot, 2)
        legs = [
            f"BUY 1x {oc['underlying']} {atm['strike']} CE @ ₹{atm['ce_ltp']}",
            f"BUY 1x {oc['underlying']} {atm['strike']} PE @ ₹{atm['pe_ltp']}",
        ]
        strategy_name = "Long ATM Straddle"
        max_profit = "Unlimited (convex payoff)"
        breakeven = f"₹{atm['strike'] - net_debit:.1f} / ₹{atm['strike'] + net_debit:.1f}"
        est_margin = max_loss
    else:
        # Iron Condor (defined-risk neutral income)
        s_pe = chain[low_idx]
        b_pe = chain[wing_low]
        s_ce = chain[high_idx]
        b_ce = chain[wing_high]
        net_credit = round(
            max((s_pe["pe_ltp"] - b_pe["pe_ltp"]) + (s_ce["ce_ltp"] - b_ce["ce_ltp"]), 10.0),
            2,
        )
        wing_width = max(s_pe["strike"] - b_pe["strike"], b_ce["strike"] - s_ce["strike"], oc["strike_step"])
        max_profit = round(net_credit * lot, 2)
        max_loss = round(max((wing_width - net_credit) * lot, 1000.0), 2)
        legs = [
            f"SELL 1x {oc['underlying']} {s_pe['strike']} PE @ ₹{s_pe['pe_ltp']}",
            f"BUY 1x {oc['underlying']} {b_pe['strike']} PE @ ₹{b_pe['pe_ltp']}",
            f"SELL 1x {oc['underlying']} {s_ce['strike']} CE @ ₹{s_ce['ce_ltp']}",
            f"BUY 1x {oc['underlying']} {b_ce['strike']} CE @ ₹{b_ce['ce_ltp']}",
        ]
        strategy_name = "Iron Condor (Defined Risk)"
        breakeven = f"₹{s_pe['strike'] - net_credit:.1f} – ₹{s_ce['strike'] + net_credit:.1f}"
        est_margin = round(max_loss + 25_000.0, 2)

    return {
        "underlying": oc["underlying"],
        "spot_price": spot,
        "expiry_date": oc["expiry_date"],
        "pcr_oi": oc["pcr_oi"],
        "lot_size": lot,
        "strategy_name": strategy_name,
        "legs": legs,
        "max_profit_per_lot_inr": max_profit,
        "max_loss_per_lot_inr": max_loss,
        "breakeven": breakeven,
        "estimated_margin_per_lot_inr": est_margin,
        "data_source": oc["data_source"],
    }
