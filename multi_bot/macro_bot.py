"""
Bot Paralel 1: Macro ETF Trend Following (Donchian 25 — Validat In-Sample & Out-of-Sample).
Rulează All-Weather pe ETF-uri lichide decorrelate (aur, argint, obligațiuni, energie, USD, mărfuri)
indiferent de regimul SPY, pentru a capta trenduri macro atunci când piața de acțiuni este în BEARISH.
Zero Look-Ahead Bias: evaluează semnale exclusiv pe lumânări zilnice 1D complet închise.
"""

import warnings
warnings.filterwarnings("ignore")

from datetime import datetime
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import yfinance as yf

import config
from data_loader import _is_us_session_unclosed_today
from indicators import add_all_indicators
from multi_bot.ml_engine import BotMLEngine, extract_generic_features
from multi_bot.execution_engine import (
    IsolatedBotManager,
    load_bot_alert_map,
    save_bot_alert_map,
)

macro_manager = IsolatedBotManager("macro")
macro_ml = BotMLEngine(
    bot_id="macro",
    min_samples=int(config.MACRO_ML_MIN_SAMPLES),
    min_oos_auc=float(config.MACRO_ML_MIN_OOS_AUC),
    min_confidence=float(config.MACRO_ML_MIN_CONFIDENCE),
)


def fetch_macro_data(ticker: str, period: str = "5y", spy_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Descarcă lumânări zilnice închise pentru un ETF Macro și calculează indicatorii cauzali."""
    df = yf.download(ticker, period=period, progress=False, auto_adjust=True)
    if df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    expected = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    df = df[expected].dropna(subset=["Open", "High", "Low", "Close"]).sort_index()
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)

    unclosed_today, today_et = _is_us_session_unclosed_today()
    if unclosed_today and len(df) > 1:
        if pd.Timestamp(df.index[-1]).date() >= today_et:
            df = df.iloc[:-1]

    if len(df) < 120:
        return pd.DataFrame()

    df = add_all_indicators(df, spy_df=spy_df)
    donch_n = int(config.MACRO_DONCHIAN_PERIOD)
    df["SMA_100"] = df["Close"].rolling(100).mean()
    df[f"Donchian_{donch_n}"] = df["High"].shift(1).rolling(donch_n).max()
    df["ROC_60"] = df["Close"].pct_change(60) * 100.0
    return df


def _get_macro_closed_ema20(symbol: str) -> float:
    df = fetch_macro_data(symbol, period="6mo")
    if df.empty or "EMA_20" not in df.columns:
        return 0.0
    val = float(df["EMA_20"].iloc[-1])
    return val if (not np.isnan(val) and val > 0) else 0.0


def _evaluate_macro_bar(
    ticker: str,
    df: pd.DataFrame,
    idx: int,
    use_ml: bool = False,
    ml_backtest_mode: bool = False,
) -> Optional[Dict]:
    """Evaluează cauzal semnalul Donchian 25 pe bara închisă `idx`."""
    donch_col = f"Donchian_{int(config.MACRO_DONCHIAN_PERIOD)}"
    b = df.iloc[idx]
    cl = float(b["Close"])
    op = float(b["Open"])
    s50 = float(b.get("SMA_50", np.nan))
    s100 = float(b.get("SMA_100", np.nan))
    e20 = float(b.get("EMA_20", np.nan))
    atr = float(b.get("ATR_14", np.nan))
    atr_pct = float(b.get("ATR_Pct", 2.0))
    donch = float(b.get(donch_col, np.nan))
    vol = float(b.get("Volume", 0.0))
    vsma = float(b.get("Volume_SMA_20", 0.0))
    rsi14 = float(b.get("RSI_14", 50.0))
    roc60 = float(b.get("ROC_60", 0.0))
    sl50 = float(b.get("SMA_50_Slope", 0.0))
    sw_low10 = float(b.get("Swing_Low_10_All", float(b["Low"])))

    if any(np.isnan(x) for x in (s50, s100, e20, atr, donch)) or atr <= 0 or vsma <= 0 or e20 <= 0:
        return None
    if not (cl > s50 and s50 > s100 and sl50 > 0 and roc60 >= float(config.MACRO_MIN_ROC60)):
        return None
    if not (cl > donch and cl > op and vol >= float(config.MACRO_VOL_MULT) * vsma):
        return None
    if not (float(config.MACRO_RSI_MIN) <= rsi14 <= float(config.MACRO_RSI_MAX)):
        return None
    if ((cl - e20) / e20) > float(config.MACRO_MAX_EXT_EMA20):
        return None

    sl = round(min(sw_low10, cl - float(config.MACRO_ATR_MULTIPLIER) * atr), 2)
    dist = (cl - sl) / cl
    if dist < float(config.MACRO_MIN_SL_PCT) or dist > float(config.MACRO_MAX_SL_PCT):
        return None

    sig_dt = pd.Timestamp(df.index[idx])
    ml_conf = 0.0
    if use_ml and macro_ml.has_predictive_edge:
        if ml_backtest_mode:
            key = f"{sig_dt.strftime('%Y-%m-%d')}_{ticker}_{cl:.2f}"
            ml_conf, ok_ml = macro_ml.predict_for_backtest(key)
        else:
            ml_conf, ok_ml = macro_ml.predict(b, roc_col="ROC_60", donch_col=donch_col)
        if not ok_ml:
            return None

    score = roc60 / max(0.5, atr_pct)
    return {
        "ticker": ticker,
        "group": config.MACRO_GROUP_MAP.get(ticker, "OTHER"),
        "setup_type": f"MACRO_DONCHIAN_{int(config.MACRO_DONCHIAN_PERIOD)}",
        "signal_date": sig_dt.strftime("%Y-%m-%d"),
        "signal_close": round(cl, 2),
        "entry_price": round(cl, 2),
        "stop_loss": sl,
        "score": round(score, 3),
        "ml_confidence": ml_conf,
        "reason": f"Donchian {int(config.MACRO_DONCHIAN_PERIOD)} BO (${donch:.2f}), ROC60 {roc60:+.1f}%, Vol {vol/vsma:.2f}x",
    }


def analyze_macro_ticker(ticker: str, df: pd.DataFrame, total_capital: float) -> Dict:
    """Evaluează un ETF Macro pentru scanarea live."""
    if df.empty or len(df) < 115:
        return {"ticker": ticker, "action": "NO_TRADE", "reason": "Date insuficiente"}
    in_cd, cd_msg = macro_manager.is_in_cooldown(ticker)
    if in_cd:
        return {"ticker": ticker, "action": "NO_TRADE", "reason": cd_msg}

    sig = _evaluate_macro_bar(ticker, df, len(df) - 1, use_ml=True, ml_backtest_mode=False)
    if not sig:
        b = df.iloc[-1]
        roc60 = float(b.get("ROC_60", 0.0))
        rsi = float(b.get("RSI_14", 50.0))
        return {"ticker": ticker, "action": "NO_TRADE", "reason": f"ROC60={roc60:+.1f}%, RSI={rsi:.1f}"}

    rps = sig["entry_price"] - sig["stop_loss"]
    tp1 = round(sig["entry_price"] + float(config.MACRO_TP1_RR) * rps, 2)
    tp2 = round(sig["entry_price"] + float(config.MACRO_TP2_RR) * rps, 2)
    sizing = macro_manager.calculate_position_size(sig["entry_price"], sig["stop_loss"], total_capital, ticker)
    if sizing["shares"] <= 0:
        return {"ticker": ticker, "action": "NO_TRADE", "reason": "Sizing sub pragul minim"}

    sig.update({
        "action": "BUY",
        "tp1": tp1,
        "tp2": tp2,
        "shares": sizing["shares"],
        "position_cost": sizing["position_cost"],
    })
    return sig


def run_macro_backtest(
    start_date: str = "2025-01-01",
    end_date: str = "2026-12-31",
    initial_capital: float = 1000.0,
    use_ml: bool = False,
    data_cache: Optional[Dict[str, pd.DataFrame]] = None,
) -> Dict:
    """Backtest de portofoliu Zero Look-Ahead (`t -> t+1`) cu costuri reale și metrici complete."""
    if data_cache is None:
        data_cache = {}
        for tk in config.MACRO_UNIVERSE:
            df = fetch_macro_data(tk, period="5y")
            if not df.empty:
                data_cache[tk] = df

    ts_start, ts_end = pd.Timestamp(start_date), pd.Timestamp(end_date)
    all_dates = sorted({d for df in data_cache.values() for d in df.index[110:] if ts_start <= d <= ts_end})
    if not all_dates:
        return {"error": "Date insuficiente"}

    cash = float(initial_capital)
    open_pos: Dict[str, Dict] = {}
    pending: List[Dict] = []
    closed: List[Dict] = []
    eq_curve: List[float] = [float(initial_capital)]

    cost_pct = float(config.MACRO_BACKTEST_COST_PCT)
    comm = float(config.MACRO_BACKTEST_COMM_USD)
    risk_pct = float(config.MACRO_RISK_PER_TRADE)
    max_open = int(config.MACRO_MAX_OPEN_POSITIONS)
    max_tot = int(config.MACRO_MAX_TOTAL_POSITIONS)
    max_single = float(config.MACRO_MAX_SINGLE_POSITION_PCT)
    min_alloc = float(config.MACRO_MIN_POSITION_ALLOC_PCT)
    max_per_grp = int(config.MACRO_MAX_PER_GROUP)
    tp1_rr = float(config.MACRO_TP1_RR)
    tp2_rr = float(config.MACRO_TP2_RR)
    tp1_pct = float(config.MACRO_TP1_EXIT_PERCENT)
    be_buf = float(config.MACRO_BE_BUFFER_PCT)
    trail_buf = float(config.MACRO_TRAIL_BUFFER_PCT)

    for date in all_dates:
        if pending:
            ar = sum(1 for p in open_pos.values() if not p["tp1_hit"])
            teq = cash + sum(p["rem"] * p["lc"] for p in open_pos.values())
            for sig in pending:
                if ar >= max_open or len(open_pos) >= max_tot:
                    break
                tk = sig["ticker"]
                if tk in open_pos or date not in data_cache[tk].index:
                    continue
                grp = config.MACRO_GROUP_MAP.get(tk, "OTHER")
                if sum(1 for k in open_pos if config.MACRO_GROUP_MAP.get(k, "OTHER") == grp) >= max_per_grp:
                    continue
                b = data_cache[tk].loc[date]
                op = float(b["Open"])
                if op > sig["signal_close"] * (1.0 + float(config.MACRO_MAX_ENTRY_GAP_PCT)):
                    continue
                if op <= sig["stop_loss"] * 1.005:
                    continue
                ef = op * (1.0 + cost_pct)
                rps = ef - sig["stop_loss"]
                if rps <= 0:
                    continue
                sh = min((teq * risk_pct) / rps, (teq * max_single) / ef)
                sh = round(sh, 4)
                cost = sh * ef + comm
                if sh <= 0 or cost > cash or cost < teq * min_alloc:
                    continue
                cash -= cost
                open_pos[tk] = {
                    "ep": ef, "lc": ef, "sl": sig["stop_loss"], "ir": rps,
                    "tp1": ef + tp1_rr * rps, "tp2": ef + tp2_rr * rps,
                    "tot": sh, "rem": sh, "tp1_hit": False, "ed": date, "sd": sig["signal_date"],
                }
                ar += 1
            pending = []

        for tk in list(open_pos.keys()):
            p = open_pos[tk]
            if date not in data_cache[tk].index:
                continue
            b = data_cache[tk].loc[date]
            op, hi, lo, cl = float(b["Open"]), float(b["High"]), float(b["Low"]), float(b["Close"])
            ema20 = float(b.get("EMA_20", cl))
            p["lc"] = cl

            if lo <= p["sl"]:
                rex = min(p["sl"], op) if date > p["ed"] else p["sl"]
                ex = rex * (1.0 - cost_pct)
                proc = ex * p["rem"] - comm
                cash += proc
                closed.append({
                    "ticker": tk, "signal_date": p["sd"], "entry_date": p["ed"],
                    "pnl": proc - p["ep"] * p["rem"],
                    "r": ((ex - p["ep"]) / p["ir"]) * (p["rem"] / p["tot"]),
                })
                del open_pos[tk]
                continue

            if (not p["tp1_hit"]) and hi >= p["tp1"]:
                p["tp1_hit"] = True
                esh = round(p["tot"] * tp1_pct, 4)
                ex = p["tp1"] * (1.0 - cost_pct * 0.5)
                proc = ex * esh - comm
                cash += proc
                p["rem"] = round(p["tot"] - esh, 4)
                p["sl"] = p["ep"] * (1.0 + be_buf)
                closed.append({
                    "ticker": tk, "signal_date": p["sd"], "entry_date": p["ed"],
                    "pnl": proc - p["ep"] * esh,
                    "r": ((ex - p["ep"]) / p["ir"]) * tp1_pct,
                })
            elif p["tp1_hit"] and hi >= p["tp2"]:
                ex = p["tp2"] * (1.0 - cost_pct * 0.5)
                proc = ex * p["rem"] - comm
                cash += proc
                closed.append({
                    "ticker": tk, "signal_date": p["sd"], "entry_date": p["ed"],
                    "pnl": proc - p["ep"] * p["rem"],
                    "r": ((ex - p["ep"]) / p["ir"]) * (p["rem"] / p["tot"]),
                })
                del open_pos[tk]
                continue

            if p["tp1_hit"] and not np.isnan(ema20) and ema20 > 0:
                nsl = ema20 * (1.0 - trail_buf)
                if nsl > p["sl"] and nsl < cl * 0.995:
                    p["sl"] = nsl

        if sum(1 for p in open_pos.values() if not p["tp1_hit"]) < max_open and len(open_pos) < max_tot:
            cands = []
            for tk, df in data_cache.items():
                if tk in open_pos or date not in df.index:
                    continue
                loc = df.index.get_loc(date)
                if not isinstance(loc, (slice, np.ndarray)) and int(loc) >= 110:
                    sg = _evaluate_macro_bar(tk, df, int(loc), use_ml=use_ml, ml_backtest_mode=True)
                    if sg:
                        cands.append(sg)
            cands.sort(key=lambda x: x["score"], reverse=True)
            pending = cands[:max_open]

        eq_curve.append(cash + sum(p["rem"] * p["lc"] for p in open_pos.values()))

    eq_s = pd.Series(eq_curve, dtype=float)
    ret_pct = (eq_s.iloc[-1] - initial_capital) / initial_capital * 100.0
    max_dd = abs(float(((eq_s - eq_s.cummax()) / eq_s.cummax().replace(0, np.nan)).min())) * 100.0
    rets = eq_s.pct_change().dropna()
    sharpe = float(rets.mean() / rets.std() * np.sqrt(252)) if len(rets) > 10 and rets.std() > 0 else 0.0
    dn = rets[rets < 0]
    sortino = float(rets.mean() / dn.std() * np.sqrt(252)) if len(dn) > 2 and dn.std() > 0 else sharpe

    if closed:
        dfc = pd.DataFrame(closed)
        pg = dfc.groupby(["ticker", "entry_date"]).agg({"pnl": "sum", "r": "sum"})
        n_pos = len(pg)
        wr = float((pg["pnl"] > 0).mean() * 100.0)
        gp = float(pg[pg["pnl"] > 0]["pnl"].sum())
        gl = float(abs(pg[pg["pnl"] <= 0]["pnl"].sum()))
        pf = gp / gl if gl > 0 else (99.0 if gp > 0 else 0.0)
        exp_r = float(pg["r"].mean())
    else:
        n_pos, wr, pf, exp_r = 0, 0.0, 0.0, 0.0

    return {
        "bot": "MACRO_ETF",
        "start_date": start_date,
        "end_date": end_date,
        "total_return_pct": round(ret_pct, 2),
        "max_drawdown_pct": round(max_dd, 2),
        "profit_factor": round(pf, 2),
        "sharpe_ratio": round(sharpe, 2),
        "sortino_ratio": round(sortino, 2),
        "total_positions": n_pos,
        "total_trades": len(closed),
        "win_rate_pct": round(wr, 1),
        "expectancy_r": round(exp_r, 2),
    }


def _generate_macro_ml_samples(data_cache: Dict[str, pd.DataFrame]) -> List[Tuple[pd.Timestamp, str, List[float], int]]:
    """Generează eșantioane single-asset cauzale (features de pe `signal_date` -> PnL net > 0)."""
    donch_col = f"Donchian_{int(config.MACRO_DONCHIAN_PERIOD)}"
    cost_pct = float(config.MACRO_BACKTEST_COST_PCT)
    tp1_rr = float(config.MACRO_TP1_RR)
    tp2_rr = float(config.MACRO_TP2_RR)
    tp1_pct = float(config.MACRO_TP1_EXIT_PERCENT)
    be_buf = float(config.MACRO_BE_BUFFER_PCT)
    trail_buf = float(config.MACRO_TRAIL_BUFFER_PCT)

    samples = []
    for tk, df in data_cache.items():
        i = 110
        while i < len(df) - 2:
            sg = _evaluate_macro_bar(tk, df, i, use_ml=False)
            if sg is None:
                i += 1
                continue
            b_next = df.iloc[i + 1]
            op = float(b_next["Open"])
            if op > sg["signal_close"] * (1.0 + float(config.MACRO_MAX_ENTRY_GAP_PCT)) or op <= sg["stop_loss"] * 1.005:
                i += 1
                continue
            feats = extract_generic_features(df.iloc[i], roc_col="ROC_60", donch_col=donch_col)
            if feats is None:
                i += 1
                continue

            ef = op * (1.0 + cost_pct)
            rps = ef - sg["stop_loss"]
            sl = sg["stop_loss"]
            tp1 = ef + tp1_rr * rps
            tp2 = ef + tp2_rr * rps
            tp1_hit = False
            pnl_r = 0.0
            exit_idx = i + 1

            for j in range(i + 1, min(len(df), i + 90)):
                bj = df.iloc[j]
                oj, hj, lj, cj = float(bj["Open"]), float(bj["High"]), float(bj["Low"]), float(bj["Close"])
                ema20 = float(bj.get("EMA_20", cj))
                if lj <= sl:
                    rex = min(sl, oj) if j > i + 1 else sl
                    ex = rex * (1.0 - cost_pct)
                    rem_w = (1.0 - tp1_pct) if tp1_hit else 1.0
                    pnl_r += ((ex - ef) / rps) * rem_w
                    exit_idx = j
                    break
                if (not tp1_hit) and hj >= tp1:
                    tp1_hit = True
                    pnl_r += ((tp1 * (1.0 - cost_pct * 0.5) - ef) / rps) * tp1_pct
                    sl = ef * (1.0 + be_buf)
                elif tp1_hit and hj >= tp2:
                    pnl_r += ((tp2 * (1.0 - cost_pct * 0.5) - ef) / rps) * (1.0 - tp1_pct)
                    exit_idx = j
                    break
                if tp1_hit and ema20 > 0:
                    nsl = ema20 * (1.0 - trail_buf)
                    if nsl > sl and nsl < cj * 0.995:
                        sl = nsl
                exit_idx = j

            sig_ts = pd.Timestamp(df.index[i])
            key = f"{sig_ts.strftime('%Y-%m-%d')}_{tk}_{float(df.iloc[i]['Close']):.2f}"
            samples.append((sig_ts, key, feats, 1 if pnl_r > 0 else 0))
            i = max(i + 1, exit_idx + 1)
    return samples


def ensure_macro_ml_ready(max_age_days: int = 7, data_cache: Optional[Dict[str, pd.DataFrame]] = None) -> BotMLEngine:
    global macro_ml
    if not macro_ml.needs_training(max_age_days=max_age_days):
        return macro_ml
    if data_cache is None:
        data_cache = {}
        for tk in config.MACRO_UNIVERSE:
            df = fetch_macro_data(tk, period="5y")
            if not df.empty:
                data_cache[tk] = df
    samples = _generate_macro_ml_samples(data_cache)
    macro_ml.train_from_samples(samples)
    return macro_ml


def run_macro_position_check(trader) -> List[Dict]:
    """Verifică pozițiile active Macro ETF (SL / TP1 / TP2 / Trailing EMA 20)."""
    return macro_manager.manage_positions(trader, closed_ema20_fn=_get_macro_closed_ema20)


def run_macro_scan(trader) -> int:
    """Execută scanarea autonomă Macro ETF (All-Weather, exclusiv când bursa SUA e deschisă)."""
    now_str = datetime.now().strftime("%H:%M:%S")
    ensure_macro_ml_ready(max_age_days=7)
    macro_manager.sync_closed_trades(trader)
    macro_manager.manage_positions(trader, closed_ema20_fn=_get_macro_closed_ema20)

    # Nu plasăm ordine DAY noi când bursa SUA este închisă
    if getattr(trader, "is_connected", False) and getattr(trader, "client", None):
        try:
            clock = trader._api_call(trader.client.get_clock)
            if not clock.is_open:
                return 0
            open_buf = 30 + int(getattr(config, "MARKET_OPEN_BUFFER_MINUTES", 15))
            if clock.timestamp.hour == 9 and clock.timestamp.minute < open_buf:
                return 0
        except Exception:
            return 0

    ks_hit, ks_msg = macro_manager.check_kill_switch(trader)
    if ks_hit:
        print(f"[{now_str}] {ks_msg}")
        return 0

    summary = macro_manager.get_portfolio_summary(trader)
    capital = float(summary["portfolio_value"])
    open_syms = {p["symbol"] for p in macro_manager.get_open_positions(trader)} | {
        macro_manager.norm_symbol(o.symbol) for o in macro_manager.get_open_buy_orders(trader)
    }

    candidates = []
    for tk in config.MACRO_UNIVERSE:
        if tk in open_syms:
            continue
        try:
            df = fetch_macro_data(tk, period="2y")
            res = analyze_macro_ticker(tk, df, capital)
            if res.get("action") == "BUY":
                candidates.append(res)
        except Exception:
            continue

    if not candidates:
        print(f"[{now_str}] 🏛️ [MACRO ETF] Niciun breakout Donchian 25 nou azi (Buget: ${capital:,.2f}).")
        return 0

    candidates.sort(key=lambda x: x["score"], reverse=True)
    alerted = load_bot_alert_map("alerted_macro")
    placed = 0
    for sig in candidates:
        tk = sig["ticker"]
        sd = sig["signal_date"]
        if alerted.get(tk) == sd:
            continue
        if config.AUTO_TRADE:
            order = macro_manager.place_entry_order(trader, sig)
            if order is not None:
                alerted[tk] = sd
                save_bot_alert_map("alerted_macro", alerted)
                placed += 1
        else:
            from notifier import send_telegram_message
            send_telegram_message(
                f"🏛️ *[MACRO ETF] SEMNAL BUY:* `{tk}` @ `${sig['entry_price']:.2f}` | "
                f"SL `${sig['stop_loss']:.2f}` | TP1 `${sig['tp1']:.2f}` | TP2 `${sig['tp2']:.2f}`\n"
                f"_{sig['reason']}_"
            )
            alerted[tk] = sd
            save_bot_alert_map("alerted_macro", alerted)
            placed += 1
    return placed
