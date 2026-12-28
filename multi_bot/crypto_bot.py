"""
Bot Paralel 2: Crypto 24/7 Time-Series Momentum (Donchian 15 + PAXG/USD Gold Hedge).
Validat In-Sample & Out-of-Sample cu cost real de 0.25%/sens (0.50% round-trip).
Zero Look-Ahead Bias: evaluează semnale exclusiv pe lumânări zilnice 00:00 UTC complet închise.
Regim:
  - CRYPTO_BULL: BTC/USD Close > SMA 200 și Close > EMA 50 (toate cele 8 perechi eligibile)
  - CRYPTO_DEFENSIVE_PAXG_ONLY: BTC sub medii -> blochează altcoin-urile; doar PAXG/USD (aur tokenizat) poate trenda.
"""

import warnings
warnings.filterwarnings("ignore")

from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import yfinance as yf

import config
from indicators import add_all_indicators
from multi_bot.ml_engine import BotMLEngine, extract_generic_features
from multi_bot.execution_engine import (
    IsolatedBotManager,
    load_bot_alert_map,
    save_bot_alert_map,
    round_crypto_price,
)

crypto_manager = IsolatedBotManager("crypto")
crypto_ml = BotMLEngine(
    bot_id="crypto",
    min_samples=int(config.CRYPTO_ML_MIN_SAMPLES),
    min_oos_auc=float(config.CRYPTO_ML_MIN_OOS_AUC),
    min_confidence=float(config.CRYPTO_ML_MIN_CONFIDENCE),
)


def fetch_crypto_data(symbol: str, period: str = "5y") -> pd.DataFrame:
    """Descarcă lumânări zilnice UTC închise (elimină bara zilei UTC curente)."""
    sym_norm = config.normalize_crypto_symbol(symbol)
    yf_sym = config.CRYPTO_YF_MAP.get(sym_norm)
    if not yf_sym:
        return pd.DataFrame()

    df = yf.download(yf_sym, period=period, progress=False, auto_adjust=True)
    if df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    expected = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    df = df[expected].dropna(subset=["Open", "High", "Low", "Close"]).sort_index()
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_convert(None) if str(df.index.tz) != "UTC" else df.index.tz_localize(None)

    today_utc = datetime.now(timezone.utc).date()
    if len(df) > 1 and pd.Timestamp(df.index[-1]).date() >= today_utc:
        df = df.iloc[:-1]

    if len(df) < 210:
        return pd.DataFrame()

    df = add_all_indicators(df)
    donch_n = int(config.CRYPTO_DONCHIAN_PERIOD)
    df["SMA_100"] = df["Close"].rolling(100).mean()
    df["EMA_50"] = df["Close"].ewm(span=50, adjust=False).mean()
    df[f"Donchian_{donch_n}"] = df["High"].shift(1).rolling(donch_n).max()
    df["ROC_30"] = df["Close"].pct_change(30) * 100.0
    return df


def _get_crypto_closed_ema20(symbol: str) -> float:
    df = fetch_crypto_data(symbol, period="1y")
    if df.empty or "EMA_20" not in df.columns:
        return 0.0
    val = float(df["EMA_20"].iloc[-1])
    return val if (not np.isnan(val) and val > 0) else 0.0


def get_crypto_market_regime(btc_df: Optional[pd.DataFrame] = None) -> Dict:
    """Evaluează regimul pieței Crypto strict pe lumânarea zilnică UTC închisă a BTC/USD."""
    if btc_df is None:
        btc_df = fetch_crypto_data("BTC/USD", period="2y")
    if btc_df.empty or len(btc_df) < 205:
        return {"regime": "CRYPTO_DEFENSIVE_PAXG_ONLY", "btc_bullish": False, "btc_price": 0.0, "btc_ema50": 0.0, "btc_sma200": 0.0}

    b = btc_df.iloc[-1]
    cl = float(b["Close"])
    e50 = float(b.get("EMA_50", np.nan))
    s200 = float(b.get("SMA_200", np.nan))
    btc_bull = (not np.isnan(e50)) and (not np.isnan(s200)) and (cl > s200) and (cl > e50)
    return {
        "regime": "CRYPTO_BULL" if btc_bull else "CRYPTO_DEFENSIVE_PAXG_ONLY",
        "btc_bullish": bool(btc_bull),
        "btc_price": round(cl, 2),
        "btc_ema50": round(e50, 2) if not np.isnan(e50) else 0.0,
        "btc_sma200": round(s200, 2) if not np.isnan(s200) else 0.0,
        "as_of": pd.Timestamp(btc_df.index[-1]).strftime("%Y-%m-%d"),
    }


def _evaluate_crypto_bar(
    symbol: str,
    df: pd.DataFrame,
    idx: int,
    btc_df: Optional[pd.DataFrame],
    use_ml: bool = False,
    ml_backtest_mode: bool = False,
) -> Optional[Dict]:
    """Evaluează cauzal semnalul TSM Donchian 15 pe lumânarea UTC închisă `idx`."""
    sym = config.normalize_crypto_symbol(symbol)
    donch_col = f"Donchian_{int(config.CRYPTO_DONCHIAN_PERIOD)}"
    b = df.iloc[idx]
    sig_dt = pd.Timestamp(df.index[idx])

    # Filtru de regim BTC/USD (PAXG/USD este exceptat — aur tokenizat 24/7)
    if sym not in config.CRYPTO_EXEMPT_BTC_GATE:
        if btc_df is None or sig_dt not in btc_df.index:
            return None
        bb = btc_df.loc[sig_dt]
        if isinstance(bb, pd.DataFrame):
            bb = bb.iloc[0]
        bc, b_s200, b_e50 = float(bb["Close"]), float(bb.get("SMA_200", np.nan)), float(bb.get("EMA_50", np.nan))
        if np.isnan(b_s200) or np.isnan(b_e50) or not (bc > b_s200 and bc > b_e50):
            return None

    cl = float(b["Close"])
    op = float(b["Open"])
    s50 = float(b.get("SMA_50", np.nan))
    s100 = float(b.get("SMA_100", np.nan))
    e20 = float(b.get("EMA_20", np.nan))
    e50 = float(b.get("EMA_50", np.nan))
    atr = float(b.get("ATR_14", np.nan))
    atr_pct = float(b.get("ATR_Pct", 5.0))
    donch = float(b.get(donch_col, np.nan))
    vol = float(b.get("Volume", 0.0))
    vsma = float(b.get("Volume_SMA_20", 0.0))
    rsi14 = float(b.get("RSI_14", 50.0))
    roc30 = float(b.get("ROC_30", 0.0))
    sw_low10 = float(b.get("Swing_Low_10_All", float(b["Low"])))

    if any(np.isnan(x) for x in (s50, s100, e20, e50, atr, donch)) or atr <= 0 or vsma <= 0 or e20 <= 0:
        return None
    if atr_pct > float(config.CRYPTO_MAX_ATR_PCT):
        return None
    if not (cl > s50 and s50 > s100 and e20 > e50 and roc30 > float(config.CRYPTO_MIN_ROC30)):
        return None
    if not (cl > donch and cl > op and vol >= float(config.CRYPTO_VOL_MULT) * vsma):
        return None
    if not (float(config.CRYPTO_RSI_MIN) <= rsi14 <= float(config.CRYPTO_RSI_MAX)):
        return None
    if ((cl - e20) / e20) > float(config.CRYPTO_MAX_EXT_EMA20):
        return None

    sl = round_crypto_price(sym, min(sw_low10, cl - float(config.CRYPTO_ATR_MULTIPLIER) * atr))
    dist = (cl - sl) / cl
    if dist < float(config.CRYPTO_MIN_SL_PCT) or dist > float(config.CRYPTO_MAX_SL_PCT):
        return None

    ml_conf = 0.0
    if use_ml and crypto_ml.has_predictive_edge:
        if ml_backtest_mode:
            key = f"{sig_dt.strftime('%Y-%m-%d')}_{sym}_{cl:.4f}"
            ml_conf, ok_ml = crypto_ml.predict_for_backtest(key)
        else:
            ml_conf, ok_ml = crypto_ml.predict(b, roc_col="ROC_30", donch_col=donch_col)
        if not ok_ml:
            return None

    score = roc30 / max(0.8, atr_pct)
    tag = " [PAXG Gold Hedge]" if sym in config.CRYPTO_EXEMPT_BTC_GATE else ""
    return {
        "ticker": sym,
        "setup_type": f"CRYPTO_TSM_DONCHIAN_{int(config.CRYPTO_DONCHIAN_PERIOD)}",
        "signal_date": sig_dt.strftime("%Y-%m-%d"),
        "signal_close": round_crypto_price(sym, cl),
        "entry_price": round_crypto_price(sym, cl),
        "stop_loss": sl,
        "score": round(score, 3),
        "ml_confidence": ml_conf,
        "reason": f"TSM Donchian {int(config.CRYPTO_DONCHIAN_PERIOD)} BO (${donch:.2f}), ROC30 {roc30:+.1f}%, Vol {vol/vsma:.2f}x{tag}",
    }


def analyze_crypto_ticker(symbol: str, df: pd.DataFrame, btc_df: pd.DataFrame, total_capital: float) -> Dict:
    sym = config.normalize_crypto_symbol(symbol)
    if df.empty or len(df) < 210:
        return {"ticker": sym, "action": "NO_TRADE", "reason": "Date insuficiente"}
    in_cd, cd_msg = crypto_manager.is_in_cooldown(sym)
    if in_cd:
        return {"ticker": sym, "action": "NO_TRADE", "reason": cd_msg}

    sig = _evaluate_crypto_bar(sym, df, len(df) - 1, btc_df=btc_df, use_ml=True, ml_backtest_mode=False)
    if not sig:
        b = df.iloc[-1]
        roc30 = float(b.get("ROC_30", 0.0))
        rsi = float(b.get("RSI_14", 50.0))
        return {"ticker": sym, "action": "NO_TRADE", "reason": f"ROC30={roc30:+.1f}%, RSI={rsi:.1f}"}

    rps = sig["entry_price"] - sig["stop_loss"]
    tp1 = round_crypto_price(sym, sig["entry_price"] + float(config.CRYPTO_TP1_RR) * rps)
    tp2 = round_crypto_price(sym, sig["entry_price"] + float(config.CRYPTO_TP2_RR) * rps)
    sizing = crypto_manager.calculate_position_size(sig["entry_price"], sig["stop_loss"], total_capital, sym)
    if sizing["shares"] <= 0:
        return {"ticker": sym, "action": "NO_TRADE", "reason": "Sizing sub pragul minim"}

    sig.update({
        "action": "BUY",
        "tp1": tp1,
        "tp2": tp2,
        "shares": sizing["shares"],
        "position_cost": sizing["position_cost"],
    })
    return sig


def run_crypto_backtest(
    start_date: str = "2025-01-01",
    end_date: str = "2026-12-31",
    initial_capital: float = 1000.0,
    use_ml: bool = False,
    data_cache: Optional[Dict[str, pd.DataFrame]] = None,
) -> Dict:
    """Backtest 24/7 Zero Look-Ahead (`t -> t+1`) cu cost real Crypto 0.25%/sens."""
    if data_cache is None:
        data_cache = {}
        for sym in config.CRYPTO_UNIVERSE:
            df = fetch_crypto_data(sym, period="5y")
            if not df.empty:
                data_cache[sym] = df

    btc_df = data_cache.get("BTC/USD")
    ts_start, ts_end = pd.Timestamp(start_date), pd.Timestamp(end_date)
    all_dates = sorted({d for df in data_cache.values() for d in df.index[205:] if ts_start <= d <= ts_end})
    if not all_dates:
        return {"error": "Date insuficiente"}

    cash = float(initial_capital)
    open_pos: Dict[str, Dict] = {}
    pending: List[Dict] = []
    closed: List[Dict] = []
    eq_curve: List[float] = [float(initial_capital)]

    cost_pct = float(config.CRYPTO_BACKTEST_COST_PCT)
    risk_pct = float(config.CRYPTO_RISK_PER_TRADE)
    max_open = int(config.CRYPTO_MAX_OPEN_POSITIONS)
    max_tot = int(config.CRYPTO_MAX_TOTAL_POSITIONS)
    max_single = float(config.CRYPTO_MAX_SINGLE_POSITION_PCT)
    min_alloc = float(config.CRYPTO_MIN_POSITION_ALLOC_PCT)
    tp1_rr = float(config.CRYPTO_TP1_RR)
    tp2_rr = float(config.CRYPTO_TP2_RR)
    tp1_pct = float(config.CRYPTO_TP1_EXIT_PERCENT)
    be_buf = float(config.CRYPTO_BE_BUFFER_PCT)
    trail_buf = float(config.CRYPTO_TRAIL_BUFFER_PCT)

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
                b = data_cache[tk].loc[date]
                op = float(b["Open"])
                if op > sig["signal_close"] * (1.0 + float(config.CRYPTO_MAX_ENTRY_GAP_PCT)):
                    continue
                if op <= sig["stop_loss"] * 1.005:
                    continue
                ef = op * (1.0 + cost_pct)
                rps = ef - sig["stop_loss"]
                if rps <= 0:
                    continue
                sh = min((teq * risk_pct) / rps, (teq * max_single) / ef)
                cost = sh * ef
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
                proc = ex * p["rem"]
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
                esh = p["tot"] * tp1_pct
                ex = p["tp1"] * (1.0 - cost_pct * 0.5)
                proc = ex * esh
                cash += proc
                p["rem"] -= esh
                p["sl"] = p["ep"] * (1.0 + be_buf)
                closed.append({
                    "ticker": tk, "signal_date": p["sd"], "entry_date": p["ed"],
                    "pnl": proc - p["ep"] * esh,
                    "r": ((ex - p["ep"]) / p["ir"]) * tp1_pct,
                })
            elif p["tp1_hit"] and hi >= p["tp2"]:
                ex = p["tp2"] * (1.0 - cost_pct * 0.5)
                proc = ex * p["rem"]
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
                if not isinstance(loc, (slice, np.ndarray)) and int(loc) >= 205:
                    sg = _evaluate_crypto_bar(tk, df, int(loc), btc_df=btc_df, use_ml=use_ml, ml_backtest_mode=True)
                    if sg:
                        cands.append(sg)
            cands.sort(key=lambda x: x["score"], reverse=True)
            pending = cands[:max_open]

        eq_curve.append(cash + sum(p["rem"] * p["lc"] for p in open_pos.values()))

    eq_s = pd.Series(eq_curve, dtype=float)
    ret_pct = (eq_s.iloc[-1] - initial_capital) / initial_capital * 100.0
    max_dd = abs(float(((eq_s - eq_s.cummax()) / eq_s.cummax().replace(0, np.nan)).min())) * 100.0
    rets = eq_s.pct_change().dropna()
    sharpe = float(rets.mean() / rets.std() * np.sqrt(365)) if len(rets) > 10 and rets.std() > 0 else 0.0
    dn = rets[rets < 0]
    sortino = float(rets.mean() / dn.std() * np.sqrt(365)) if len(dn) > 2 and dn.std() > 0 else sharpe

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
        "bot": "CRYPTO_24_7",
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


def _generate_crypto_ml_samples(data_cache: Dict[str, pd.DataFrame]) -> List[Tuple[pd.Timestamp, str, List[float], int]]:
    """Generează eșantioane single-asset cauzale (features de pe `signal_date` -> PnL net > 0)."""
    btc_df = data_cache.get("BTC/USD")
    donch_col = f"Donchian_{int(config.CRYPTO_DONCHIAN_PERIOD)}"
    cost_pct = float(config.CRYPTO_BACKTEST_COST_PCT)
    tp1_rr = float(config.CRYPTO_TP1_RR)
    tp2_rr = float(config.CRYPTO_TP2_RR)
    tp1_pct = float(config.CRYPTO_TP1_EXIT_PERCENT)
    be_buf = float(config.CRYPTO_BE_BUFFER_PCT)
    trail_buf = float(config.CRYPTO_TRAIL_BUFFER_PCT)

    samples = []
    for sym, df in data_cache.items():
        i = 205
        while i < len(df) - 2:
            sg = _evaluate_crypto_bar(sym, df, i, btc_df=btc_df, use_ml=False)
            if sg is None:
                i += 1
                continue
            b_next = df.iloc[i + 1]
            op = float(b_next["Open"])
            if op > sg["signal_close"] * (1.0 + float(config.CRYPTO_MAX_ENTRY_GAP_PCT)) or op <= sg["stop_loss"] * 1.005:
                i += 1
                continue
            feats = extract_generic_features(df.iloc[i], roc_col="ROC_30", donch_col=donch_col)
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

            for j in range(i + 1, min(len(df), i + 120)):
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
            key = f"{sig_ts.strftime('%Y-%m-%d')}_{sym}_{float(df.iloc[i]['Close']):.4f}"
            samples.append((sig_ts, key, feats, 1 if pnl_r > 0 else 0))
            i = max(i + 1, exit_idx + 1)
    return samples


def ensure_crypto_ml_ready(max_age_days: int = 7, data_cache: Optional[Dict[str, pd.DataFrame]] = None) -> BotMLEngine:
    global crypto_ml
    if not crypto_ml.needs_training(max_age_days=max_age_days):
        return crypto_ml
    if data_cache is None:
        data_cache = {}
        for sym in config.CRYPTO_UNIVERSE:
            df = fetch_crypto_data(sym, period="5y")
            if not df.empty:
                data_cache[sym] = df
    samples = _generate_crypto_ml_samples(data_cache)
    crypto_ml.train_from_samples(samples)
    return crypto_ml


def run_crypto_position_check(trader) -> List[Dict]:
    """Verifică pozițiile active Crypto 24/7 (SL / TP1 / TP2 / Trailing EMA 20)."""
    return crypto_manager.manage_positions(trader, closed_ema20_fn=_get_crypto_closed_ema20)


def run_crypto_scan(trader) -> int:
    """Execută scanarea autonomă Crypto 24/7 (BTC gate + excepție PAXG/USD)."""
    now_str = datetime.now().strftime("%H:%M:%S")
    ensure_crypto_ml_ready(max_age_days=7)
    crypto_manager.cancel_stale_orders(trader)
    crypto_manager.sync_closed_trades(trader)
    crypto_manager.manage_positions(trader, closed_ema20_fn=_get_crypto_closed_ema20)

    ks_hit, ks_msg = crypto_manager.check_kill_switch(trader)
    if ks_hit:
        print(f"[{now_str}] {ks_msg}")
        return 0

    summary = crypto_manager.get_portfolio_summary(trader)
    capital = float(summary["portfolio_value"])
    btc_df = fetch_crypto_data("BTC/USD", period="2y")
    reg = get_crypto_market_regime(btc_df)

    open_syms = {p["symbol"] for p in crypto_manager.get_open_positions(trader)} | {
        crypto_manager.norm_symbol(o.symbol) for o in crypto_manager.get_open_buy_orders(trader)
    }

    candidates = []
    for sym in config.CRYPTO_UNIVERSE:
        if sym in open_syms:
            continue
        if (not reg["btc_bullish"]) and (sym not in config.CRYPTO_EXEMPT_BTC_GATE):
            continue
        try:
            df = btc_df if sym == "BTC/USD" else fetch_crypto_data(sym, period="2y")
            res = analyze_crypto_ticker(sym, df, btc_df, capital)
            if res.get("action") == "BUY":
                candidates.append(res)
        except Exception:
            continue

    if not candidates:
        print(f"[{now_str}] 🪙 [CRYPTO 24/7] Regim: {reg['regime']} (BTC ${reg['btc_price']:,.0f}) | Niciun semnal nou (Buget: ${capital:,.2f}).")
        return 0

    candidates.sort(key=lambda x: x["score"], reverse=True)
    alerted = load_bot_alert_map("alerted_crypto")
    placed = 0
    for sig in candidates:
        sym = sig["ticker"]
        sd = sig["signal_date"]
        if alerted.get(sym) == sd:
            continue
        if config.AUTO_TRADE:
            order = crypto_manager.place_entry_order(trader, sig)
            if order is not None:
                alerted[sym] = sd
                save_bot_alert_map("alerted_crypto", alerted)
                placed += 1
        else:
            from notifier import send_telegram_message
            send_telegram_message(
                f"🪙 *[CRYPTO 24/7] SEMNAL BUY:* `{sym}` @ `${sig['entry_price']:.4f}` | "
                f"SL `${sig['stop_loss']:.4f}` | TP1 `${sig['tp1']:.4f}` | TP2 `${sig['tp2']:.4f}`\n"
                f"_{sig['reason']}_"
            )
            alerted[sym] = sd
            save_bot_alert_map("alerted_crypto", alerted)
            placed += 1
    return placed
