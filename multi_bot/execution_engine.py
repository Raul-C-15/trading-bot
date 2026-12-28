"""
Motor de execuție rezilientă, partajare virtuală de capital, Kill-Switch, Position Manager
și Jurnal/Cooldown complet izolat pentru boții paraleli (Macro ETF și Crypto 24/7).
Respectă toate regulile din backtest-risk-guard:
  - Idempotență (`client_order_id` determinist + verificare poziții/ordine deschise normalizate)
  - Retry cu Exponential Backoff & Timeout explicit (prin `AlpacaTrader._api_call`)
  - Kill-Switch automat pe pierdere zilnică & drawdown față de HWM-ul propriu
  - Ordine Limit cu Gap Guard (fără urmărirea oarbă a prețului cu ordine Market)
  - Anulare automată ordine Crypto neexecutate mai vechi de `CRYPTO_STALE_ORDER_HOURS`
"""

import warnings
warnings.filterwarnings("ignore")

import json
from pathlib import Path
from datetime import datetime, timedelta, timezone
from typing import Callable, Dict, List, Optional, Tuple, Any
import yfinance as yf
import config
from data_loader import _http_get_with_backoff, get_realtime_price

DATA_DIR = config.BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)
TELEGRAM_STATE_FILE = DATA_DIR / "telegram_state.json"


def _load_json(path: Path, default_value):
    if not path.exists():
        return default_value
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default_value


def _save_json(path: Path, payload):
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass


def compute_virtual_base_total(raw_equity: float) -> float:
    """Aceeași bază totală virtuală folosită în `bot_trader.py` pentru suma 60% + 20% + 20%."""
    budget_cap = float(getattr(config, "ACCOUNT_BUDGET_CAP", 0.0))
    capped_total = (
        budget_cap * 1.5
        if (budget_cap > 0 and raw_equity > budget_cap * 2.5)
        else raw_equity
    )
    return min(raw_equity, capped_total)


def round_crypto_qty(symbol: str, qty: float) -> float:
    sym = config.normalize_crypto_symbol(symbol)
    if sym.startswith("BTC/"):
        return round(float(qty), 6)
    if sym.startswith(("ETH/", "PAXG/", "BCH/")):
        return round(float(qty), 5)
    return round(float(qty), 4)


def round_crypto_price(symbol: str, price: float) -> float:
    if price >= 10.0:
        return round(float(price), 2)
    return round(float(price), 4)


def get_crypto_realtime_price(symbol: str) -> Optional[float]:
    """Preia ultimul preț live Crypto prin Alpaca Market Data v1beta3, cu fallback Yahoo."""
    sym_norm = config.normalize_crypto_symbol(symbol)
    if config.ALPACA_API_KEY and config.ALPACA_SECRET_KEY:
        url = "https://data.alpaca.markets/v1beta3/crypto/us/snapshots"
        headers = {
            "APCA-API-KEY-ID": config.ALPACA_API_KEY,
            "APCA-API-SECRET-KEY": config.ALPACA_SECRET_KEY,
        }
        res = _http_get_with_backoff(url, headers=headers, params={"symbols": sym_norm})
        if res is not None and res.status_code == 200:
            try:
                snaps = res.json().get("snapshots") or {}
                snap = snaps.get(sym_norm) or {}
                latest_trade = snap.get("latestTrade") or {}
                latest_quote = snap.get("latestQuote") or {}
                daily_bar = snap.get("dailyBar") or {}
                for cand in (
                    latest_trade.get("p"),
                    daily_bar.get("c"),
                    latest_quote.get("ap"),
                ):
                    if cand is not None and float(cand) > 0:
                        return float(cand)
            except Exception:
                pass

    # Fallback Yahoo Finance
    yf_sym = config.CRYPTO_YF_MAP.get(sym_norm)
    if yf_sym:
        try:
            df = yf.download(yf_sym, period="2d", interval="1h", progress=False, auto_adjust=True)
            if not df.empty:
                close_col = df["Close"]
                if hasattr(close_col, "iloc"):
                    val = close_col.iloc[-1]
                    if hasattr(val, "iloc"):
                        val = val.iloc[0]
                    if float(val) > 0:
                        return float(val)
        except Exception:
            pass
    return None


def get_asset_realtime_price(symbol: str, owner: str) -> Optional[float]:
    """Returnează prețul live potrivit pentru tipul de activ ('MACRO' sau 'CRYPTO')."""
    if owner == "CRYPTO":
        return get_crypto_realtime_price(symbol)
    p = get_realtime_price(symbol)
    if p is not None and p > 0:
        return p
    try:
        df = yf.download(symbol, period="2d", interval="1h", progress=False, auto_adjust=True)
        if not df.empty:
            val = df["Close"].iloc[-1]
            if hasattr(val, "iloc"):
                val = val.iloc[0]
            if float(val) > 0:
                return float(val)
    except Exception:
        pass
    return None


def load_bot_alert_map(bot_key: str) -> Dict[str, str]:
    """Citește dicționarul de deduplicare al botului paralel din `data/telegram_state.json`."""
    st = _load_json(TELEGRAM_STATE_FILE, {})
    m = st.get(bot_key, {})
    return dict(m) if isinstance(m, dict) else {}


def save_bot_alert_map(bot_key: str, alert_map: Dict[str, str]):
    """Actualizează atomic doar cheia botului paralel în `data/telegram_state.json`."""
    st = _load_json(TELEGRAM_STATE_FILE, {})
    st[bot_key] = dict(alert_map)
    _save_json(TELEGRAM_STATE_FILE, st)


class IsolatedBotManager:
    """Manager izolat de buget, risc, execuție, poziții și jurnal pentru `macro` sau `crypto`."""

    def __init__(self, bot_id: str):
        self.bot_id = bot_id.lower().strip()
        self.owner = self.bot_id.upper()  # 'MACRO' sau 'CRYPTO'
        self.label = "🏛️ [MACRO ETF]" if self.owner == "MACRO" else "🪙 [CRYPTO 24/7]"
        self.is_crypto = (self.owner == "CRYPTO")

        self.account_meta_file = DATA_DIR / f"{self.bot_id}_account_meta.json"
        self.positions_state_file = DATA_DIR / f"{self.bot_id}_positions_state.json"
        self.journal_file = DATA_DIR / f"{self.bot_id}_trade_journal.json"
        self.cooldown_file = DATA_DIR / f"{self.bot_id}_cooldown.json"

        # Încărcare parametri strict din config.py (fără hardcodări în logică)
        if self.owner == "MACRO":
            self.capital_weight = float(config.MACRO_CAPITAL_WEIGHT)
            self.risk_per_trade = float(config.MACRO_RISK_PER_TRADE)
            self.max_open_risk = int(config.MACRO_MAX_OPEN_POSITIONS)
            self.max_total_pos = int(config.MACRO_MAX_TOTAL_POSITIONS)
            self.max_single_pct = float(config.MACRO_MAX_SINGLE_POSITION_PCT)
            self.min_alloc_pct = float(config.MACRO_MIN_POSITION_ALLOC_PCT)
            self.min_cost_usd = float(config.MACRO_MIN_POSITION_COST_USD)
            self.min_rr = float(config.MACRO_MIN_RR)
            self.tp1_rr = float(config.MACRO_TP1_RR)
            self.tp2_rr = float(config.MACRO_TP2_RR)
            self.tp1_exit_pct = float(config.MACRO_TP1_EXIT_PERCENT)
            self.be_buf = float(config.MACRO_BE_BUFFER_PCT)
            self.trail_buf = float(config.MACRO_TRAIL_BUFFER_PCT)
            self.max_daily_loss_pct = float(config.MACRO_MAX_DAILY_LOSS_PCT)
            self.max_dd_pct = float(config.MACRO_MAX_DRAWDOWN_PCT)
            self.max_gap_pct = float(config.MACRO_MAX_ENTRY_GAP_PCT)
            self.limit_buf_pct = float(config.MACRO_LIMIT_SLIPPAGE_BUFFER_PCT)
        else:
            self.capital_weight = float(config.CRYPTO_CAPITAL_WEIGHT)
            self.risk_per_trade = float(config.CRYPTO_RISK_PER_TRADE)
            self.max_open_risk = int(config.CRYPTO_MAX_OPEN_POSITIONS)
            self.max_total_pos = int(config.CRYPTO_MAX_TOTAL_POSITIONS)
            self.max_single_pct = float(config.CRYPTO_MAX_SINGLE_POSITION_PCT)
            self.min_alloc_pct = float(config.CRYPTO_MIN_POSITION_ALLOC_PCT)
            self.min_cost_usd = float(config.CRYPTO_MIN_POSITION_COST_USD)
            self.min_rr = float(config.CRYPTO_MIN_RR)
            self.tp1_rr = float(config.CRYPTO_TP1_RR)
            self.tp2_rr = float(config.CRYPTO_TP2_RR)
            self.tp1_exit_pct = float(config.CRYPTO_TP1_EXIT_PERCENT)
            self.be_buf = float(config.CRYPTO_BE_BUFFER_PCT)
            self.trail_buf = float(config.CRYPTO_TRAIL_BUFFER_PCT)
            self.max_daily_loss_pct = float(config.CRYPTO_MAX_DAILY_LOSS_PCT)
            self.max_dd_pct = float(config.CRYPTO_MAX_DRAWDOWN_PCT)
            self.max_gap_pct = float(config.CRYPTO_MAX_ENTRY_GAP_PCT)
            self.limit_buf_pct = float(config.CRYPTO_LIMIT_SLIPPAGE_BUFFER_PCT)

    def norm_symbol(self, sym: str) -> str:
        if self.is_crypto:
            return config.normalize_crypto_symbol(sym)
        return str(sym or "").strip().upper()

    def _sum_journal_pnl(self) -> float:
        items = _load_json(self.journal_file, [])
        if not isinstance(items, list):
            return 0.0
        return round(sum(float(t.get("pnl", 0.0)) for t in items), 2)

    def get_portfolio_summary(self, trader) -> Dict:
        """Calculează bugetul virtual izolat, Cash-ul disponibil, HWM și Pierderea Zilnică."""
        if not getattr(trader, "is_connected", False) or not getattr(trader, "client", None):
            sim_cap = round(float(config.DEFAULT_SIMULATED_CAPITAL) * self.capital_weight, 2)
            return {
                "connected": False,
                "portfolio_value": sim_cap,
                "cash": sim_cap,
                "high_water_mark": sim_cap,
                "daily_change_pct": 0.0,
                "drawdown_pct": 0.0,
            }

        account = trader._api_call(trader.client.get_account)
        raw_equity = float(account.portfolio_value)
        raw_cash = float(account.cash)
        all_pos = trader.get_all_raw_positions()
        own_pos = [p for p in all_pos if config.classify_symbol_owner(p.symbol) == self.owner]

        own_unrealized = sum(float(getattr(p, "unrealized_pl", 0.0) or 0.0) for p in own_pos)
        own_mv = sum(
            abs(float(getattr(p, "market_value", float(p.qty) * float(p.current_price)) or 0.0))
            for p in own_pos
        )
        cur_journal_pnl = self._sum_journal_pnl()

        meta = _load_json(self.account_meta_file, {})
        today_str = datetime.now().strftime("%Y-%m-%d")
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        dirty = False

        if meta.get("account_number") != account.account_number or "baseline_bot_budget" not in meta:
            base_total = compute_virtual_base_total(raw_equity)
            baseline_budget = round(base_total * self.capital_weight, 2)
            meta = {
                "account_number": account.account_number,
                "bot_id": self.bot_id,
                "baseline_bot_budget": baseline_budget,
                "journal_baseline_pnl": cur_journal_pnl,
                "high_water_mark": baseline_budget,
                "daily_ref_date": today_str,
                "daily_start_equity": baseline_budget,
                "initialized_at": now_str,
                "updated_at": now_str,
            }
            dirty = True

        baseline_budget = float(meta["baseline_bot_budget"])
        journal_base = float(meta.get("journal_baseline_pnl", 0.0))
        eff_equity = round(max(25.0, baseline_budget + (cur_journal_pnl - journal_base) + own_unrealized), 2)
        eff_cash = round(max(0.0, min(raw_cash, eff_equity - own_mv)), 2)

        if meta.get("daily_ref_date") != today_str:
            meta["daily_ref_date"] = today_str
            meta["daily_start_equity"] = eff_equity
            dirty = True

        daily_start = float(meta.get("daily_start_equity", eff_equity))
        daily_chg_pct = ((eff_equity - daily_start) / daily_start * 100.0) if daily_start > 0 else 0.0

        prev_hwm = float(meta.get("high_water_mark", eff_equity))
        hwm = round(max(prev_hwm, eff_equity), 2)
        if hwm != prev_hwm:
            meta["high_water_mark"] = hwm
            meta["updated_at"] = now_str
            dirty = True

        if dirty:
            _save_json(self.account_meta_file, meta)

        dd_pct = round(((hwm - eff_equity) / hwm) * 100.0, 2) if hwm > 0 else 0.0
        return {
            "connected": True,
            "portfolio_value": eff_equity,
            "cash": eff_cash,
            "high_water_mark": hwm,
            "daily_change_pct": round(daily_chg_pct, 2),
            "drawdown_pct": max(0.0, dd_pct),
            "raw_alpaca_equity": raw_equity,
            "raw_alpaca_cash": raw_cash,
        }

    def check_kill_switch(self, trader) -> Tuple[bool, str]:
        if not getattr(config, "KILL_SWITCH_ENABLED", True) or not getattr(trader, "is_connected", False):
            return False, ""
        s = self.get_portfolio_summary(trader)
        d_chg = float(s.get("daily_change_pct", 0.0))
        dd = float(s.get("drawdown_pct", 0.0))
        max_d = self.max_daily_loss_pct * 100.0
        max_dd = self.max_dd_pct * 100.0
        if d_chg <= -max_d:
            return True, (
                f"🚨 {self.label} KILL-SWITCH ZILNIC: Pierdere {d_chg:+.2f}% "
                f"(prag -{max_d:.1f}%). Intrările noi sunt blocate."
            )
        if dd >= max_dd:
            return True, (
                f"🚨 {self.label} KILL-SWITCH DRAWDOWN: -{dd:.2f}% de la HWM "
                f"${s['high_water_mark']:,.2f} (prag -{max_dd:.1f}%). Intrările noi sunt blocate."
            )
        return False, ""

    def get_open_positions(self, trader) -> List[Dict]:
        if not getattr(trader, "is_connected", False):
            return []
        result = []
        for p in trader.get_all_raw_positions():
            if config.classify_symbol_owner(p.symbol) != self.owner:
                continue
            result.append({
                "symbol": self.norm_symbol(p.symbol),
                "raw_symbol": p.symbol,
                "qty": float(p.qty),
                "avg_entry_price": float(p.avg_entry_price),
                "current_price": float(p.current_price),
                "unrealized_pl": float(p.unrealized_pl),
                "unrealized_plpc": float(p.unrealized_plpc) * 100.0,
            })
        return result

    def get_open_buy_orders(self, trader) -> List[Any]:
        if not getattr(trader, "is_connected", False):
            return []
        out = []
        try:
            for o in trader.get_all_raw_open_orders():
                side = getattr(o.side, "name", str(o.side)).lower()
                if side == "buy" and config.classify_symbol_owner(o.symbol) == self.owner:
                    out.append(o)
        except Exception:
            pass
        return out

    def get_active_risk_positions_count(self, trader) -> int:
        pos = self.get_open_positions(trader)
        buys = self.get_open_buy_orders(trader)
        state = _load_json(self.positions_state_file, {})
        active_risk = 0
        open_syms = set()
        for p in pos:
            sym = p["symbol"]
            open_syms.add(sym)
            st = state.get(sym, {})
            if not (st.get("tp1_hit", False) and st.get("breakeven_active", False)):
                active_risk += 1
        pending_syms = {self.norm_symbol(o.symbol) for o in buys}
        for sym in pending_syms:
            if sym not in open_syms:
                active_risk += 1
        return active_risk

    def is_in_cooldown(self, symbol: str) -> Tuple[bool, str]:
        sym = self.norm_symbol(symbol)
        cooldowns = _load_json(self.cooldown_file, {})
        if sym not in cooldowns:
            return False, ""
        until_str = cooldowns[sym].get("until", "")
        try:
            until_dt = datetime.strptime(until_str, "%Y-%m-%d %H:%M:%S")
            if datetime.now() < until_dt:
                days_left = (until_dt - datetime.now()).days
                return True, f"Cooldown până la {until_str} ({days_left}z rămase)"
            cooldowns.pop(sym, None)
            _save_json(self.cooldown_file, cooldowns)
        except Exception:
            pass
        return False, ""

    def _add_to_cooldown(self, symbol: str, days: int = 7, reason: str = "2 Stop-Loss-uri reale consecutive"):
        sym = self.norm_symbol(symbol)
        cooldowns = _load_json(self.cooldown_file, {})
        until_dt = datetime.now() + timedelta(days=days)
        cooldowns[sym] = {
            "ticker": sym,
            "since": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "until": until_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "reason": reason,
        }
        _save_json(self.cooldown_file, cooldowns)
        try:
            from notifier import send_telegram_message
            send_telegram_message(
                f"🛡️ *{self.label} COOLDOWN ACTIVAT*\n\n"
                f"Simbol `{sym}` a avut 2 pierderi reale consecutive. Blocat {days} zile "
                f"(până la `{until_dt.strftime('%d.%m.%Y')}`)."
            )
        except Exception:
            pass

    def cancel_stale_orders(self, trader) -> int:
        """Anulează ordinele Limit Crypto neexecutate mai vechi de `CRYPTO_STALE_ORDER_HOURS`."""
        if not self.is_crypto or not getattr(trader, "is_connected", False):
            return 0
        max_hours = float(getattr(config, "CRYPTO_STALE_ORDER_HOURS", 12))
        now_utc = datetime.now(timezone.utc)
        canceled = 0
        for o in self.get_open_buy_orders(trader):
            created = getattr(o, "created_at", None)
            if created is None:
                continue
            if created.tzinfo is None:
                created = created.replace(tzinfo=timezone.utc)
            age_hours = (now_utc - created).total_seconds() / 3600.0
            if age_hours >= max_hours:
                try:
                    trader._api_call(trader.client.cancel_order_by_id, str(o.id))
                    canceled += 1
                    print(f"🧹 {self.label} Ordin Limit expirat anulat: {o.symbol} (vechi de {age_hours:.1f}h)")
                except Exception as e:
                    print(f"⚠️ {self.label} Eroare anulare ordin vechi {o.symbol}: {e}")
        return canceled

    def calculate_position_size(
        self,
        entry_price: float,
        stop_loss: float,
        total_capital: float,
        symbol: str,
    ) -> Dict[str, float]:
        """Dimensionare dinamică strict din distanța până la Stop-Loss și riscul procentual."""
        if entry_price <= 0 or stop_loss <= 0 or entry_price <= stop_loss or total_capital <= 0:
            return {"shares": 0.0, "position_cost": 0.0, "cash_at_risk": 0.0, "risk_per_share": 0.0}
        rps = abs(entry_price - stop_loss)
        if rps <= 1e-8:
            return {"shares": 0.0, "position_cost": 0.0, "cash_at_risk": 0.0, "risk_per_share": 0.0}
        shares = (total_capital * self.risk_per_trade) / rps
        max_cap = total_capital * self.max_single_pct
        if shares * entry_price > max_cap:
            shares = max_cap / entry_price
        shares = round_crypto_qty(symbol, shares) if self.is_crypto else round(shares, 4)
        cost = round(shares * entry_price, 2)
        min_alloc = max(self.min_cost_usd, total_capital * self.min_alloc_pct)
        if shares <= 0 or (total_capital >= min_alloc and cost < min_alloc):
            return {"shares": 0.0, "position_cost": 0.0, "cash_at_risk": 0.0, "risk_per_share": round(rps, 4)}
        return {
            "shares": shares,
            "position_cost": cost,
            "cash_at_risk": round(shares * rps, 2),
            "risk_per_share": round(rps, 4),
        }

    def place_entry_order(self, trader, signal: Dict) -> Any:
        """Plasează un ordin Limit idempotent pentru botul paralel, cu toate verificările de risc."""
        sym = self.norm_symbol(signal["ticker"])
        sl = float(signal["stop_loss"])
        tp1 = float(signal["tp1"])
        tp2 = float(signal["tp2"])
        sig_close = float(signal.get("signal_close", signal["entry_price"]))
        qty = float(signal["shares"])
        sig_date = str(signal.get("signal_date", datetime.now().strftime("%Y-%m-%d")))
        setup_type = str(signal.get("setup_type", "TREND_DONCHIAN"))
        group = str(signal.get("group", ""))

        if qty <= 0 or sl <= 0 or tp2 <= sig_close or sig_close <= sl:
            return None

        # Validare programatică obligatorie R:R >= min_rr
        rr_check = (tp2 - sig_close) / (sig_close - sl)
        if rr_check < self.min_rr - 1e-6:
            print(f"🛡️ {self.label} [R:R GUARD] {sym} refuzat: R:R {rr_check:.2f} < {self.min_rr:.2f}")
            return None

        if not getattr(trader, "is_connected", False) or not getattr(trader, "client", None):
            print(f"[SIM {self.label}] {sym} qty={qty} @ ~${sig_close:.4f} SL=${sl:.4f} TP1=${tp1:.4f} TP2=${tp2:.4f}")
            return None

        # 1. Kill-Switch
        ks_hit, ks_msg = self.check_kill_switch(trader)
        if ks_hit:
            print(ks_msg)
            return None

        # 2. Idempotență pe poziții deschise și ordine în așteptare (normalizate!)
        open_pos = self.get_open_positions(trader)
        open_syms = {p["symbol"] for p in open_pos}
        open_buys = self.get_open_buy_orders(trader)
        pending_syms = {self.norm_symbol(o.symbol) for o in open_buys}
        all_syms = open_syms | pending_syms

        if sym in all_syms:
            print(f"ℹ️ {self.label} [IDEMPOTENȚĂ] {sym} are deja poziție sau ordin activ.")
            return None

        if len(all_syms) >= self.max_total_pos:
            print(f"🛡️ {self.label} Plafon total atins ({len(all_syms)}/{self.max_total_pos}).")
            return None

        if self.get_active_risk_positions_count(trader) >= self.max_open_risk:
            print(f"🛡️ {self.label} Limita de risc activ atinsă ({self.max_open_risk}).")
            return None

        # 3. Correlation group cap pentru Macro ETF
        if self.owner == "MACRO" and group:
            max_per_grp = int(getattr(config, "MACRO_MAX_PER_GROUP", 1))
            grp_cnt = sum(1 for s in all_syms if config.MACRO_GROUP_MAP.get(s, "") == group)
            if grp_cnt >= max_per_grp:
                print(f"🛡️ {self.label} [GROUP CAP] Grupul {group} are deja {grp_cnt}/{max_per_grp} poziții.")
                return None

        # 4. Preț live + Gap Guard
        live_p = get_asset_realtime_price(sym, self.owner)
        ref_p = live_p if (live_p is not None and live_p > 0) else sig_close
        if ref_p <= sl * 1.005:
            print(f"🛡️ {self.label} [GAP GUARD] {sym} refuzat: preț live ${ref_p:.4f} <= zona SL ${sl:.4f}.")
            return None
        if ref_p > sig_close * (1.0 + self.max_gap_pct):
            print(
                f"🛡️ {self.label} [GAP GUARD] {sym} refuzat: preț live ${ref_p:.4f} "
                f"peste +{self.max_gap_pct*100:.1f}% față de semnal ${sig_close:.4f}."
            )
            return None

        limit_p = ref_p * (1.0 + self.limit_buf_pct)
        limit_p = round_crypto_price(sym, limit_p) if self.is_crypto else round(limit_p, 2)

        # Recalculăm cantitatea și R:R pe prețul Limit efectiv
        summary = self.get_portfolio_summary(trader)
        eff_eq = float(summary["portfolio_value"])
        avail_cash = float(summary["cash"])
        sizing = self.calculate_position_size(limit_p, sl, eff_eq, sym)
        qty = sizing["shares"]
        if qty <= 0:
            return None

        if qty * limit_p > avail_cash * 0.99:
            adj_qty = (avail_cash * 0.99) / limit_p
            qty = round_crypto_qty(sym, adj_qty) if self.is_crypto else round(adj_qty, 4)

        order_cost = qty * limit_p
        min_cost = max(self.min_cost_usd, eff_eq * self.min_alloc_pct)
        if qty <= 0 or order_cost < min_cost:
            print(f"🛡️ {self.label} [ANTI-FRAGMENTARE] {sym} refuzat: valoare ${order_cost:.2f} < ${min_cost:.2f}.")
            return None

        risk_per_share = limit_p - sl
        tp1 = round_crypto_price(sym, limit_p + self.tp1_rr * risk_per_share) if self.is_crypto else round(limit_p + self.tp1_rr * risk_per_share, 2)
        tp2 = round_crypto_price(sym, limit_p + self.tp2_rr * risk_per_share) if self.is_crypto else round(limit_p + self.tp2_rr * risk_per_share, 2)
        if risk_per_share <= 0 or ((tp2 - limit_p) / risk_per_share) < self.min_rr - 1e-6:
            return None

        try:
            from alpaca.trading.requests import LimitOrderRequest
            from alpaca.trading.enums import OrderSide, TimeInForce

            clean_sym = sym.replace("/", "")
            sig_tag = sig_date.replace("-", "")
            cid = f"{self.owner}_{clean_sym}_{sig_tag}"

            tif = TimeInForce.GTC if self.is_crypto else TimeInForce.DAY
            req = LimitOrderRequest(
                symbol=sym,
                qty=qty,
                side=OrderSide.BUY,
                time_in_force=tif,
                limit_price=limit_p,
            )
            order = trader._submit_order_idempotent(req, cid)

            state = _load_json(self.positions_state_file, {})
            state[sym] = {
                "owner": self.owner,
                "setup_type": setup_type,
                "entry_price": limit_p,
                "initial_stop": sl,
                "initial_risk": round(risk_per_share, 4),
                "tp1": tp1,
                "tp2": tp2,
                "initial_qty": qty,
                "peak_price": limit_p,
                "tp1_hit": False,
                "breakeven_active": False,
                "last_stop_price": sl,
                "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
            _save_json(self.positions_state_file, state)

            print(
                f" ✅ {self.label} Ordin LIMIT plasat pentru {sym}: {qty} @ ${limit_p:.4f} (~${order_cost:.2f}) | "
                f"SL=${sl:.4f} | TP1=${tp1:.4f} | TP2=${tp2:.4f} -> ID: {order.id}"
            )
            try:
                from notifier import send_telegram_message
                ml_info = f"\n🧠 *ML OOS:* `{signal['ml_confidence']*100:.1f}%`" if signal.get("ml_confidence", 0) > 0 else ""
                send_telegram_message(
                    f"🚀 *{self.label} ORDIN LIMIT PLASAT*\n\n"
                    f"🔹 *Simbol:* `{sym}` (`{setup_type}`)\n"
                    f"🔹 *Cantitate:* `{qty}` (~`${order_cost:,.2f}`)\n"
                    f"🔹 *Limit Intrare:* `${limit_p:.4f}`\n"
                    f"🛑 *Stop-Loss:* `${sl:.4f}`\n"
                    f"🎯 *TP1 (50% + BE):* `${tp1:.4f}` | *TP2 (Runner):* `${tp2:.4f}`"
                    f"{ml_info}\n"
                    f"📝 _{signal.get('reason', '')}_"
                )
            except Exception:
                pass
            return order
        except Exception as e:
            print(f"❌ {self.label} Eroare plasare ordin {sym}: {e}")
            return None

    def _is_macro_open_chaos_window(self, trader) -> bool:
        if self.is_crypto:
            return False
        guard_min = int(getattr(config, "POSITION_MGR_OPEN_GUARD_MINUTES", 10))
        if guard_min <= 0 or not getattr(trader, "client", None):
            return False
        try:
            clock = trader._api_call(trader.client.get_clock)
            return bool(clock.is_open and clock.timestamp.hour == 9 and (30 <= clock.timestamp.minute < 30 + guard_min))
        except Exception:
            return False

    def manage_positions(self, trader, closed_ema20_fn: Callable[[str], float]) -> List[Dict]:
        """Monitorizează pozițiile active ale botului (SL, TP1 50%+BE, Trailing EMA 20, TP2)."""
        if not getattr(trader, "is_connected", False) or not getattr(trader, "client", None):
            return []

        open_positions = self.get_open_positions(trader)
        open_buys = self.get_open_buy_orders(trader)
        valid_syms = {p["symbol"] for p in open_positions} | {self.norm_symbol(o.symbol) for o in open_buys}

        state = _load_json(self.positions_state_file, {})
        stale = [k for k in list(state.keys()) if k not in valid_syms]
        if stale:
            for k in stale:
                state.pop(k, None)
            _save_json(self.positions_state_file, state)

        if not open_positions:
            return []

        try:
            from alpaca.trading.requests import LimitOrderRequest
            from alpaca.trading.enums import OrderSide, TimeInForce
        except ImportError:
            return []

        in_guard = self._is_macro_open_chaos_window(trader)
        today_tag = datetime.now().strftime("%Y%m%d")
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        actions = []

        for pos in open_positions:
            sym = pos["symbol"]
            alpaca_sym = config.to_alpaca_position_symbol(sym)
            qty = float(pos["qty"])
            entry = float(pos["avg_entry_price"])
            cur_p = float(pos["current_price"])
            plpc = float(pos["unrealized_plpc"])

            if sym not in state:
                default_sl = round(entry * (0.93 if self.is_crypto else 0.96), 4 if self.is_crypto else 2)
                init_r = max(1e-4, entry - default_sl)
                state[sym] = {
                    "owner": self.owner,
                    "setup_type": "TREND_DONCHIAN",
                    "entry_price": entry,
                    "initial_stop": default_sl,
                    "initial_risk": init_r,
                    "tp1": entry + self.tp1_rr * init_r,
                    "tp2": entry + self.tp2_rr * init_r,
                    "initial_qty": qty,
                    "peak_price": max(entry, cur_p),
                    "tp1_hit": False,
                    "breakeven_active": False,
                    "last_stop_price": default_sl,
                    "updated_at": now_str,
                }

            st = state[sym]
            # Recalibrare ținte la prețul mediu real de umplere
            if abs(float(st.get("entry_price", entry)) - entry) > max(0.01, entry * 0.002) and not st.get("tp1_hit", False):
                init_sl = float(st.get("initial_stop", entry * 0.95))
                real_r = max(1e-4, entry - init_sl)
                st["entry_price"] = entry
                st["initial_risk"] = round(real_r, 4)
                st["tp1"] = entry + self.tp1_rr * real_r
                st["tp2"] = entry + self.tp2_rr * real_r

            cur_sl = float(st.get("last_stop_price", st.get("initial_stop", entry * 0.95)))
            st["peak_price"] = max(float(st.get("peak_price", cur_p)), cur_p)
            init_qty = float(st.get("initial_qty", qty))
            lot1_closed = (qty < init_qty * 0.85) or bool(st.get("tp1_hit", False))
            if lot1_closed:
                st["tp1_hit"] = True

            # 1. Stop-Loss / Breakeven / Trailing Stop hit
            sl_hit = (cur_p <= cur_sl * 0.98) if in_guard else (cur_p <= cur_sl)
            if sl_hit:
                try:
                    trader._api_call(trader.client.close_position, alpaca_sym)
                    realized = round((cur_p - entry) * qty, 2)
                    act_lbl = (
                        "TRAILING_STOP_EXIT"
                        if cur_sl > entry * 1.007
                        else ("BREAKEVEN_EXIT" if st.get("breakeven_active") else "STOP_LOSS_EXIT")
                    )
                    act = {"symbol": sym, "action": act_lbl, "old_stop": cur_sl, "new_stop": cur_p, "locked_profit": realized}
                    actions.append(act)
                    self._notify_pm(act, plpc)
                    state.pop(sym, None)
                    continue
                except Exception as e:
                    print(f"⚠️ {self.label} Eroare închidere SL {sym}: {e}")

            if in_guard:
                continue

            tp1 = float(st.get("tp1", 0.0))
            tp2 = float(st.get("tp2", 0.0))
            tif = TimeInForce.GTC if self.is_crypto else TimeInForce.DAY
            clean_sym = sym.replace("/", "")

            # 2. TP1 hit (50% scale-out + BE)
            if (not lot1_closed) and tp1 > 0 and cur_p >= tp1:
                sell_qty = round_crypto_qty(sym, qty * self.tp1_exit_pct) if self.is_crypto else round(qty * self.tp1_exit_pct, 4)
                if sell_qty > 0:
                    lim_p = max(tp1 * 0.997, cur_p * 0.997)
                    lim_p = round_crypto_price(sym, lim_p) if self.is_crypto else round(lim_p, 2)
                    try:
                        req_tp1 = LimitOrderRequest(symbol=sym, qty=sell_qty, side=OrderSide.SELL, time_in_force=tif, limit_price=lim_p)
                        trader._submit_order_idempotent(req_tp1, f"{self.owner}_{clean_sym}_{today_tag}_TP1")
                        be_sl = round_crypto_price(sym, entry * (1.0 + self.be_buf)) if self.is_crypto else round(entry * (1.0 + self.be_buf), 2)
                        old_sl = cur_sl
                        st["tp1_hit"] = True
                        st["breakeven_active"] = True
                        st["last_stop_price"] = max(cur_sl, be_sl)
                        st["updated_at"] = now_str
                        locked = round((lim_p - entry) * sell_qty, 2)
                        act = {"symbol": sym, "action": "TP1_SCALE_OUT_50% + BREAKEVEN", "old_stop": old_sl, "new_stop": st["last_stop_price"], "locked_profit": locked}
                        actions.append(act)
                        self._notify_pm(act, plpc)
                        continue
                    except Exception as e:
                        print(f"⚠️ {self.label} Eroare TP1 {sym}: {e}")

            # 3. TP2 hit (Runner exit)
            elif lot1_closed and tp2 > 0 and cur_p >= tp2:
                lim_p = max(tp2 * 0.997, cur_p * 0.997)
                lim_p = round_crypto_price(sym, lim_p) if self.is_crypto else round(lim_p, 2)
                try:
                    req_tp2 = LimitOrderRequest(symbol=sym, qty=qty, side=OrderSide.SELL, time_in_force=tif, limit_price=lim_p)
                    trader._submit_order_idempotent(req_tp2, f"{self.owner}_{clean_sym}_{today_tag}_TP2")
                    locked = round((lim_p - entry) * qty, 2)
                    act = {"symbol": sym, "action": "TP2_RUNNER_EXIT", "old_stop": cur_sl, "new_stop": lim_p, "locked_profit": locked}
                    actions.append(act)
                    self._notify_pm(act, plpc)
                    state.pop(sym, None)
                    continue
                except Exception as e:
                    print(f"⚠️ {self.label} Eroare TP2 {sym}: {e}")

            # 4. Trailing Stop pe EMA 20 închis (exclusiv după TP1)
            if lot1_closed:
                ema20 = closed_ema20_fn(sym)
                if ema20 and ema20 > 0:
                    trail_p = ema20 * (1.0 - self.trail_buf)
                    trail_p = round_crypto_price(sym, trail_p) if self.is_crypto else round(trail_p, 2)
                    if trail_p > cur_sl and trail_p > entry * (1.0 + self.be_buf) and trail_p < cur_p * 0.995:
                        old_sl = cur_sl
                        st["last_stop_price"] = trail_p
                        st["updated_at"] = now_str
                        locked = round((trail_p - entry) * qty, 2)
                        act = {"symbol": sym, "action": "TRAILING_STOP_EMA20", "old_stop": old_sl, "new_stop": trail_p, "locked_profit": locked}
                        actions.append(act)
                        self._notify_pm(act, plpc)

        _save_json(self.positions_state_file, state)
        return actions

    def _notify_pm(self, info: Dict, plpc: float):
        try:
            from notifier import send_telegram_message
            send_telegram_message(
                f"🛡️ *{self.label} {info['action']}*\n\n"
                f"🔹 *Simbol:* `{info['symbol']}` (`{plpc:+.2f}%`)\n"
                f"• Stop anterior: `${info['old_stop']:.4f}` → Nivel nou: `${info['new_stop']:.4f}`\n"
                f"💰 *PnL / Profit protejat:* `${info['locked_profit']:+,.2f}`"
            )
        except Exception:
            pass

    def sync_closed_trades(self, trader) -> List[Dict]:
        """Sincronizează doar tranzacțiile închise ale acestui bot și aplică regula Cooldown."""
        if not getattr(trader, "is_connected", False) or not getattr(trader, "client", None):
            return []
        try:
            from alpaca.trading.requests import GetOrdersRequest
            from alpaca.trading.enums import QueryOrderStatus
            orders = trader._api_call(trader.client.get_orders, GetOrdersRequest(status=QueryOrderStatus.CLOSED, limit=100))
        except Exception:
            return []

        journal = _load_json(self.journal_file, [])
        pos_state = _load_json(self.positions_state_file, {})
        synced_ids = {str(t.get("alpaca_order_id")) for t in journal if "alpaca_order_id" in t}

        filled_sells = [
            o for o in orders
            if config.classify_symbol_owner(o.symbol) == self.owner
            and getattr(o.side, "name", str(o.side)).lower() == "sell"
            and getattr(o.status, "name", str(o.status)).lower() == "filled"
        ]
        filled_buys = [
            o for o in orders
            if config.classify_symbol_owner(o.symbol) == self.owner
            and getattr(o.side, "name", str(o.side)).lower() == "buy"
            and getattr(o.status, "name", str(o.status)).lower() == "filled"
        ]

        new_items = []
        for s in sorted(filled_sells, key=lambda x: x.filled_at or datetime.min):
            oid = str(s.id)
            if oid in synced_ids:
                continue
            sym_norm = self.norm_symbol(s.symbol)
            matches = [
                b for b in filled_buys
                if self.norm_symbol(b.symbol) == sym_norm and b.filled_at and s.filled_at and b.filled_at < s.filled_at
            ]
            if not matches:
                continue
            matches.sort(key=lambda x: x.filled_at, reverse=True)
            b = matches[0]
            ep = float(b.filled_avg_price)
            xp = float(s.filled_avg_price)
            sh = float(s.filled_qty or s.qty)
            pnl = round((xp - ep) * sh, 2)
            pnl_pct = round(((xp - ep) / ep) * 100.0, 2) if ep > 0 else 0.0
            if -0.60 <= pnl_pct <= 0.65:
                ex_type = "BREAKEVEN_EXIT"
            elif pnl_pct > 0.65:
                ex_type = "TAKE_PROFIT"
            else:
                ex_type = "STOP_LOSS"

            entry = {
                "id": f"{self.owner}_{len(journal)+1:04d}",
                "alpaca_order_id": oid,
                "ticker": sym_norm,
                "setup_type": pos_state.get(sym_norm, {}).get("setup_type", "TREND_DONCHIAN"),
                "entry_price": round(ep, 4),
                "exit_price": round(xp, 4),
                "shares": sh,
                "pnl": pnl,
                "pnl_pct": pnl_pct,
                "result": "WIN" if pnl > 0 else "LOSS",
                "exit_type": ex_type,
                "closed_at": s.filled_at.strftime("%Y-%m-%d %H:%M:%S") if hasattr(s.filled_at, "strftime") else str(s.filled_at),
            }
            journal.append(entry)
            synced_ids.add(oid)
            new_items.append(entry)
            self._evaluate_cooldown(sym_norm, journal)

        if new_items:
            _save_json(self.journal_file, journal)
        return new_items

    def _evaluate_cooldown(self, sym: str, journal: List[Dict]):
        tk_trades = [t for t in journal if t.get("ticker") == sym]
        meaningful = [t for t in tk_trades if abs(float(t.get("pnl_pct", 0.0))) > 0.65]
        if len(meaningful) >= 2:
            if float(meaningful[-1]["pnl_pct"]) <= -1.0 and float(meaningful[-2]["pnl_pct"]) <= -1.0:
                self._add_to_cooldown(sym, days=7, reason="2 pierderi reale consecutive")

    def get_journal_stats(self) -> Dict:
        journal = _load_json(self.journal_file, [])
        if not journal:
            return {"total_trades": 0, "win_rate": 0.0, "profit_factor": 0.0, "total_pnl": 0.0}
        wins = [t for t in journal if float(t.get("pnl", 0.0)) > 0]
        losses = [t for t in journal if float(t.get("pnl", 0.0)) < 0]
        gp = sum(float(t["pnl"]) for t in wins)
        gl = abs(sum(float(t["pnl"]) for t in losses))
        return {
            "total_trades": len(journal),
            "win_rate": round(len(wins) / len(journal) * 100.0, 1),
            "profit_factor": round(gp / gl, 2) if gl > 0 else (99.0 if gp > 0 else 0.0),
            "total_pnl": round(sum(float(t.get("pnl", 0.0)) for t in journal), 2),
        }
