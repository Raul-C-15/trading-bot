"""
Runner autonom 24/7 pentru boții paraleli (în special Crypto în afara orelor SUA & weekend).
Moduri:
  --once      : Verifică ML (<7z), sincronizează jurnalul, protejează pozițiile și scanează Crypto 24/7.
  --backtest  : Afișează rezultatele In-Sample vs Out-of-Sample pentru Macro ETF și Crypto 24/7.
"""

import warnings
warnings.filterwarnings("ignore")

import argparse
import os
import subprocess
import time
from datetime import datetime
from tabulate import tabulate

from bot_trader import AlpacaTrader
from multi_bot.crypto_bot import run_crypto_scan, run_crypto_backtest, ensure_crypto_ml_ready
from multi_bot.macro_bot import run_macro_backtest, ensure_macro_ml_ready


def _sync_crypto_state_to_git():
    """Sincronizare sigură Git în GitHub Actions cu retry la rebase (previne conflictele cu trading_bot.yml)."""
    if not os.getenv("GITHUB_ACTIONS"):
        return
    try:
        subprocess.run(["git", "config", "user.name", "Crypto Bot 24/7"], check=False)
        subprocess.run(["git", "config", "user.email", "bot@users.noreply.github.com"], check=False)
        subprocess.run(["git", "add", "data/crypto_*.json", "data/crypto_*.pkl", "data/telegram_state.json"], check=False)
        diff = subprocess.run(["git", "diff", "--staged", "--quiet"], check=False)
        if diff.returncode == 0:
            return
        now_utc = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
        subprocess.run(["git", "commit", "-m", f"🪙 Crypto 24/7 sync ({now_utc}) [skip ci]"], check=False)
        for attempt in range(3):
            subprocess.run(["git", "pull", "--rebase", "origin", "main"], check=False)
            push = subprocess.run(["git", "push"], check=False)
            if push.returncode == 0:
                break
            time.sleep(2 * (attempt + 1))
    except Exception:
        pass


def run_parallel_backtests():
    """Rulează și afișează raportul In-Sample vs Out-of-Sample pentru Macro ETF și Crypto 24/7."""
    print("\n" + "=" * 88)
    print("   📊 RAPORT VALIDARE IN-SAMPLE vs OUT-OF-SAMPLE — MACRO ETF & CRYPTO 24/7")
    print("=" * 88)

    rows = []
    for label, fn, s_dt, e_dt in [
        ("Macro ETF (IS)", run_macro_backtest, "2022-10-01", "2024-12-31"),
        ("Macro ETF (OOS)", run_macro_backtest, "2025-01-01", "2026-12-31"),
        ("Crypto 24/7 (IS)", run_crypto_backtest, "2022-10-01", "2024-12-31"),
        ("Crypto 24/7 (OOS)", run_crypto_backtest, "2025-01-01", "2026-12-31"),
    ]:
        r = fn(start_date=s_dt, end_date=e_dt, initial_capital=1000.0, use_ml=False)
        if "error" in r:
            rows.append([label, "ERR", "-", "-", "-", "-", "-", "-", "-"])
        else:
            rows.append([
                label,
                f"{r['total_return_pct']:+.2f}%",
                f"{r['max_drawdown_pct']:.2f}%",
                f"{r['profit_factor']:.2f}",
                f"{r['sharpe_ratio']:.2f}",
                f"{r['sortino_ratio']:.2f}",
                f"{r['total_positions']} ({r['total_trades']} leg)",
                f"{r['win_rate_pct']:.1f}%",
                f"{r['expectancy_r']:+.2f}R",
            ])

    headers = ["Strategie", "Return", "Max DD", "PF", "Sharpe", "Sortino", "Poziții (Trades)", "WR%", "Exp(R)"]
    print(tabulate(rows, headers=headers, tablefmt="grid"))
    print("=" * 88)


def run_crypto_once(poll_telegram: bool = True):
    trader = AlpacaTrader()
    ensure_crypto_ml_ready(max_age_days=7)
    run_crypto_scan(trader)

    if poll_telegram:
        try:
            from telegram_listener import TelegramListener
            listener = TelegramListener(trader)
            listener.poll_once(wait_seconds=2)
        except Exception:
            pass

    _sync_crypto_state_to_git()


def main():
    parser = argparse.ArgumentParser(description="Runner 24/7 pentru Boții Paraleli (Crypto & Macro)")
    parser.add_argument("--once", action="store_true", help="Rulează un ciclu complet Crypto 24/7 + sync")
    parser.add_argument("--backtest", action="store_true", help="Afișează backtest IS/OOS Macro ETF & Crypto")
    parser.add_argument("--train-ml", action="store_true", help="Reantrenează modelele ML Macro & Crypto")
    args = parser.parse_args()

    if args.train_ml:
        ensure_macro_ml_ready(max_age_days=0)
        ensure_crypto_ml_ready(max_age_days=0)
        return

    if args.backtest:
        run_parallel_backtests()
        return

    run_crypto_once(poll_telegram=True)


if __name__ == "__main__":
    main()
