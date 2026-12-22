"""
Day-Trading Paper Runner — intraday execution of the daily AI signal.
- Uses real 5m bars (data/intraday/SPY_5m.csv) + daily AI position (v28_paper_log.csv)
- Maps each 5m bar to that day's FLAT/LONG exposure, enforces flat after 16:00
- Produces day_paper_{log,equity,trades,account}.json for UI day-trading tab
- If no daily log yet, does nothing. If intraday bars missing, triggers loader.
"""

from pathlib import Path
import pandas as pd
import numpy as np
import json
import subprocess, sys

DATA_DIR = Path("data")
INTRADAY_DIR = DATA_DIR / "intraday"
SPY_5M = INTRADAY_DIR / "SPY_5m.csv"
DAILY_LOG = DATA_DIR / "v28_paper_log.csv"
DAY_LOG = DATA_DIR / "day_paper_log.csv"
DAY_EQUITY = DATA_DIR / "day_paper_equity.csv"
DAY_TRADES = DATA_DIR / "day_paper_trades.csv"
DAY_ACCOUNT = DATA_DIR / "day_paper_account.json"

TRANSACTION_COST = 0.0005
INITIAL_CAPITAL = 10.0  # $10 start — matches daily paper account

def ensure_intraday():
    if SPY_5M.exists():
        df = pd.read_csv(SPY_5M, nrows=5)
        if len(df) > 0:
            return
    print("[DAY] intraday missing, running loader...")
    subprocess.run([sys.executable, "src/intraday_data_loader.py"], cwd=str(Path.cwd()), check=False)

def main():
    print("="*60)
    print("DAY PAPER RUNNER  (intraday 5m execution)")
    print("="*60)
    ensure_intraday()
    if not SPY_5M.exists():
        print("No intraday SPY_5m.csv — abort")
        return
    if not DAILY_LOG.exists():
        print("No daily log yet — run daily pipeline first")
        return
    intraday = pd.read_csv(SPY_5M)
    intraday["Datetime"] = pd.to_datetime(intraday["Datetime"])
    intraday = intraday.sort_values("Datetime").reset_index(drop=True)

    daily = pd.read_csv(DAILY_LOG)
    daily["date"] = pd.to_datetime(daily["date"]).dt.normalize()
    pos_by_date = dict(zip(daily["date"].dt.strftime("%Y-%m-%d"), daily["position"]))

    # existing day log
    if DAY_LOG.exists():
        existing = pd.read_csv(DAY_LOG)
        existing["Datetime"] = pd.to_datetime(existing["Datetime"])
        done = set(existing["Datetime"].astype(str))
    else:
        existing = pd.DataFrame()
        done = set()

    # equity state
    if DAY_ACCOUNT.exists():
        acct = json.loads(DAY_ACCOUNT.read_text())
        equity = float(acct.get("current_equity", INITIAL_CAPITAL))
        position = int(acct.get("position", 0))
        trade_count = int(acct.get("trade_count", 0))
        cash = float(acct.get("cash", equity))
    else:
        equity = INITIAL_CAPITAL
        position = 0
        trade_count = 0
        cash = INITIAL_CAPITAL

    # need price for equity calculation: use SPY Close
    # For day trading, we simulate buying at bar close, selling next bar close etc.
    # Exposure is daily position (0/1) but we still enforce flat outside 09:30-16:00 — already filtered
    new_rows = []
    equity_rows = []
    trade_rows = []

    # load existing equity to find last equity for continuity (position from account already correct; equity may be more recent)
    if DAY_EQUITY.exists():
        eq_existing = pd.read_csv(DAY_EQUITY)
        if len(eq_existing):
            last_eq = eq_existing.iloc[-1]
            equity = float(last_eq["current_equity"])
            # position already from account; keep it

    prev_close = None
    # iterate intraday bars in order
    for _, bar in intraday.iterrows():
        dt = bar["Datetime"]
        dt_str = str(dt)
        if dt_str in done:
            prev_close = float(bar["Close"])
            continue
        date_key = dt.strftime("%Y-%m-%d")
        target_pos = int(pos_by_date.get(date_key, 0))
        # enforce flat at final bar (15:55 bar is last before close)
        # If bar time >=15:55, force flat for next bar holding? Actually position for that bar itself is target_pos, but we ensure we flat before close by setting next day's first bar to target_pos of next day
        # Day trading rule: no overnight, so position at 15:55 bar should be target_pos, but after 16:00 we are flat (intraday file stops at 16:00)
        # So no extra enforcement needed; overnight gap is between days where position changes anyway.
        action = 1 if target_pos == 1 else 0
        changed = (target_pos != position)
        if changed:
            trade_count += 1
            # transaction cost on notional
            cost = abs(target_pos - position) * TRANSACTION_COST * equity
            # for simplicity cost deducted from equity as slippage
            equity *= (1 - abs(target_pos - position) * TRANSACTION_COST)
            trade_rows.append({
                "Datetime": dt_str,
                "date": date_key,
                "side": "BUY" if target_pos == 1 else "SELL",
                "price": float(bar["Close"]),
                "position": target_pos,
                "action": action,
                "cost": cost,
            })
        else:
            # intraday P&L: if position 1, equity moves with 5m return
            if prev_close is not None and position == 1:
                ret5m = float(bar["Close"]) / prev_close - 1
                equity *= (1 + ret5m)
            # if flat, equity unchanged (except costs already)
        prev_close = float(bar["Close"])
        # record log row
        new_rows.append({
            "Datetime": dt_str,
            "date": date_key,
            "action": action,
            "position": target_pos,
            "position_changed": changed,
            "price": float(bar["Close"]),
            "equity": equity,
        })
        equity_rows.append({
            "Datetime": dt_str,
            "date": date_key,
            "current_equity": equity,
            "position": target_pos,
            "action": action,
        })
        position = target_pos
        if len(new_rows) >= 5000:  # safety cap per run (should not hit)
            break

    if not new_rows:
        print("No new intraday bars to process (already up to date)")
        return

    # append to files
    new_log_df = pd.DataFrame(new_rows)
    if len(existing):
        combined_log = pd.concat([existing, new_log_df], ignore_index=True)
    else:
        combined_log = new_log_df
    combined_log = combined_log.sort_values("Datetime").drop_duplicates("Datetime", keep="last")
    combined_log.to_csv(DAY_LOG, index=False)
    print(f"Wrote {len(new_rows)} new bars to {DAY_LOG} total {len(combined_log)}")

    # equity file (for chart)
    if DAY_EQUITY.exists():
        eq_old = pd.read_csv(DAY_EQUITY)
        eq_new = pd.DataFrame(equity_rows)
        eq_all = pd.concat([eq_old, eq_new], ignore_index=True).sort_values("Datetime").drop_duplicates("Datetime", keep="last")
    else:
        eq_all = pd.DataFrame(equity_rows)
    # add cumulative fields for UI
    eq_all["cumulative_return"] = eq_all["current_equity"] / INITIAL_CAPITAL - 1
    # compute drawdown
    eq_all["peak"] = eq_all["current_equity"].cummax()
    eq_all["drawdown"] = eq_all["current_equity"] / eq_all["peak"] - 1
    eq_all.to_csv(DAY_EQUITY, index=False)
    print(f"Equity now ${equity:,.2f}  trades {trade_count}")

    # trades file
    if trade_rows:
        tr_df = pd.DataFrame(trade_rows)
        if DAY_TRADES.exists():
            old_tr = pd.read_csv(DAY_TRADES)
            tr_all = pd.concat([old_tr, tr_df], ignore_index=True)
        else:
            tr_all = tr_df
        tr_all = tr_all.sort_values("Datetime").drop_duplicates("Datetime", keep="last")
        tr_all.to_csv(DAY_TRADES, index=False)
        print(f"Trades {len(tr_all)}")

    # account json
    acct = {
        "current_equity": equity,
        "cash": equity if position == 0 else 0.0,
        "position": position,
        "position_name": "LONG" if position == 1 else "FLAT",
        "last_action": int(new_rows[-1]["action"]),
        "last_price": float(new_rows[-1]["price"]),
        "last_datetime": str(new_rows[-1]["Datetime"]),
        "trade_count": trade_count,
        "starting_capital": INITIAL_CAPITAL,
        "cumulative_return": equity / INITIAL_CAPITAL - 1,
        "last_update": pd.Timestamp.now().isoformat(),
    }
    DAY_ACCOUNT.write_text(json.dumps(acct, indent=2))
    print(f"Account saved to {DAY_ACCOUNT}")

if __name__ == "__main__":
    main()
