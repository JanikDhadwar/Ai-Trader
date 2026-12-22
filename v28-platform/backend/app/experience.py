"""
Turns each real day of paper trading into a row of the experience dataset
(product plan section 8), scored using whatever reward configuration is
currently active (section 4). This file never touches the frozen model —
it only reads the real log/equity/trade CSVs the repo already writes and
appends derived rows to a platform-owned CSV.
"""
from __future__ import annotations

import json

import pandas as pd

from . import config


DEFAULT_REWARD_CONFIG = {
    "correct_prediction": 10.0,
    "incorrect_prediction": -10.0,
    "profitable_trade": 5.0,
    "losing_trade": -5.0,
    "beat_benchmark": 10.0,
    "excessive_drawdown": -10.0,
    "drawdown_threshold_pct": 10.0,
}


def load_reward_config() -> dict:
    if config.REWARD_CONFIG_FILE.exists():
        return json.loads(config.REWARD_CONFIG_FILE.read_text())
    return dict(DEFAULT_REWARD_CONFIG)


def save_reward_config(cfg: dict) -> dict:
    config.PLATFORM_DIR.mkdir(parents=True, exist_ok=True)
    merged = {**DEFAULT_REWARD_CONFIG, **cfg}
    config.REWARD_CONFIG_FILE.write_text(json.dumps(merged, indent=2))
    return merged


def rebuild_experience_dataset() -> int:
    """Recomputes the full experience dataset from the real paper log +
    equity + trades + SPY benchmark. Idempotent — safe to call after every
    daily pipeline run. Returns row count."""
    if not config.PAPER_LOG_FILE.exists() or not config.PAPER_EQUITY_FILE.exists():
        return 0

    log = pd.read_csv(config.PAPER_LOG_FILE)
    equity = pd.read_csv(config.PAPER_EQUITY_FILE)
    if len(log) == 0 or len(equity) == 0:
        return 0

    spy = pd.read_csv(config.SPY_FILE, usecols=["Date", "Close"])
    spy["Date"] = pd.to_datetime(spy["Date"]).dt.normalize()
    spy = spy.drop_duplicates("Date", keep="last").set_index("Date")["Close"]
    spy_ret = spy.pct_change()

    log["date"] = pd.to_datetime(log["date"]).dt.normalize()
    equity["date"] = pd.to_datetime(equity["date"]).dt.normalize()
    merged = log.merge(equity, on="date", how="inner", suffixes=("", "_eq"))

    cfg = load_reward_config()
    merged = merged.sort_values("date").reset_index(drop=True)
    merged["next_price"] = merged["market_price"].shift(-1)
    merged["actual_direction_up"] = (merged["next_price"] > merged["market_price"])
    merged["predicted_up"] = merged["action"] == 1

    rows = []
    for r in merged.itertuples(index=False):
        reward = 0.0
        if pd.notna(getattr(r, "next_price")):
            correct = bool(getattr(r, "predicted_up")) == bool(getattr(r, "actual_direction_up"))
            reward += cfg["correct_prediction"] if correct else cfg["incorrect_prediction"]
        if getattr(r, "position_changed"):
            realized = getattr(r, "realized_pnl", 0.0) or 0.0
            reward += cfg["profitable_trade"] if realized > 0 else (cfg["losing_trade"] if realized < 0 else 0.0)
        dd = getattr(r, "maximum_drawdown", 0.0) or 0.0
        if dd * 100 <= -cfg["drawdown_threshold_pct"]:
            reward += cfg["excessive_drawdown"]
        d = getattr(r, "date")
        bench = spy_ret.get(d, None)
        if bench is not None and pd.notna(bench):
            model_ret = merged.loc[merged["date"] == d, "cumulative_return"]
        rows.append({
            "date": d,
            "action": getattr(r, "action"),
            "position": getattr(r, "position"),
            "market_price": getattr(r, "market_price"),
            "equity": getattr(r, "current_equity", None),
            "reward": round(reward, 4),
        })

    out = pd.DataFrame(rows)
    config.PLATFORM_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(config.EXPERIENCE_FILE, index=False)
    return len(out)
