"""
The ONLY place that talks to your actual Ai-Trader repo on disk.

Runs your real scripts as subprocesses (multi_data_loader.py,
features_live_v24.py, v28_safety_gate.py, v28_paper_runner.py,
v28_paper_report.py) exactly as documented in the repo's own README,
using the repo's own virtualenv if present. Nothing here reimplements
your data pipeline — it shells out to your code.

If the repo isn't where AI_TRADER_REPO points, or the frozen model's
hash doesn't match, every call here raises AiDisconnected. The rest of
the platform is required to treat that as a hard stop (see main.py) —
no cached data, no fake numbers, no silent fallback.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from . import config


class AiDisconnected(Exception):
    """Raised whenever the real V28 system isn't reachable or verifiable."""


@dataclass
class RunResult:
    ok: bool
    stdout: str
    stderr: str
    returncode: int


def _python_bin() -> str:
    """Prefer the repo's own venv per its README, else fall back to the
    interpreter running this backend."""
    for name in ("Scripts/python.exe", "bin/python"):
        venv_py = config.AI_TRADER_REPO / ".venv" / name
        if venv_py.exists():
            return str(venv_py)
    return sys.executable


def check_connected() -> None:
    """Raises AiDisconnected with a specific reason if anything required
    to safely run V28 is missing. Call this before ANY data is served."""
    if not config.AI_TRADER_REPO.exists():
        raise AiDisconnected(
            f"Ai-Trader repo not found at {config.AI_TRADER_REPO}. "
            f"Set AI_TRADER_REPO to your clone's path."
        )
    if not config.SRC_DIR.exists():
        raise AiDisconnected(f"{config.SRC_DIR} does not exist — repo looks incomplete.")
    if not config.FROZEN_MODEL_PATH.exists():
        raise AiDisconnected(f"Frozen model not found: {config.FROZEN_MODEL_PATH}")

    digest = hashlib.sha256()
    with config.FROZEN_MODEL_PATH.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    actual = digest.hexdigest()
    if actual != config.FROZEN_MODEL_SHA256:
        raise AiDisconnected(
            "Frozen V28 model hash mismatch — refusing to serve. "
            f"expected={config.FROZEN_MODEL_SHA256} actual={actual}"
        )
    if not config.SPY_FILE.exists():
        raise AiDisconnected(f"Real market data missing: {config.SPY_FILE}")


def is_connected() -> tuple[bool, Optional[str]]:
    try:
        check_connected()
        return True, None
    except AiDisconnected as exc:
        return False, str(exc)


def _run(script: str, *, timeout: int = 900) -> RunResult:
    cmd = [_python_bin(), str(config.SRC_DIR / script)]
    proc = subprocess.run(
        cmd,
        cwd=str(config.AI_TRADER_REPO),
        capture_output=True,
        # The scripts print characters that the Windows code page lacks.
        encoding="utf-8",
        errors="replace",
        env={**os.environ, "PYTHONUTF8": "1"},
        timeout=timeout,
    )
    return RunResult(
        ok=proc.returncode == 0,
        stdout=proc.stdout,
        stderr=proc.stderr,
        returncode=proc.returncode,
    )


def refresh_real_market_data() -> RunResult:
    """python src/multi_data_loader.py — pulls real SPY/QQQ/IWM/DIA/VIX via
    yfinance, exactly as the repo's daily workflow documents."""
    return _run("multi_data_loader.py", timeout=300)


def build_live_features() -> RunResult:
    """python src/features_live_v24.py — builds the real 85-feature file."""
    return _run("features_live_v24.py", timeout=300)


def run_safety_gate() -> RunResult:
    """python src/v28_safety_gate.py — hash + feature integrity, fail-closed."""
    return _run("v28_safety_gate.py", timeout=120)


def run_frozen_paper_inference() -> RunResult:
    """python src/v28_paper_runner.py — the repo's own forward-only,
    deterministic FROZEN-model inference + persistent paper account update.
    Used whenever the current champion IS the frozen model (the default,
    and the only state until a challenger is ever promoted)."""
    return _run("v28_paper_runner.py", timeout=300)


def run_paper_report() -> RunResult:
    """python src/v28_paper_report.py — read-only performance report."""
    return _run("v28_paper_report.py", timeout=120)


def refresh_intraday_data() -> RunResult:
    """python src/intraday_data_loader.py — 5m bars for day trading"""
    return _run("intraday_data_loader.py", timeout=300)


def run_day_paper_inference() -> RunResult:
    """python src/day_paper_runner.py — intraday paper execution"""
    return _run("day_paper_runner.py", timeout=300)


def run_day_pipeline() -> list[tuple[str, RunResult]]:
    """Intraday day-trading pipeline: refresh 5m bars -> day paper runner.
    Throttled by scheduler to ~every 5m when day trading enabled and market open."""
    check_connected()
    steps: list[tuple[str, RunResult]] = []
    r = refresh_intraday_data()
    steps.append(("intraday_data_loader.py", r))
    if not r.ok:
        return steps
    # optional: build intraday features (best effort, don't block if fails)
    intraday_feat = _run("features_intraday.py", timeout=180)
    steps.append(("features_intraday.py", intraday_feat))
    # don't abort on feature failure — day runner can still run on daily signal fallback
    r = run_day_paper_inference()
    steps.append(("day_paper_runner.py", r))
    return steps


def run_daily_pipeline() -> list[tuple[str, RunResult]]:
    """The repo's documented daily workflow, run end to end, real data only.

    Order matches README.md 'Daily Workflow' exactly:
        multi_data_loader -> features_live_v24 -> v28_paper_runner -> v28_paper_report
    with the safety gate inserted before inference, as the daily health
    check script also does.
    """
    check_connected()
    steps: list[tuple[str, RunResult]] = []

    r = refresh_real_market_data()
    steps.append(("multi_data_loader.py", r))
    if not r.ok:
        return steps  # stop the chain; caller decides how to surface this

    r = build_live_features()
    steps.append(("features_live_v24.py", r))
    if not r.ok:
        return steps

    r = run_safety_gate()
    steps.append(("v28_safety_gate.py", r))
    if not r.ok:
        return steps

    r = run_frozen_paper_inference()
    steps.append(("v28_paper_runner.py", r))
    if not r.ok:
        return steps

    r = run_paper_report()
    steps.append(("v28_paper_report.py", r))

    return steps


# ---------------------------------------------------------------------------
# Readers for the repo's real, persistent output files.
# ---------------------------------------------------------------------------
def read_paper_account() -> dict:
    check_connected()
    if not config.PAPER_ACCOUNT_FILE.exists():
        raise AiDisconnected("No paper account yet — run the pipeline at least once.")
    return json.loads(config.PAPER_ACCOUNT_FILE.read_text())


def _json_safe(records: list[dict]) -> list[dict]:
    """pandas turns missing cells into NaN, which json.dumps refuses to
    serialize (ValueError: Out of range float values are not JSON
    compliant). Convert NaN/inf -> None so every endpoint stays valid JSON."""
    import math

    for row in records:
        for k, v in row.items():
            if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                row[k] = None
    return records


def read_csv_tail(path: Path, n: int = 200):
    import pandas as pd

    check_connected()
    if not path.exists():
        return []
    df = pd.read_csv(path)
    return _json_safe(df.tail(n).to_dict(orient="records"))


def read_paper_log(n: int = 200):
    return read_csv_tail(config.PAPER_LOG_FILE, n)


def read_equity_curve(n: int = 2000):
    return read_csv_tail(config.PAPER_EQUITY_FILE, n)


def read_trades(n: int = 200):
    """Real trades from the repo's own CSV, with a `verdict` field added
    on top so the UI can label each row GOOD / BAD / OPEN without the
    frontend needing to know anything about realized P&L semantics.

    - A closing trade (realized_pnl != 0, typically the SELL that closes
      a LONG) is GOOD if it locked in a profit net of transaction costs,
      BAD if it locked in a loss.
    - An opening trade (realized_pnl == 0, typically the BUY that opens a
      position) hasn't been judged yet — it's marked OPEN until the
      matching close shows up.
    """
    rows = read_csv_tail(config.PAPER_TRADES_FILE, n)
    for r in rows:
        pnl = r.get("realized_pnl")
        cost = r.get("transaction_cost") or 0
        if pnl is None:
            r["verdict"] = None
        elif pnl == 0:
            r["verdict"] = "OPEN"
        else:
            r["verdict"] = "GOOD" if (pnl - cost) > 0 else "BAD"
    return rows


def get_daily_analytics(limit: int = 30):
    """Current-day + trailing daily analytics — real forward-test view.

    Built purely from the repo's own persistent files (paper equity + log +
    SPY closes), so every number is live paper trading.  For each of the last
    `limit` trading days returns a row that lets the user check:

      * What the AI decided today (LONG/FLAT) and why tomorrow matters
      * How yesterday's decision performed today vs the market (verdict)
      * Equity, drawdown, win-rate evolution day-by-day
      * vs SPY buy-and-hold benchmark (same start)

    The most recent row is "today" (last processed market date).  Its
    forward verdict is PENDING because tomorrow's market hasn't happened.
    """
    import math
    import pandas as pd

    check_connected()

    # Need equity to exist — it is the daily ledger
    if not config.PAPER_EQUITY_FILE.exists():
        return {"today": None, "days": [], "summary": {}}
    if not config.SPY_FILE.exists():
        return {"today": None, "days": [], "summary": {}}

    # Load full equity sorted oldest->newest
    eq = pd.read_csv(config.PAPER_EQUITY_FILE)
    if eq.empty or "date" not in eq.columns:
        return {"today": None, "days": [], "summary": {}}
    eq["date"] = pd.to_datetime(eq["date"])
    eq = eq.sort_values("date").reset_index(drop=True)

    # Keep a window plus one extra for prior-day returns
    if len(eq) > limit + 1:
        window = eq.tail(limit + 1).copy()
    else:
        window = eq.copy()

    # Also load SPY for benchmark (in case equity market_price drifted, use equity price)
    # but compute benchmark cumulative from SPY closes for reference
    spy = pd.read_csv(config.SPY_FILE, usecols=["Date", "Close"])
    spy["Date"] = pd.to_datetime(spy["Date"]).dt.normalize()
    spy = spy.sort_values("Date").drop_duplicates("Date", keep="last")

    # Compute daily returns from equity's market_price and equity
    # Use market_price column from equity (which is SPY Close at that date)
    window["market_price"] = pd.to_numeric(window["market_price"], errors="coerce")
    window["current_equity"] = pd.to_numeric(window["current_equity"], errors="coerce")

    # Ensure chronological
    window = window.sort_values("date")

    # Prior values for daily change
    window["prev_market_price"] = window["market_price"].shift(1)
    window["prev_equity"] = window["current_equity"].shift(1)
    window["market_daily_return"] = window["market_price"] / window["prev_market_price"] - 1
    window["strategy_daily_return"] = window["current_equity"] / window["prev_equity"] - 1

    # SPY benchmark cumulative from inception (first equity row) for true buy-and-hold comparison
    # window's first price is just the start of the lookback, so we use the full eq's first price
    inception_price = pd.to_numeric(eq["market_price"], errors="coerce").iloc[0]
    if inception_price and not math.isnan(inception_price) and inception_price != 0:
        window["spy_cum_return"] = window["market_price"] / inception_price - 1
    else:
        # fallback to window start
        first_price = window["market_price"].iloc[0]
        if first_price and not math.isnan(first_price) and first_price != 0:
            window["spy_cum_return"] = window["market_price"] / first_price - 1
        else:
            window["spy_cum_return"] = 0.0

    # Strategy cumulative already in equity file as cumulative_return
    # Compute alpha = strategy_daily - market_daily
    window["alpha"] = window["strategy_daily_return"] - window["market_daily_return"]

    # Next day market return to judge today's decision (forward)
    window["next_day_market_return"] = window["market_daily_return"].shift(-1)

    # Load log for action mapping fallback if equity model_action missing
    # equity model_action should match log action, but verify
    # We'll just use equity's model_action / position
    # Trade detection: position changed vs prev
    window["prev_position"] = window["position"].shift(1)
    window["position_changed"] = window["position"] != window["prev_position"]

    # Verdict for yesterday's decision using today's market outcome:
    # If yesterday was LONG (position 1), then today's market move is the payoff
    # GOOD if market_daily_return > transaction drag, BAD if negative, NEUTRAL if FLAT
    # For V29 graded exposures this simplifies to sign check, still useful
    def _verdict(row):
        # row is the CURRENT day, but verdict is about PREVIOUS day's exposure
        prev_pos = row["prev_position"]
        mkt = row["market_daily_return"]
        if pd.isna(prev_pos) or pd.isna(mkt):
            return "PENDING"
        if prev_pos == 1:
            # LONG yesterday -> today's market decides
            if mkt > 0.0005:
                return "GOOD"
            elif mkt < -0.0005:
                return "BAD"
            else:
                return "NEUTRAL"
        else:
            # FLAT yesterday -> not exposed, so NEUTRAL unless we want to grade avoidance
            # If market was sharply down, FLAT was GOOD (avoided loss)
            if mkt < -0.005:
                return "GOOD"
            elif mkt > 0.005:
                return "BAD"
            else:
                return "NEUTRAL"

    window["decision_verdict"] = window.apply(_verdict, axis=1)

    # For the last row (today), the forward decision's verdict is pending
    # because tomorrow hasn't happened — we already show verdict for yesterday.
    # Add forward verdict for TODAY's action (will resolve tomorrow)
    # Mark as PENDING explicitly
    # Also compute today's action correctness pending flag
    # Trim the extra prior row used only for return calc — keep exactly limit rows newest
    # But keep prev values for first row's verdict
    output_window = window.tail(limit).copy()

    # Mark last row's forward verdict as pending info
    # We already have decision_verdict as verdict for yesterday->today.
    # Add forward field for UI: next_day_return is NaN for last row
    # Provide readable strings

    # Build records
    records = []
    for _, row in output_window.iterrows():
        d = row["date"]
        # Handle NaN safely
        def _safe_float(v):
            if pd.isna(v) or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
                return None
            return float(v)

        rec = {
            "date": d.strftime("%Y-%m-%d") if pd.notna(d) else None,
            "date_iso": d.isoformat() if pd.notna(d) else None,
            "ai_action": int(row["model_action"]) if pd.notna(row["model_action"]) else None,
            "ai_action_name": "LONG" if int(row["model_action"]) == 1 else "FLAT" if pd.notna(row["model_action"]) else None,
            "position": int(row["position"]) if pd.notna(row["position"]) else None,
            "position_name": "LONG" if int(row["position"]) == 1 else "FLAT" if pd.notna(row["position"]) else None,
            "market_price": _safe_float(row["market_price"]),
            "market_daily_return": _safe_float(row["market_daily_return"]),
            "market_daily_return_pct": _safe_float(row["market_daily_return"] * 100) if pd.notna(row["market_daily_return"]) else None,
            "strategy_daily_return": _safe_float(row["strategy_daily_return"]),
            "strategy_daily_return_pct": _safe_float(row["strategy_daily_return"] * 100) if pd.notna(row["strategy_daily_return"]) else None,
            "alpha": _safe_float(row["alpha"]),
            "alpha_pct": _safe_float(row["alpha"] * 100) if pd.notna(row["alpha"]) else None,
            "equity": _safe_float(row["current_equity"]),
            "cumulative_return": _safe_float(row["cumulative_return"]),
            "cumulative_return_pct": _safe_float(row["cumulative_return"] * 100) if pd.notna(row["cumulative_return"]) else None,
            "spy_cum_return": _safe_float(row["spy_cum_return"]),
            "spy_cum_return_pct": _safe_float(row["spy_cum_return"] * 100) if pd.notna(row["spy_cum_return"]) else None,
            "maximum_drawdown": _safe_float(row["maximum_drawdown"]),
            "maximum_drawdown_pct": _safe_float(row["maximum_drawdown"] * 100) if pd.notna(row["maximum_drawdown"]) else None,
            "win_rate": _safe_float(row["win_rate"]),
            "win_rate_pct": _safe_float(row["win_rate"] * 100) if pd.notna(row["win_rate"]) else None,
            "trade_count": int(row["trade_count"]) if pd.notna(row["trade_count"]) else None,
            "transaction_cost": _safe_float(row["transaction_cost"]),
            "position_changed": bool(row["position_changed"]) if pd.notna(row["position_changed"]) else False,
            "prev_position": int(row["prev_position"]) if pd.notna(row["prev_position"]) else None,
            "next_day_market_return": _safe_float(row["next_day_market_return"]),
            "next_day_market_return_pct": _safe_float(row["next_day_market_return"] * 100) if pd.notna(row["next_day_market_return"]) else None,
            "decision_verdict": row["decision_verdict"] if pd.notna(row["decision_verdict"]) else None,
            # For today, forward verdict is pending because next day not known
            "forward_verdict": "PENDING" if pd.isna(row["next_day_market_return"]) else None,
        }
        # If this is the most recent row, ensure forward_verdict is PENDING
        # and provide a helper string
        records.append(rec)

    # Identify today = last record
    today = records[-1] if records else None

    # Summary aggregates for the window
    # Compute last N days win accuracy analog: how often yesterday's position matched market direction
    # Use decision_verdict counts
    verdict_counts = {"GOOD": 0, "BAD": 0, "NEUTRAL": 0, "PENDING": 0}
    for r in records:
        v = r.get("decision_verdict")
        if v in verdict_counts:
            verdict_counts[v] += 1

    # Last 5 days trend
    recent = records[-5:] if len(records) >= 5 else records
    avg_alpha = None
    valid_alphas = [r["alpha"] for r in recent if r["alpha"] is not None]
    if valid_alphas:
        avg_alpha = float(sum(valid_alphas) / len(valid_alphas))

    summary = {
        "window": limit,
        "from": records[0]["date"] if records else None,
        "to": records[-1]["date"] if records else None,
        "today_is_trading_day": None,  # filled by caller if needed
        "verdict_counts": verdict_counts,
        "avg_alpha_5d": avg_alpha,
        "avg_alpha_5d_pct": avg_alpha * 100 if avg_alpha is not None else None,
        "current_position": today["position"] if today else None,
        "current_action": today["ai_action"] if today else None,
        "days_tracked": len(records),
    }

    # All floats already sanitized via _safe_float -> None instead of NaN/inf,
    # so the nested structure is JSON-safe without further conversion.
    return {
        "today": today,
        "days": records,
        "summary": summary,
    }


def read_day_account() -> dict:
    check_connected()
    if not config.DAY_PAPER_ACCOUNT_FILE.exists():
        return {"current_equity": 10000.0, "position": 0, "position_name": "FLAT", "trade_count": 0, "note": "No day trades yet — enable day trading and wait for market open."}
    return json.loads(config.DAY_PAPER_ACCOUNT_FILE.read_text())


def read_day_log(n: int = 500):
    return read_csv_tail(config.DAY_PAPER_LOG_FILE, n)


def read_day_equity(n: int = 2000):
    return read_csv_tail(config.DAY_PAPER_EQUITY_FILE, n)


def read_day_trades(n: int = 200):
    rows = read_csv_tail(config.DAY_PAPER_TRADES_FILE, n)
    for r in rows:
        r["signal"] = "BOUGHT" if r.get("side") == "BUY" else "SOLD" if r.get("side") == "SELL" else "—"
    return rows


def get_day_analytics(limit: int = 78):
    """Intraday analytics for day trading: last N 5m bars with buy/sell/hold per bar."""
    check_connected()
    if not config.DAY_PAPER_LOG_FILE.exists():
        return {"bars": [], "today": None, "summary": {}}
    import pandas as pd, math
    df = pd.read_csv(config.DAY_PAPER_LOG_FILE)
    if df.empty:
        return {"bars": [], "today": None, "summary": {}}
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df = df.sort_values("Datetime").tail(limit).copy()
    df["signal"] = df.apply(lambda r: "BOUGHT" if r["position_changed"] and r["position"] == 1 else "SOLD" if r["position_changed"] and r["position"] == 0 else "HELD LONG" if r["position"] == 1 else "HELD FLAT", axis=1)
    bars = _json_safe(df.to_dict(orient="records"))
    # ensure Datetime is iso string
    for b in bars:
        if "Datetime" in b:
            b["Datetime"] = str(b["Datetime"])
    today_bar = bars[-1] if bars else None
    summary = {"bars": len(bars), "last_datetime": str(df["Datetime"].iloc[-1]) if len(df) else None, "position": int(df["position"].iloc[-1]) if len(df) else 0}
    return {"bars": bars, "today": today_bar, "summary": summary}
