from __future__ import annotations

import tempfile
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from . import champion, config, experience, market_hours, repo_bridge, scheduler, trainer
try:
    from . import trainer_day
except Exception:
    trainer_day = None

app = FastAPI(title="V28 AI Trading Platform")

ALLOWED_HOSTS = {"localhost", "127.0.0.1"}


@app.middleware("http")
async def local_requests_only(request: Request, call_next):
    """The platform has no login, so only its own page on this computer may
    use it. The Host check stops a website that points its domain at
    127.0.0.1; the Origin check stops one that posts here directly."""
    host = request.headers.get("host", "")
    if host.rsplit(":", 1)[0] not in ALLOWED_HOSTS:
        return JSONResponse({"detail": "Host not allowed."}, status_code=403)
    origin = request.headers.get("origin")
    if request.method not in ("GET", "HEAD") and origin is not None and urlsplit(origin).netloc != host:
        return JSONResponse({"detail": "Origin not allowed."}, status_code=403)
    response = await call_next(request)
    response.headers["X-Frame-Options"] = "DENY"
    return response


@app.on_event("startup")
def on_startup():
    config.PLATFORM_DIR.mkdir(parents=True, exist_ok=True)
    scheduler.start()


def _require_connected():
    ok, reason = repo_bridge.is_connected()
    if not ok:
        raise HTTPException(status_code=503, detail={"connected": False, "reason": reason})


# ---------------------------------------------------------------------------
# Status — the ONE endpoint the frontend polls to decide whether to show the
# hard "AI DISCONNECTED" screen instead of any data.
# ---------------------------------------------------------------------------
@app.get("/api/status")
def get_status():
    ok, reason = repo_bridge.is_connected()
    pointer = champion.read_pointer() if ok else {}
    day_training = trainer_day.get_status() if trainer_day else {"state":"unavailable"}
    return {
        "connected": ok,
        "reason": reason,
        "auto_update_enabled": scheduler.is_auto_update_enabled(),
        "paper_trading_enabled": scheduler.is_enabled(),
        "day_trading_enabled": scheduler.is_day_trading_enabled(),
        "closed_market_training_enabled": scheduler.is_closed_market_training_enabled(),
        "mode": scheduler.current_mode(),
        "champion_version": pointer.get("version"),
        "champion_is_frozen": pointer.get("model_path") == str(config.FROZEN_MODEL_PATH),
        "market": market_hours.market_status(),
        "training": trainer.get_status(),
        "day_training": day_training,
        "training_data": trainer.data_source_info(),
        "recent_scheduler_activity": scheduler.recent_runs(10),
        "repo_path": str(config.AI_TRADER_REPO),
    }


# ---------------------------------------------------------------------------
# Auto-update — the master switch (default OFF). While on, the real daily
# pipeline runs itself once per trading day after the 16:15 ET close.
# Challenger training also needs the closed-market training switch.
# ---------------------------------------------------------------------------
@app.post("/api/auto-update/enable")
def enable_auto_update():
    return scheduler.set_auto_update_enabled(True)


@app.post("/api/auto-update/disable")
def disable_auto_update():
    return scheduler.set_auto_update_enabled(False)


# ---------------------------------------------------------------------------
# Day Trading — intraday 5m execution. When enabled and market open, the
# scheduler refreshes 5m bars every ~4-5m and appends to day_paper_* files
# (BOUGHT/SOLD/HELD per bar, flat at close). Paper only.
# ---------------------------------------------------------------------------
@app.post("/api/day-trading/enable")
def enable_day_trading():
    _require_connected()
    return scheduler.set_day_trading_enabled(True)


@app.post("/api/day-trading/disable")
def disable_day_trading():
    return scheduler.set_day_trading_enabled(False)


@app.get("/api/day-trading/status")
def day_trading_status():
    return {
        "enabled": scheduler.is_day_trading_enabled(),
        "market_open": market_hours.is_market_open(),
        "is_trading_day": market_hours.is_trading_day(),
    }


@app.post("/api/day-trading/run-now")
def run_day_now():
    _require_connected()
    if not scheduler.is_day_trading_enabled():
        raise HTTPException(400, "Enable day trading first.")
    steps = repo_bridge.run_day_pipeline()
    return {"ok": all(r.ok for _, r in steps), "steps": [{"script": n, "ok": r.ok, "stdout_tail": r.stdout[-1500:], "stderr_tail": r.stderr[-1500:]} for n, r in steps]}


@app.get("/api/day-trading/account")
def get_day_account():
    _require_connected()
    return repo_bridge.read_day_account()


@app.get("/api/day-trading/equity")
def get_day_equity(limit: int = 500):
    _require_connected()
    return repo_bridge.read_day_equity(limit)


@app.get("/api/day-trading/log")
def get_day_log(limit: int = 200):
    _require_connected()
    return repo_bridge.read_day_log(limit)


@app.get("/api/day-trading/trades")
def get_day_trades(limit: int = 100):
    _require_connected()
    return repo_bridge.read_day_trades(limit)


@app.get("/api/day-trading/analytics")
def get_day_analytics(limit: int = 78):
    _require_connected()
    limit = max(1, min(limit, 500))
    return repo_bridge.get_day_analytics(limit)


@app.get("/api/day-trading/bars")
def get_day_bars(limit: int = 200):
    _require_connected()
    import pandas as pd
    p = config.INTRADAY_DIR / f"SPY_{config.INTRADAY_INTERVAL}.csv"
    if not p.exists():
        return []
    df = pd.read_csv(p).tail(limit)
    return repo_bridge._json_safe(df.to_dict(orient="records"))


@app.get("/api/day-trading/training-status")
def day_training_status():
    if trainer_day is None:
        return {"state": "unavailable", "detail": "day env not ready"}
    return trainer_day.get_status()


@app.post("/api/day-trading/train")
def day_train_now():
    _require_connected()
    if trainer_day is None:
        raise HTTPException(503, "day trainer unavailable")
    if trainer_day.get_status()["state"] == "training":
        raise HTTPException(409, "day training already running")
    trainer_day.train_async(triggered_by="manual")
    return {"status": "started", "note": "day model training $10 start, 5m bars, flat at close"}


@app.get("/api/day-trading/training-log")
def day_training_log(lines: int = 80):
    p = Path(tempfile.gettempdir()) / "day_train.log"
    if not p.exists():
        return {"log": "", "note": "no log yet — training not started via src/train_day.py"}
    try:
        txt = p.read_text(encoding="utf-8", errors="replace")[-8000:]
        # tail lines
        all_lines = txt.splitlines()
        tail = "\n".join(all_lines[-lines:])
        return {"log": tail, "lines": len(all_lines)}
    except Exception as e:
        return {"log": "", "error": str(e)}


# ---------------------------------------------------------------------------
# Closed-market (overnight) training — a separate switch from the main
# paper-trading enable/disable. Turning this off just stops queuing new
# training cycles while the market is closed; it never touches real daily
# inference, and it always auto-switches to "live market data" mode the
# moment the market opens regardless of this setting.
# ---------------------------------------------------------------------------
@app.post("/api/training/closed-market/enable")
def enable_closed_market_training():
    return scheduler.set_closed_market_training_enabled(True)


@app.post("/api/training/closed-market/disable")
def disable_closed_market_training():
    return scheduler.set_closed_market_training_enabled(False)


@app.get("/api/training/sessions")
def get_training_sessions(limit: int = 300):
    return trainer.get_sessions(limit)


# ---------------------------------------------------------------------------
# Paper trading controls — only starts/stops the real scheduler. No trade,
# no data, no training happens unless this is enabled and the AI is
# actually connected.
# ---------------------------------------------------------------------------
@app.post("/api/trading/start")
def start_trading():
    _require_connected()
    state = scheduler.set_enabled(True)
    return state


@app.post("/api/trading/stop")
def stop_trading():
    state = scheduler.set_enabled(False)
    return state


@app.post("/api/trading/run-now")
def run_now():
    """Manual override: run today's real pipeline immediately instead of
    waiting for the after-close auto-run. Still real data only."""
    _require_connected()
    if not (scheduler.is_enabled() or scheduler.is_auto_update_enabled()):
        raise HTTPException(400, "Enable Auto-Update first.")
    steps = repo_bridge.run_daily_pipeline()
    ok = all(r.ok for _, r in steps)
    if ok:
        experience.rebuild_experience_dataset()
    return {
        "ok": ok,
        "steps": [{"script": name, "ok": r.ok, "stdout_tail": r.stdout[-2000:], "stderr_tail": r.stderr[-2000:]} for name, r in steps],
    }


# ---------------------------------------------------------------------------
# Real account / trades / equity / predictions — straight from the repo's
# own persistent files.
# ---------------------------------------------------------------------------
@app.get("/api/account")
def get_account():
    _require_connected()
    account = repo_bridge.read_paper_account()
    return account


@app.get("/api/trades")
def get_trades(limit: int = 100):
    _require_connected()
    return repo_bridge.read_trades(limit)


@app.get("/api/equity-curve")
def get_equity_curve(limit: int = 2000):
    _require_connected()
    return repo_bridge.read_equity_curve(limit)


@app.get("/api/predictions")
def get_predictions(limit: int = 100):
    _require_connected()
    return repo_bridge.read_paper_log(limit)


@app.get("/api/benchmark")
def get_benchmark(limit: int = 2000):
    _require_connected()
    import pandas as pd
    cols = ["Date", "Open", "High", "Low", "Close"]
    available = pd.read_csv(config.SPY_FILE, nrows=0).columns
    cols = [c for c in cols if c in available]  # tolerate older SPY.csv without OHLC
    spy = pd.read_csv(config.SPY_FILE, usecols=cols).tail(limit)
    return spy.to_dict(orient="records")


# ---------------------------------------------------------------------------
# Live SPY quote — REAL intraday price straight from yfinance while the
# market is open. Cached for 60s so we never hammer the feed; hard
# timeout so a slow feed can never hang the API; on any failure the UI
# simply hides the live strip and keeps showing the last real close.
# ---------------------------------------------------------------------------
_quote_cache: dict = {"t": 0.0, "data": {"available": False}}


@app.get("/api/live-quote")
def live_quote():
    import time as _time
    from concurrent.futures import ThreadPoolExecutor, TimeoutError as _Timeout

    now = _time.time()
    if now - _quote_cache["t"] < 60:
        return _quote_cache["data"]

    def _fetch():
        import yfinance as yf

        fi = yf.Ticker("SPY").fast_info
        last = float(fi["last_price"])
        prev = float(fi["previous_close"])
        return {
            "available": True,
            "symbol": "SPY",
            "price": last,
            "previous_close": prev,
            "change": last - prev if prev else None,
            "change_pct": (last / prev - 1) * 100 if prev else None,
            "ts": now,
        }

    try:
        with ThreadPoolExecutor(max_workers=1) as ex:
            fut = ex.submit(_fetch)
            data = fut.result(timeout=8)
    except Exception as exc:  # noqa: BLE001 — feed hiccup is not an error state
        data = {"available": False, "error": str(exc)[:200]}

    _quote_cache["t"] = now
    _quote_cache["data"] = data
    return data


# ---------------------------------------------------------------------------
# Reward configuration — feeds directly into how the daily experience
# dataset is scored (experience.py) and, indirectly, how challengers get
# judged during training.
# ---------------------------------------------------------------------------
@app.get("/api/reward-config")
def get_reward_config():
    return experience.load_reward_config()


@app.post("/api/reward-config")
def set_reward_config(cfg: dict):
    return experience.save_reward_config(cfg)


# ---------------------------------------------------------------------------
# AI Lab — model registry + training (paginated, 5 at a time per user request)
# ---------------------------------------------------------------------------
@app.get("/api/models")
def list_models(limit: int = 100, offset: int = 0, page: int | None = None, page_size: int | None = None):
    # Support both ?limit=&offset= and ?page=&page_size= (UI uses page)
    if page is not None:
        ps = page_size or 5
        offset = (max(1, page) - 1) * ps
        limit = ps
    # clamp
    limit = max(1, min(limit, 100))
    offset = max(0, offset)
    registry = trainer.load_registry()
    frozen_entry = {
        "version": "V28-FROZEN",
        "parent_version": "",
        "status": "production" if champion.current_champion_is_frozen() else "archived",
        "feature_count": 85,
        "training_dataset": "historical SPY (2015-01-01..2023-12-29)",
        "notes": "The original frozen model. Never retrained or modified by this platform.",
    }
    full = [frozen_entry] + registry
    # Newest first for UI? Keep file order but UI reverses; we slice after building full list then let UI handle pagination
    # For API pagination, slice here
    total = len(full)
    sliced = full[offset : offset + limit]
    # Include pagination headers via response? Keep simple: return sliced list but add total in header for UI if needed
    # To keep backward compat, if caller didn't ask for pagination (limit 100 default) return all
    # Frontend will request limit=5
    return sliced


@app.get("/api/models/paginated")
def list_models_paginated(page: int = 1, page_size: int = 5):
    registry = trainer.load_registry()
    frozen_entry = {
        "version": "V28-FROZEN",
        "parent_version": "",
        "status": "production" if champion.current_champion_is_frozen() else "archived",
        "feature_count": 85,
        "training_dataset": "historical SPY (2015-01-01..2023-12-29)",
        "notes": "The original frozen model. Never retrained or modified by this platform.",
    }
    full = [frozen_entry] + registry
    total = len(full)
    page = max(1, page)
    page_size = max(1, min(page_size, 20))
    offset = (page - 1) * page_size
    items = full[offset : offset + page_size]
    return {"items": items, "total": total, "page": page, "page_size": page_size, "pages": (total + page_size - 1) // page_size}


@app.post("/api/models/train")
def train_now():
    _require_connected()
    if trainer.get_status()["state"] == "training":
        raise HTTPException(409, "A training cycle is already running.")
    trainer.train_async(triggered_by="manual")
    return {"status": "started"}


@app.get("/api/models/training-status")
def training_status():
    return trainer.get_status()


@app.get("/api/experience")
def get_experience(limit: int = 500):
    _require_connected()
    import pandas as pd
    if not config.EXPERIENCE_FILE.exists():
        return []
    return pd.read_csv(config.EXPERIENCE_FILE).tail(limit).to_dict(orient="records")


# ---------------------------------------------------------------------------
# Daily Analytics — current day + trailing days, live paper truth
# ---------------------------------------------------------------------------
@app.get("/api/daily-analytics")
def get_daily_analytics(limit: int = 14):
    """Real per-day analytics for the current day + trailing window.

    This is what lets you check "how did the AI do today and will do
    tomorrow" in a real live market — every field comes from the repo's
    own persistent ledger (v28_paper_equity.csv + v28_paper_log.csv + SPY.csv),
    never a simulation.  The last row is always today (last processed market
    date); its forward verdict is PENDING until tomorrow's close.
    """
    _require_connected()
    limit = max(1, min(limit, 90))
    data = repo_bridge.get_daily_analytics(limit=limit)
    # Enrich with live market status so UI can label "market open/closed"
    try:
        from . import market_hours
        data["summary"]["today_is_trading_day"] = market_hours.is_trading_day()
        data["summary"]["market_open_now"] = market_hours.is_market_open()
        data["summary"]["now_et"] = market_hours.now_et().isoformat()
    except Exception:
        pass
    return data


@app.get("/api/daily-analytics/today")
def get_today_analytics():
    _require_connected()
    data = repo_bridge.get_daily_analytics(limit=14)
    return data.get("today") or {}


# ---------------------------------------------------------------------------
# Serve the dashboard
# ---------------------------------------------------------------------------
# Absolute path, resolved relative to this file — NOT the process's current
# working directory. Training temporarily chdir's the whole process into the
# Ai-Trader repo (see trainer.py), and a relative "static" here would break
# every page load for as long as that lasts, exactly as it did before.
_STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
app.mount("/", StaticFiles(directory=str(_STATIC_DIR), html=True), name="static")
