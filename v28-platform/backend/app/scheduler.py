"""
Background scheduler.

Rules:
  - AUTO-UPDATE is ON by default (platform_state.json: auto_update=true).
    The user never has to click anything: the platform watches the real
    market calendar and, once each trading day's session has closed,
    runs the real daily pipeline (real yfinance data -> real feature
    build -> real safety gate -> real V28 forward inference -> real
    report) exactly once for that date.
  - Immediately after that day's decision is recorded, it kicks off one
    automatic challenger training cycle (trainer.py), and while the
    market is CLOSED it keeps challenger cycles running back-to-back all
    night — always on REAL market data (data/market_features_v14.csv,
    built from yfinance daily bars). It never touches the frozen model.
  - The legacy "paper trading enabled" switch still works and is OR-ed
    with auto-update; turning BOTH off fully stops the loop.
"""
from __future__ import annotations

import json
import threading
import time

from . import config, experience, market_hours, repo_bridge, trainer
try:
    from . import trainer_day
except Exception:
    trainer_day = None  # fallback if day env not ready

_thread: threading.Thread | None = None
_stop = threading.Event()
_last_run_log: list[dict] = []


def _read_state() -> dict:
    if config.STATE_FILE.exists():
        state = json.loads(config.STATE_FILE.read_text())
    else:
        state = {"enabled": False, "last_pipeline_date": None}
    # AUTO-UPDATE defaults to ON: the daily pipeline + training loop runs
    # itself after every real market close with zero clicks. The legacy
    # "enabled" flag is still honored (OR-ed together below).
    state.setdefault("auto_update", True)
    # Closed-market (overnight) training defaults to ON whenever the loop
    # is active, unless the user has explicitly turned it off.
    state.setdefault("closed_market_training_enabled", True)
    state.setdefault("day_trading_enabled", False)
    return state


def _write_state(state: dict) -> None:
    config.PLATFORM_DIR.mkdir(parents=True, exist_ok=True)
    config.STATE_FILE.write_text(json.dumps(state, indent=2))


def is_enabled() -> bool:
    return _read_state().get("enabled", False)


def set_enabled(value: bool) -> dict:
    state = _read_state()
    state["enabled"] = value
    _write_state(state)
    return state


def is_auto_update_enabled() -> bool:
    """Master auto-update switch (default ON). While on, the daily real-data
    pipeline runs itself after each market close and the challenger keeps
    training overnight — no 'Run Today' click ever needed."""
    return _read_state().get("auto_update", True)


def set_auto_update_enabled(value: bool) -> dict:
    state = _read_state()
    state["auto_update"] = value
    _write_state(state)
    return state


def _loop_active(state: dict | None = None) -> bool:
    """The scheduler acts when EITHER the new auto-update switch OR the
    legacy paper-trading switch is on."""
    s = state if state is not None else _read_state()
    return bool(s.get("auto_update", True) or s.get("enabled", False))


def is_closed_market_training_enabled() -> bool:
    """Separate from the main paper-trading switch: this specifically
    controls whether the overnight/closed-market challenger-training loop
    is allowed to keep queuing new cycles. Paper trading (real daily
    inference) is unaffected either way."""
    return _read_state().get("closed_market_training_enabled", True)


def set_closed_market_training_enabled(value: bool) -> dict:
    state = _read_state()
    state["closed_market_training_enabled"] = value
    _write_state(state)
    return state


def is_day_trading_enabled() -> bool:
    return _read_state().get("day_trading_enabled", False)


def set_day_trading_enabled(value: bool) -> dict:
    state = _read_state()
    state["day_trading_enabled"] = value
    _write_state(state)
    return state


def recent_runs(n: int = 20) -> list[dict]:
    return _last_run_log[-n:]


def _record(entry: dict) -> None:
    entry["at"] = time.time()
    _last_run_log.append(entry)
    del _last_run_log[:-100]


def _run_once_if_due() -> None:
    state = _read_state()
    if not _loop_active(state):
        return

    today = market_hours.now_et().date().isoformat()
    if state.get("last_pipeline_date") == today:
        return  # already ran today
    if not market_hours.is_past_daily_run_time():
        return  # session hasn't closed yet, or it's not a trading day

    ok, reason = repo_bridge.is_connected()
    if not ok:
        _record({"type": "pipeline", "ok": False, "reason": reason})
        return

    steps = repo_bridge.run_daily_pipeline()
    all_ok = all(r.ok for _, r in steps)
    _record({"type": "pipeline", "ok": all_ok, "steps": [(name, r.ok) for name, r in steps]})

    if not all_ok:
        return  # don't advance last_pipeline_date or train on a failed run

    state["last_pipeline_date"] = today
    _write_state(state)

    try:
        n = experience.rebuild_experience_dataset()
        _record({"type": "experience_rebuild", "ok": True, "rows": n})
    except Exception as exc:  # noqa: BLE001
        _record({"type": "experience_rebuild", "ok": False, "error": str(exc)})

    # Kick off the first overnight training cycle right after today's real
    # decision landed. _run_continuous_training_if_market_closed() takes it
    # from here and keeps queuing more cycles back-to-back all night.
    trainer.train_async(triggered_by="scheduler_daily")
    _record({"type": "challenger_training", "ok": True, "note": "started in background"})


def _run_continuous_training_if_market_closed() -> None:
    """While auto-update (or legacy paper trading) is active and the market
    is CLOSED, keep the challenger permanently in training: as soon as one
    cycle finishes, queue the next one. The moment the market OPENS, this
    stops queuing new cycles — training is off for the day and the platform
    just waits for the next close to run real inference on live data. A
    cycle already in flight when the open happens is left to finish on its
    own; it just isn't replaced with another. Training always uses the real
    historical market dataset (market_features_v14.csv from yfinance bars).
    """
    if not _loop_active():
        return
    if not is_closed_market_training_enabled():
        return  # user has explicitly turned closed-market training off
    if market_hours.is_market_open():
        return  # market just opened -> auto-switch to real market data, stop queuing training
    if trainer.get_status()["state"] == "training":
        return  # a cycle is already running, nothing to queue yet

    trainer.train_async(triggered_by="scheduler_overnight")
    _record({"type": "overnight_challenger_training", "ok": True, "note": "queued next cycle (market closed)"})


def _run_day_training_if_due() -> None:
    """When day trading is enabled, keep the day model training continuously
    (more training) — uses intraday 5m features, $10 start, flat at close.
    Runs in parallel to daily challenger training."""
    if not is_day_trading_enabled():
        return
    if trainer_day is None:
        return
    if trainer_day.get_status()["state"] == "training":
        return
    # throttle: don't spam if just finished, wait 60s
    # we use _last_run_log to check recent day_training
    recent = [r for r in _last_run_log[-5:] if r.get("type") == "day_training"]
    if recent and time.time() - recent[-1].get("at", 0) < 60:
        return
    trainer_day.train_async(triggered_by="scheduler_day")
    _record({"type": "day_training", "ok": True, "note": "queued day model training ($10 start, intraday 5m)"})


_last_day_run = 0.0

def _run_day_trading_if_due() -> None:
    """When day-trading is enabled and market is OPEN, run the intraday
    5m pipeline frequently. Throttled to once per ~4 minutes so we don't
    spam the same bar, but fast enough to show live buy/sell/hold."""
    global _last_day_run
    if not is_day_trading_enabled():
        return
    if not market_hours.is_market_open():
        return
    now = time.time()
    if now - _last_day_run < 240:  # 4 min throttle (5m bars)
        return
    ok, reason = repo_bridge.is_connected()
    if not ok:
        _record({"type": "day_trading", "ok": False, "reason": reason})
        return
    _last_day_run = now
    steps = repo_bridge.run_day_pipeline()
    all_ok = all(r.ok for _, r in steps) if steps else False
    _record({"type": "day_trading", "ok": all_ok, "steps": [(n, r.ok) for n, r in steps]})


def current_mode() -> dict:
    """Single source of truth for the UI's mode indicator: is the platform
    right now training on historical data because the market is closed,
    or using real live market data because it's open (or something else
    entirely, like being fully disabled)?"""
    enabled = is_enabled()
    auto = is_auto_update_enabled()
    cmt_enabled = is_closed_market_training_enabled()
    day_enabled = is_day_trading_enabled()
    market_open = market_hours.is_market_open()
    is_trading_day = market_hours.is_trading_day()
    training_now = trainer.get_status()["state"] == "training"

    if day_enabled and market_open:
        return {
            "mode": "day_trading",
            "label": "DAY TRADING — live 5m",
            "detail": "Market is open and day-trading is ON — AI updates every ~5m intraday (BOUGHT/SOLD/HELD each bar), flat at close.",
        }
    if not (auto or enabled):
        return {
            "mode": "disabled",
            "label": "Auto-update OFF",
            "detail": "Auto-update is off — nothing runs automatically. Turn it on (or enable paper trading) to resume.",
        }
    if market_open:
        return {
            "mode": "live_market_data",
            "label": "Using real market data",
            "detail": "Market is open — closed-market training is paused; today's real decision runs after the close.",
        }
    if not cmt_enabled:
        return {
            "mode": "closed_market_training_off",
            "label": "Closed-market training OFF",
            "detail": "Market is closed and closed-market training is turned off. The AI is idle until the next open/close cycle.",
        }
    if training_now:
        return {
            "mode": "closed_market_training",
            "label": "Training (market closed)",
            "detail": "Market is closed — the challenger is training on historical data and will auto-switch to real data at the open.",
        }
    return {
        "mode": "closed_market_training_idle",
        "label": "Closed-market training ON",
        "detail": ("Market is closed. Waiting to queue the next training cycle." if is_trading_day
                   else "Weekend/holiday — training queues will resume the next trading-day close."),
    }


def _loop():
    while not _stop.is_set():
        try:
            _run_once_if_due()
            _run_continuous_training_if_market_closed()
            _run_day_trading_if_due()
            _run_day_training_if_due()
        except Exception as exc:  # noqa: BLE001
            _record({"type": "scheduler_error", "ok": False, "error": str(exc)})
        _stop.wait(config.SCHEDULER_POLL_SECONDS)


def start():
    global _thread
    if _thread and _thread.is_alive():
        return
    _stop.clear()
    _thread = threading.Thread(target=_loop, daemon=True)
    _thread.start()


def stop():
    _stop.set()
