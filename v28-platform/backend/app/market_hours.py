"""
Real NYSE market-hours checks. Used to gate the scheduler so nothing
runs, trains, or shows data outside real trading activity.

V28 makes ONE decision per trading day from the daily SPY close (see the
Ai-Trader repo's v28_paper_runner.py) — it is not an intraday model. So
"runs while paper trading is enabled, market open to close" means: the
platform watches for the day's session to finish, then pulls that day's
real close and lets V28 make its one decision for the day. There is
nothing to show intraday because the model itself only ever looks at
daily bars — showing anything in between would mean inventing data,
which this platform refuses to do.

For a lightweight, dependency-free holiday check we hardcode NYSE full
closures for the current + next calendar year. If `pandas_market_calendars`
is installed, we prefer that instead for exact accuracy (recommended).
"""
from __future__ import annotations

import datetime as dt

from . import config

try:
    import pandas_market_calendars as mcal  # type: ignore
    _NYSE = mcal.get_calendar("NYSE")
except Exception:  # pragma: no cover - optional dependency
    _NYSE = None


# Minimal fallback holiday list if pandas_market_calendars isn't installed.
# Update yearly, or just install pandas_market_calendars (see ARCH_SETUP.md).
_FALLBACK_HOLIDAYS_2026 = {
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25",
    "2026-06-19", "2026-07-03", "2026-09-07", "2026-11-26", "2026-12-25",
}


def now_et() -> dt.datetime:
    return dt.datetime.now(config.MARKET_TZ)


def is_trading_day(day: dt.date | None = None) -> bool:
    day = day or now_et().date()
    if day.weekday() >= 5:
        return False
    if _NYSE is not None:
        sched = _NYSE.schedule(start_date=day.isoformat(), end_date=day.isoformat())
        return not sched.empty
    return day.isoformat() not in _FALLBACK_HOLIDAYS_2026


def is_market_open(moment: dt.datetime | None = None) -> bool:
    moment = moment or now_et()
    if not is_trading_day(moment.date()):
        return False
    open_t = moment.replace(hour=config.MARKET_OPEN[0], minute=config.MARKET_OPEN[1], second=0, microsecond=0)
    close_t = moment.replace(hour=config.MARKET_CLOSE[0], minute=config.MARKET_CLOSE[1], second=0, microsecond=0)
    return open_t <= moment <= close_t


def is_past_daily_run_time(moment: dt.datetime | None = None) -> bool:
    """True once today's close has happened and the buffer window has
    passed, i.e. it's safe to assume yfinance has posted the final bar."""
    moment = moment or now_et()
    if not is_trading_day(moment.date()):
        return False
    run_t = moment.replace(hour=config.DAILY_RUN_AFTER[0], minute=config.DAILY_RUN_AFTER[1], second=0, microsecond=0)
    return moment >= run_t


def market_status() -> dict:
    moment = now_et()
    return {
        "now_et": moment.isoformat(),
        "is_trading_day": is_trading_day(moment.date()),
        "is_market_open": is_market_open(moment),
        "is_past_daily_run_time": is_past_daily_run_time(moment),
        "next_daily_run_after": f"{config.DAILY_RUN_AFTER[0]:02d}:{config.DAILY_RUN_AFTER[1]:02d} ET",
    }
