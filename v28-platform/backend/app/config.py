"""
Central configuration for the V28 platform's real integration with the
Ai-Trader repo (https://github.com/JanikDhadwar/Ai-Trader).

Everything the backend needs to find your actual code/data lives here.
AI_TRADER_REPO defaults to the repo that contains this platform. Set it to
the absolute path of another clone to use that one instead.

Nothing in this file touches the frozen model. The frozen model file is
read-only from the platform's point of view, always.
"""
from __future__ import annotations

import os
from pathlib import Path
from zoneinfo import ZoneInfo

# ---------------------------------------------------------------------------
# Path to the Ai-Trader repo. Must contain src/, data/, models/.
# ---------------------------------------------------------------------------
AI_TRADER_REPO = Path(
    os.environ.get("AI_TRADER_REPO", str(Path(__file__).resolve().parents[3]))
).expanduser().resolve()

SRC_DIR = AI_TRADER_REPO / "src"
DATA_DIR = AI_TRADER_REPO / "data"
MODELS_DIR = AI_TRADER_REPO / "models"

# Frozen champion — NEVER written to, NEVER retrained, NEVER moved.
FROZEN_MODEL_PATH = MODELS_DIR / "v28" / "v28_seed_202_FROZEN.zip"
FROZEN_MODEL_SHA256 = "eb9c2dcd1e9cc1ac1ae85f1a4e759aae4aad57b10c9a0ce7a1320dfefd2245ad"

# Reference feature schema (85 V28 training features, in order).
REFERENCE_FEATURE_FILE = DATA_DIR / "market_features_v14.csv"
LIVE_FEATURES_FILE = DATA_DIR / "live_features_v24.csv"
SPY_FILE = DATA_DIR / "SPY.csv"

# Original repo outputs — read-only from the platform's perspective, these
# are produced by v28_paper_runner.py / v28_paper_account.py exactly as the
# repo already implements them. We never re-derive this data ourselves.
PAPER_LOG_FILE = DATA_DIR / "v28_paper_log.csv"
PAPER_ACCOUNT_FILE = DATA_DIR / "v28_paper_account.json"
PAPER_EQUITY_FILE = DATA_DIR / "v28_paper_equity.csv"
PAPER_TRADES_FILE = DATA_DIR / "v28_paper_trades.csv"

# Day-trading (intraday) — parallel to daily swing system.
INTRADAY_DIR = DATA_DIR / "intraday"
INTRADAY_INTERVAL = "5m"  # yfinance interval
INTRADAY_PERIOD = "60d"  # yfinance period for 5m (max ~60d)
INTRADAY_FEATURE_FILE = DATA_DIR / "intraday_features.csv"
DAY_PAPER_LOG_FILE = DATA_DIR / "day_paper_log.csv"
DAY_PAPER_ACCOUNT_FILE = DATA_DIR / "day_paper_account.json"
DAY_PAPER_EQUITY_FILE = DATA_DIR / "day_paper_equity.csv"
DAY_PAPER_TRADES_FILE = DATA_DIR / "day_paper_trades.csv"
DAY_TRADING_POLL_SECONDS = 60  # how often to check for a new 5m bar when day-trading enabled

# Platform-owned files — new, additive, namespaced so we never collide with
# or overwrite anything that ships with the Ai-Trader repo itself.
PLATFORM_DIR = DATA_DIR / "platform"
EXPERIENCE_FILE = PLATFORM_DIR / "experience_dataset.csv"
CHAMPION_POINTER_FILE = PLATFORM_DIR / "champion_pointer.json"
TRAINING_RUNS_FILE = PLATFORM_DIR / "training_runs.json"
TRAINING_SESSIONS_FILE = PLATFORM_DIR / "training_sessions.json"  # start/stop log, for the activity graph
REWARD_CONFIG_FILE = PLATFORM_DIR / "reward_config.json"
STATE_FILE = PLATFORM_DIR / "platform_state.json"  # is paper trading "enabled", is closed-market training "enabled"

CANDIDATES_DIR = MODELS_DIR / "v28" / "v28_platform_candidates"

# ---------------------------------------------------------------------------
# Market hours (NYSE). Real market, real hours — no synthetic clock.
# ---------------------------------------------------------------------------
MARKET_TZ = ZoneInfo("America/New_York")
MARKET_OPEN = (9, 30)
MARKET_CLOSE = (16, 0)

# When to run the daily pipeline: after the close, once yfinance has posted
# the day's final daily bar. A few minutes of buffer avoids racing the feed.
DAILY_RUN_AFTER = (16, 15)

# How often the scheduler checks whether it's time to run (seconds).
SCHEDULER_POLL_SECONDS = 60

# ---------------------------------------------------------------------------
# Auto-training (champion/challenger loop). Runs once per trading day,
# right after that day's paper decision is recorded — never more often,
# never touching the frozen model.
#
# Tuned for BEST accuracy within <1 hour on CPU:
#   - 5-action V29 (graded LONG + SHORT) + deeper [256,256] net
#   - 500k steps default ~= 30-45 min on a modern CPU, <60 min guaranteed
#   - Override with V28_CHALLENGER_TIMESTEPS env var (e.g. 750000 for ~50 min
#     max-accuracy run, or 100000 for a quick smoke test)
#   - If you use the console trainers (train_v29.py) you get 750k + linear LR
#     decay for the absolute best <1h result
# ---------------------------------------------------------------------------
CHALLENGER_TIMESTEPS = int(os.environ.get("V28_CHALLENGER_TIMESTEPS", "500000"))
CHALLENGER_EPISODE_LENGTH = 252
CHALLENGER_DEV_START = "2022-01-01"
CHALLENGER_DEV_END = "2023-12-29"
CHALLENGER_TRAIN_START = "2015-01-01"
CHALLENGER_TRAIN_END = "2023-12-29"

# Promotion safety thresholds (mirrors the repo's own v28_safety_gate.py /
# product-plan section 14 philosophy: never trust a candidate that looks
# too good, and never accept a regression).
MAX_PLAUSIBLE_WIN_RATE = 0.85  # >85% daily accuracy = overfit, auto-reject
MIN_PLAUSIBLE_WIN_RATE = 0.60  # <60% daily accuracy = not good enough, auto-reject (user request)
MAX_PLAUSIBLE_ACCURACY = 0.85
MIN_SHARPE_VS_CHAMPION_RATIO = 0.98  # candidate must be >= 98% of champion's Sharpe (same as current model, ratchets up)
MIN_SHARPE_VS_PREV_RATIO = 0.95  # candidate must be >= 95% of previously promoted's Sharpe
MIN_WINRATE_VS_PREV_RATIO = 0.80  # candidate must be >= 80% of previously promoted's win-rate
MAX_ACCEPTABLE_DRAWDOWN = -30.0
MODEL_REGISTRY_PAGE_SIZE = 5  # only show 5 models at a time in UI
