"""
Champion/challenger pointer.

The Ai-Trader repo's own v28_paper_runner.py is hardcoded to the FROZEN
model on purpose (that's the whole point of "frozen") — it must never be
edited to point somewhere else. So the champion pointer, and the ability
to run inference with a *promoted* challenger, live entirely on the
platform side, in this file, as an additive layer:

  - No pointer file yet, or pointer says "FROZEN"  -> we call the repo's
    own v28_paper_runner.py unmodified (repo_bridge.run_frozen_paper_inference).
  - Pointer says a promoted candidate version -> we run inference
    ourselves, reusing the repo's own validation + PaperPortfolio +
    feature-schema code (imported directly from src/), but pointed at the
    candidate's model file instead of the frozen one.

The frozen .zip is never opened for writing, ever, anywhere in this file.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import config


def _ensure_repo_on_path():
    if str(config.SRC_DIR) not in sys.path:
        sys.path.insert(0, str(config.SRC_DIR))


def read_pointer() -> dict:
    if not config.CHAMPION_POINTER_FILE.exists():
        return {"version": "V28-FROZEN", "model_path": str(config.FROZEN_MODEL_PATH), "parent": ""}
    return json.loads(config.CHAMPION_POINTER_FILE.read_text())


def write_pointer(version: str, model_path: str, parent: str) -> None:
    config.PLATFORM_DIR.mkdir(parents=True, exist_ok=True)
    config.CHAMPION_POINTER_FILE.write_text(json.dumps({
        "version": version,
        "model_path": model_path,
        "parent": parent,
    }, indent=2))


def current_champion_is_frozen() -> bool:
    return read_pointer()["model_path"] == str(config.FROZEN_MODEL_PATH)


def run_promoted_champion_inference() -> dict:
    """Mirrors v28_paper_runner.py's forward-only logic exactly, but for a
    promoted (non-frozen) model file. Reuses the repo's own helpers so the
    feature schema, normalization, and account bookkeeping stay identical
    to what the frozen runner does — we don't reinvent any of that."""
    _ensure_repo_on_path()
    from stable_baselines3 import PPO
    from v28_paper_account import PaperPortfolio
    from v28_validation import find_features, validate_feature_schema, validate_feature_values

    pointer = read_pointer()
    model_path = Path(pointer["model_path"])
    if not model_path.exists():
        raise FileNotFoundError(f"Promoted champion model missing: {model_path}")

    df = pd.read_csv(config.LIVE_FEATURES_FILE)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").drop_duplicates(subset=["Date"], keep="last").reset_index(drop=True)

    features = find_features(df)
    validate_feature_schema(df, config.REFERENCE_FEATURE_FILE)

    existing_log = pd.DataFrame()
    if config.PAPER_LOG_FILE.exists():
        existing_log = pd.read_csv(config.PAPER_LOG_FILE)
        if len(existing_log):
            existing_log["date"] = pd.to_datetime(existing_log["date"])

    if len(existing_log):
        logged = set(existing_log["date"].dt.normalize().tolist())
        new_rows = df[~df["Date"].dt.normalize().isin(logged)].sort_values("Date").reset_index(drop=True)
    else:
        new_rows = df

    if len(new_rows) == 0:
        return {"status": "no_new_data"}

    train = df[(df["Date"] >= config.CHALLENGER_TRAIN_START) & (df["Date"] <= config.CHALLENGER_TRAIN_END)]
    train = train.dropna(subset=features)
    X_train = train[features].astype(np.float32).to_numpy()
    mean, std = np.nanmean(X_train, axis=0), np.nanstd(X_train, axis=0)
    std[std < 1e-8] = 1.0

    validate_feature_values(new_rows, features, "New model observation")
    X = new_rows[features].astype(np.float32).to_numpy()
    X = np.clip((X - mean) / std, -10.0, 10.0).astype(np.float32)

    model = PPO.load(str(model_path), device="cpu")
    if model.action_space.n != 2 or model.observation_space.shape != (len(features),):
        raise RuntimeError("Promoted champion model does not match the required V28 action/observation contract.")

    prices = pd.read_csv(config.SPY_FILE, usecols=["Date", "Close"])
    prices["Date"] = pd.to_datetime(prices["Date"]).dt.normalize()
    prices = prices.drop_duplicates("Date", keep="last").set_index("Date")["Close"]

    portfolio = PaperPortfolio(config.PAPER_ACCOUNT_FILE, config.PAPER_EQUITY_FILE, config.PAPER_TRADES_FILE)

    prev_position = int(existing_log["position"].iloc[-1]) if len(existing_log) else 0
    trade_count = int(existing_log["trade_count"].iloc[-1]) if len(existing_log) else 0
    rows = []
    for i in range(len(new_rows)):
        action = int(np.asarray(model.predict(X[i], deterministic=True)[0]).item())
        new_position = 1 if action == 1 else 0
        changed = new_position != prev_position
        trade_count += int(changed)
        date = new_rows["Date"].iloc[i]
        rows.append({
            "date": date, "action": action, "position": new_position,
            "position_changed": changed, "trade_count": trade_count,
            "model": model_path.name, "model_sha256": "", "champion_version": pointer["version"],
        })
        prev_position = new_position

    new_log = pd.DataFrame(rows)
    combined = pd.concat([existing_log, new_log], ignore_index=True) if len(existing_log) else new_log
    combined["date"] = pd.to_datetime(combined["date"])
    combined = combined.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
    config.PAPER_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(config.PAPER_LOG_FILE, index=False)

    for row in new_log.sort_values("date").itertuples(index=False):
        d = pd.Timestamp(row.date).normalize()
        if d in prices.index:
            portfolio.process(d, int(row.action), float(prices.loc[d]), str(d.date()))

    return {"status": "ok", "new_rows": len(new_rows), "champion_version": pointer["version"]}
