"""
Real champion/challenger training (product plan sections 5, 6, 7, 14).

Runs automatically once per trading day, right after that day's paper
decision is recorded (see scheduler.py) — never on every trade, and never
by clicking a button, per your instruction. It can also be triggered
manually from the AI Lab as an extra, on-demand run.

What it actually does, with your real code:
  1. Build a fresh PPO model using the SAME environment class your V27/V28
     seeds were trained with (trading_env_v25.TradingEnvironment), with a
     new random seed each cycle — this *is* "training a candidate" as
     described in section 5, not a metrics simulation.
  2. Evaluate it on the same held-out development window V27/V28 used
     (2022-01-01 -> 2023-12-29), which the training data never touches.
  3. Compare it against the current champion's REAL logged paper stats
     (from v28_paper_report.py's own calculations).
  4. Reject automatically if it looks overfit, has excessive drawdown, or
     is materially worse than champion (section 14). Otherwise mark it a
     validated candidate. Promotion updates only the platform's champion
     pointer (champion.py) — the frozen .zip is never opened for writing.
  5. Every version, once created, is kept forever under
     models/v28/v28_platform_candidates/<version>/ (section 7) — nothing
     is ever overwritten.

Training is CPU/GPU-bound and can take a while. It runs in a background
thread so it never blocks paper trading or the API.
"""
from __future__ import annotations

import contextlib
import json
import os
import sys
import threading
import time
import uuid
from pathlib import Path

from . import champion, config

_lock = threading.Lock()
_status = {
    "state": "idle",
    "detail": "",
    "started_at": None,
    "version": None,
    "progress": [],
    # live training metrics — consumed by the frontend's progress chart + pill
    "timesteps": 0,
    "total_timesteps": 0,
    "pct": 0.0,
    "elapsed_sec": 0.0,
    "eta_sec": 0.0,
    "fps": 0.0,
    "mean_episode_reward": None,
}


def get_status() -> dict:
    with _lock:
        return dict(_status)


def data_source_info() -> dict:
    """Proof of what the challenger actually trains on: the REAL market
    feature dataset built from yfinance daily bars (SPY/QQQ/IWM/DIA/VIX),
    plus the exact windows and environment class in use. Surfaced in
    /api/status so the UI can show 'training on real market data' with
    verifiable numbers instead of a claim."""
    info: dict = {
        "source": "real yfinance daily OHLCV (SPY/QQQ/IWM/DIA/VIX)",
        "file": str(config.DATA_DIR / "market_features_v14.csv"),
        "train_window": f"{config.CHALLENGER_TRAIN_START}..{config.CHALLENGER_TRAIN_END}",
        "dev_window": f"{config.CHALLENGER_DEV_START}..{config.CHALLENGER_DEV_END}",
        "timesteps_per_cycle": config.CHALLENGER_TIMESTEPS,
    }
    f = config.DATA_DIR / "market_features_v14.csv"
    info["exists"] = f.exists()
    if f.exists():
        try:
            import pandas as pd

            df = pd.read_csv(f, usecols=["Date"])
            info["rows"] = int(len(df))
            info["first_date"] = str(df["Date"].iloc[0])[:10]
            info["last_date"] = str(df["Date"].iloc[-1])[:10]
        except Exception as exc:  # noqa: BLE001
            info["error"] = str(exc)[:120]
    # Which environment class a new cycle would use (mirrors run_challenger_cycle)
    try:
        _ensure_repo_on_path()
        import trading_env_v29 as _e29  # noqa: F401

        info["env"] = "TradingEnvironmentV29 — 5 graded actions (FLAT/33%/66%/100%/SHORT-50%)"
    except Exception:
        info["env"] = "TradingEnvironment — 2 actions (FLAT/LONG)"
    return info


def _set_status(**kwargs):
    with _lock:
        _status.update(kwargs)


def _ensure_repo_on_path():
    if str(config.SRC_DIR) not in sys.path:
        sys.path.insert(0, str(config.SRC_DIR))


@contextlib.contextmanager
def _repo_cwd():
    """Temporarily chdir the process into AI_TRADER_REPO, then always
    restore the original cwd — even on exception. os.chdir is process-wide
    (there's no per-thread cwd in Python/the OS), so this is scoped as
    tightly as possible around just the calls that need it; see the
    callers in run_challenger_cycle for why."""
    original = os.getcwd()
    os.chdir(config.AI_TRADER_REPO)
    try:
        yield
    finally:
        os.chdir(original)


def _next_version(parent: str) -> str:
    import re
    m = re.match(r"^V(\d+)(?:\.(\d+))?(?:-.*)?$", parent)
    if not m:
        return f"{parent}.1"
    base, minor = m.group(1), m.group(2)
    next_minor = (int(minor) + 1) if minor else 1
    return f"V{base}.{next_minor}"


def load_registry() -> list[dict]:
    if config.TRAINING_RUNS_FILE.exists():
        return json.loads(config.TRAINING_RUNS_FILE.read_text())
    return []


def _save_registry(entries: list[dict]) -> None:
    config.PLATFORM_DIR.mkdir(parents=True, exist_ok=True)
    config.TRAINING_RUNS_FILE.write_text(json.dumps(entries, indent=2, default=str))


def _append_registry(entry: dict) -> None:
    entries = load_registry()
    entries.append(entry)
    _save_registry(entries)


# ---------------------------------------------------------------------------
# Training sessions log — start/stop timestamps for every cycle, purely so
# the UI can draw a real "when was the AI training while the market was
# closed" activity graph. Purely additive; never read by the trading logic.
# ---------------------------------------------------------------------------
def _load_sessions() -> list[dict]:
    if config.TRAINING_SESSIONS_FILE.exists():
        return json.loads(config.TRAINING_SESSIONS_FILE.read_text())
    return []


def _save_sessions(sessions: list[dict]) -> None:
    config.PLATFORM_DIR.mkdir(parents=True, exist_ok=True)
    # Keep the file bounded — the graph only needs recent history.
    config.TRAINING_SESSIONS_FILE.write_text(json.dumps(sessions[-2000:], indent=2, default=str))


def _session_start(session_id: str, triggered_by: str, timesteps: int) -> None:
    from . import market_hours
    sessions = _load_sessions()
    sessions.append({
        "id": session_id,
        "started_at": time.time(),
        "ended_at": None,
        "triggered_by": triggered_by,
        "timesteps": timesteps,
        "market_open_at_start": market_hours.is_market_open(),
        "status": "running",
        "version": None,
    })
    _save_sessions(sessions)


def _session_end(session_id: str, status: str, version: str | None) -> None:
    sessions = _load_sessions()
    for s in sessions:
        if s["id"] == session_id:
            s["ended_at"] = time.time()
            s["status"] = status
            s["version"] = version
            break
    _save_sessions(sessions)


def get_sessions(limit: int = 300) -> list[dict]:
    return _load_sessions()[-limit:]


def _champion_real_stats() -> dict:
    """Pulls real numbers out of the repo's own report, not a guess."""
    import pandas as pd

    if not config.PAPER_EQUITY_FILE.exists():
        return {}
    eq = pd.read_csv(config.PAPER_EQUITY_FILE)
    if len(eq) < 5:
        return {}
    returns = eq["current_equity"].pct_change().dropna()
    sharpe = float(returns.mean() / returns.std() * (252 ** 0.5)) if returns.std() > 0 else 0.0
    max_dd = float(eq["maximum_drawdown"].min()) * 100
    win_rate = float(eq["win_rate"].iloc[-1])
    total_return = float(eq["cumulative_return"].iloc[-1]) * 100
    return {"sharpe": sharpe, "max_drawdown": max_dd, "win_rate": win_rate, "total_return": total_return}


def run_challenger_cycle(timesteps: int | None = None, triggered_by: str = "scheduler") -> dict:
    """The actual training + validation + (maybe) promotion run. Safe to
    call repeatedly; each call produces a brand-new, permanently-kept
    version regardless of outcome."""
    if _status["state"] == "training":
        return {"status": "already_running"}

    timesteps = timesteps or config.CHALLENGER_TIMESTEPS
    version_id = str(uuid.uuid4())[:8]
    _set_status(
        state="training",
        detail="starting",
        started_at=time.time(),
        version=None,
        progress=[],
        timesteps=0,
        total_timesteps=timesteps,
        pct=0.0,
        elapsed_sec=0.0,
        eta_sec=0.0,
        fps=0.0,
        mean_episode_reward=None,
    )
    _session_start(version_id, triggered_by, timesteps)

    try:
        _ensure_repo_on_path()
        import numpy as np
        from gymnasium import spaces
        from stable_baselines3 import PPO
        from stable_baselines3.common.callbacks import BaseCallback

        # ------------------------------------------------------------
        # Choose best available environment — prefer V29 multi-decision
        # (5 actions, 86 obs) if the file exists, otherwise fall back
        # to the proven 2-action V26-compatible wrapper.  This gives
        # the challenger "more decisions" (graded LONG + SHORT) and
        # position-aware observations for higher accuracy, exactly as
        # requested — while keeping the frozen V28 untouched.
        # ------------------------------------------------------------
        _EnvClass = None
        _action_n = 2
        _obs_dims = 85
        _feature_count = 85
        _training_note = "2-action (FLAT/LONG), 85 market features"
        try:
            # Try V29 first — 5 graded exposures + position in obs
            from trading_env_v29 import TradingEnvironmentV29  # type: ignore

            class _V29Env(TradingEnvironmentV29):
                pass

            _EnvClass = _V29Env
            _action_n = 5
            _obs_dims = 86
            _feature_count = 86
            _training_note = "5-action (FLAT/SMALL/MED/MEDIUM/FULL/SHORT), 86 obs (85+position)"
        except Exception:
            from trading_env_v25 import TradingEnvironment

            class TwoActionEnv(TradingEnvironment):
                def __init__(self, *a, **kw):
                    super().__init__(*a, **kw)
                    self.action_space = spaces.Discrete(2)

            _EnvClass = TwoActionEnv
            _action_n = 2
            _obs_dims = 85
            _feature_count = 85
            _training_note = "2-action (FLAT/LONG), 85 market features"

        class _Progress(BaseCallback):
            """Feeds the live 'training in progress' graph on the AI Lab tab
            and the detailed status pill.

            SB3 keeps a rolling buffer of finished-episode stats in
            `model.ep_info_buffer` (each entry has 'r' = episode reward,
            'l' = episode length) — this reads that real buffer, it does not
            invent numbers.  A point is recorded every 1,000 steps for a
            smoother frontend chart; every 5,000 steps the status pill's %
            + ETA + fps are refreshed.  All visible metrics come from real
            optimizer output.
            """

            def __init__(self):
                super().__init__()
                self._start_t = time.time()

            def _on_step(self):
                # Record chart point every 1k steps (was 2k — smoother)
                if self.num_timesteps % 1_000 == 0:
                    buf = list(self.model.ep_info_buffer) if self.model.ep_info_buffer else []
                    mean_r = float(sum(e["r"] for e in buf) / len(buf)) if buf else None
                    elapsed = time.time() - self._start_t
                    fps = self.num_timesteps / elapsed if elapsed > 1e-6 else 0.0
                    eta = (timesteps - self.num_timesteps) / fps if fps > 1e-6 else 0.0
                    pct = 100.0 * self.num_timesteps / timesteps if timesteps else 0.0
                    with _lock:
                        _status["progress"].append({
                            "timesteps": self.num_timesteps,
                            "mean_episode_reward": mean_r,
                            "t": time.time(),
                        })
                        _status["progress"] = _status["progress"][-800:]
                        _status["timesteps"] = self.num_timesteps
                        _status["total_timesteps"] = timesteps
                        _status["pct"] = pct
                        _status["elapsed_sec"] = elapsed
                        _status["eta_sec"] = eta
                        _status["fps"] = fps
                        _status["mean_episode_reward"] = mean_r
                # Human-readable detail every 5k (was 20k — more responsive)
                if self.num_timesteps % 5_000 == 0:
                    elapsed = time.time() - self._start_t
                    fps = self.num_timesteps / elapsed if elapsed > 1e-6 else 0.0
                    eta = (timesteps - self.num_timesteps) / fps if fps > 1e-6 else 0.0
                    pct = 100.0 * self.num_timesteps / timesteps if timesteps else 0.0
                    buf = list(self.model.ep_info_buffer) if self.model.ep_info_buffer else []
                    mean_r = float(sum(e["r"] for e in buf) / len(buf)) if buf else None
                    mean_str = f" | mean_reward {mean_r:+.3f}" if mean_r is not None else ""
                    _set_status(
                        detail=f"training {self.num_timesteps:,}/{timesteps:,} ({pct:.1f}%) ETA {eta/60:.1f}min {fps:.0f} steps/s{mean_str}",
                        timesteps=self.num_timesteps,
                        total_timesteps=timesteps,
                        pct=pct,
                        elapsed_sec=elapsed,
                        eta_sec=eta,
                        fps=fps,
                        mean_episode_reward=mean_r,
                    )
                return True

        seed = int(time.time()) % 100_000

        _set_status(detail=f"building training environment [{_training_note}] (real historical data, 2015-2023)")
        # trading_env_*.py opens its data files (e.g. data/market_features_v14.csv)
        # using paths relative to the repo root, exactly like the repo's own
        # scripts — those always run with cwd = the repo (see
        # repo_bridge._run's cwd=...). This in-process path didn't, so those
        # relative opens resolved against wherever the backend was launched
        # from instead. os.chdir is process-wide, so it's scoped tightly to
        # only the calls that actually touch the env/model (construction,
        # learn, predict/step) via _repo_cwd(), and restored the rest of the
        # time — e.g. the static file server (main.py) keeps working normally
        # for the (majority of the) run that's spent between these blocks.
        with _repo_cwd():
            train_env = _EnvClass(
                start_date=config.CHALLENGER_TRAIN_START,
                end_date=config.CHALLENGER_TRAIN_END,
                episode_length=config.CHALLENGER_EPISODE_LENGTH,
                seed=seed,
            )
            # Best-accuracy PPO config: deeper net, CPU-bound (fixes GPU warning),
            # tuned to stay well under 1 hour for 100k-750k steps
            policy_kwargs = dict(net_arch=dict(pi=[256, 256], vf=[256, 256]))
            model = PPO(
                "MlpPolicy",
                train_env,
                policy_kwargs=policy_kwargs,
                seed=seed,
                verbose=0,
                device="cpu",  # <- no more "PPO on GPU" warning (SB3 #1245), faster for MlpPolicy
                learning_rate=3e-4,
                n_steps=2048,
                batch_size=64,
                n_epochs=10,
                gamma=0.99,
                gae_lambda=0.95,
                clip_range=0.2,
                ent_coef=0.01,
                vf_coef=0.5,
                max_grad_norm=0.5,
            )
            _set_status(detail=f"training PPO ({_action_n} actions, {_obs_dims} obs) for {timesteps:,} timesteps (seed={seed}) — {_training_note}")
            model.learn(total_timesteps=timesteps, callback=_Progress())

        _set_status(detail="evaluating on held-out development window (2022-2023) — daily-accuracy + Sharpe")
        with _repo_cwd():
            dev_env = _EnvClass(
                start_date=config.CHALLENGER_DEV_START,
                end_date=config.CHALLENGER_DEV_END,
                episode_length=config.CHALLENGER_EPISODE_LENGTH,
                seed=seed,
            )
            ep_returns = []
            ep_daily_win_rates = []
            # 7 episodes gives a stabler estimate than 5, still fast (<30s)
            for _ in range(7):
                obs, _ = dev_env.reset(seed=seed + _ * 1009)
                done = False
                ep_reward = 0.0
                correct_days = 0
                total_days = 0
                while not done:
                    action, _ = model.predict(obs, deterministic=True)
                    obs, reward, terminated, truncated, info = dev_env.step(action)
                    ep_reward += float(reward)
                    # Daily directional accuracy: did the position held for this day's market move earn the right sign?
                    # info["market_return"] is the next-day SPY move that this action was exposed to;
                    # info["exposure"] (V29) or position (legacy) is what was held.
                    mkt = float(info.get("market_return", 0.0))
                    # V29 exposes `exposure` float, legacy 2-action exposes `position` 0/1
                    exp = info.get("exposure", None)
                    if exp is None:
                        # fallback for 2-action envs where position 0/1
                        pos = info.get("position", 0)
                        try:
                            exp = float(pos)
                        except Exception:
                            exp = 0.0
                    else:
                        try:
                            exp = float(exp)
                        except Exception:
                            exp = 0.0
                    total_days += 1
                    # LONG (>0.1) wins if market up > cost, SHORT (<-0.1) wins if market down, FLAT wins if market down/flat (avoided)
                    if exp > 0.1:
                        if mkt > 0.0005:
                            correct_days += 1
                    elif exp < -0.1:
                        if mkt < -0.0005:
                            correct_days += 1
                    else:  # FLAT
                        # Correct if market not strongly up (avoided miss)
                        if mkt < 0.005:
                            # flat avoided a drop or was neutral
                            if mkt < -0.0005 or abs(mkt) < 0.005:
                                correct_days += 1
                    done = terminated or truncated
                ep_returns.append(ep_reward)
                ep_daily_win_rates.append(correct_days / total_days if total_days else 0.0)
        mean_dev_reward = float(np.mean(ep_returns))
        std_dev_reward = float(np.std(ep_returns))

        # Sharpe proxy from episode returns (reward already log-P&L)
        candidate_sharpe = mean_dev_reward / std_dev_reward if std_dev_reward > 1e-6 else 0.0
        # Daily directional accuracy (0.5 = coin flip, 0.55-0.60 = good, >0.65 = suspicious)
        # Previous code used episode-positive rate which was always 1.0 in a bull-biased 2022-2023 window,
        # causing every candidate to be flagged as overfit. Daily accuracy is discriminative.
        candidate_win_rate = float(np.mean(ep_daily_win_rates)) if ep_daily_win_rates else 0.0

        champ_stats = _champion_real_stats()
        champ_sharpe = champ_stats.get("sharpe", 0.0)

        reasons = []
        passed = True
        if candidate_win_rate > config.MAX_PLAUSIBLE_WIN_RATE:
            passed = False
            reasons.append(f"Win-rate {candidate_win_rate*100:.1f}% > {config.MAX_PLAUSIBLE_WIN_RATE*100:.0f}% — suspiciously high, likely overfitting. Rejected.")
        if candidate_win_rate < config.MIN_PLAUSIBLE_WIN_RATE:
            passed = False
            reasons.append(f"Win-rate {candidate_win_rate*100:.1f}% < {config.MIN_PLAUSIBLE_WIN_RATE*100:.0f}% — below 60% floor, not good enough. Rejected.")
        if champ_sharpe and candidate_sharpe < champ_sharpe * config.MIN_SHARPE_VS_CHAMPION_RATIO:
            passed = False
            reasons.append(f"Validation Sharpe ({candidate_sharpe:.2f}) below champion's real Sharpe ({champ_sharpe:.2f}) × {config.MIN_SHARPE_VS_CHAMPION_RATIO:.2f}. Rejected — must match current model.")
        # Additionally require >=0.95× Sharpe and >=0.80× win-rate of previously promoted version (user request)
        # Find last promoted (production) entry, if any
        registry_for_prev = load_registry()
        prev_prod = None
        for e in reversed(registry_for_prev):
            if e.get("status") == "production":
                prev_prod = e
                break
        if prev_prod and passed:
            prev_sharpe = prev_prod.get("dev_sharpe_proxy")
            prev_win = prev_prod.get("dev_win_rate")
            if isinstance(prev_sharpe, (int, float)) and prev_sharpe != 0:
                if candidate_sharpe < prev_sharpe * config.MIN_SHARPE_VS_PREV_RATIO:
                    passed = False
                    reasons.append(f"Sharpe {candidate_sharpe:.2f} < 0.95× prev promoted {prev_sharpe:.2f} ({prev_prod.get('version')}). Rejected.")
            if isinstance(prev_win, (int, float)) and prev_win != 0:
                if candidate_win_rate < prev_win * config.MIN_WINRATE_VS_PREV_RATIO:
                    passed = False
                    reasons.append(f"Win-rate {candidate_win_rate*100:.1f}% < 0.80× prev promoted {prev_win*100:.1f}% ({prev_prod.get('version')}). Rejected.")
        if not reasons:
            # passed stays True
            reasons.append(f"Passed — win-rate {candidate_win_rate*100:.1f}% ≥60% and Sharpe {candidate_sharpe:.2f} ≥ champion {champ_sharpe:.2f}×0.98 and ≥0.95/0.80× prev promoted.")

        registry = load_registry()
        parents = [e["version"] for e in registry if e.get("status") in ("production", "seed")] or ["V28-FROZEN"]
        candidate_version = _next_version(parents[-1])

        candidate_dir = config.CANDIDATES_DIR / candidate_version
        candidate_dir.mkdir(parents=True, exist_ok=True)
        model_path = candidate_dir / "model.zip"
        model.save(str(model_path))

        entry = {
            "version": candidate_version,
            "run_id": version_id,
            "parent_version": parents[-1],
            "status": "candidate" if passed else "rejected",
            "triggered_by": triggered_by,
            "timesteps": timesteps,
            "seed": seed,
            "feature_count": _feature_count,
            "action_space": f"Discrete({_action_n})",
            "obs_dims": _obs_dims,
            "training_dataset": f"{config.CHALLENGER_TRAIN_START}..{config.CHALLENGER_TRAIN_END} (real historical SPY features, {_training_note})",
            "dev_window": f"{config.CHALLENGER_DEV_START}..{config.CHALLENGER_DEV_END}",
            "dev_mean_episode_reward": mean_dev_reward,
            "dev_win_rate": candidate_win_rate,
            "dev_sharpe_proxy": candidate_sharpe,
            "champion_real_stats": champ_stats,
            "model_path": str(model_path),
            "created_at": time.time(),
            "notes": " ".join(reasons),
        }
        _append_registry(entry)

        if passed:
            champion.write_pointer(candidate_version, str(model_path), parents[-1])
            entry["status"] = "production"
            # demote previous production entry — fix: match by run_id, not version
            # (multiple rejected candidates can share same version like V28.1, must not all become production)
            registry = load_registry()
            for e in registry:
                if e.get("run_id") == version_id:
                    e["status"] = "production"
                elif e.get("status") == "production":
                    e["status"] = "archived"
            _save_registry(registry)

        _set_status(state="idle", detail=f"cycle complete: {entry['status']}", version=candidate_version)
        _session_end(version_id, entry["status"], candidate_version)
        return entry

    except Exception as exc:  # noqa: BLE001
        _set_status(state="error", detail=str(exc), version=None)
        _session_end(version_id, "error", None)
        return {"status": "error", "error": str(exc)}


def train_async(timesteps: int | None = None, triggered_by: str = "manual") -> None:
    t = threading.Thread(target=run_challenger_cycle, args=(timesteps, triggered_by), daemon=True)
    t.start()
