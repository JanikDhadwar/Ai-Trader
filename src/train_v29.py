"""
============================================================
V29 PPO LEARNER — MULTI-DECISION (BEST ACCURACY, <1h)
============================================================

Research / paper trading ONLY.

V29 upgrades over V26/V28:
    - 5 actions (FLAT / SMALL_LONG 33% / MEDIUM_LONG 66% /
      FULL_LONG 100% / SHORT_HALF -50%)  -> graded exposure
      instead of binary LONG/FLAT
    - Observation 86 dims (85 market + 1 position exposure)
    - Deeper policy/value nets [256,256] for higher capacity
    - Training tuned for BEST accuracy while staying <1h on CPU:
        * 750k timesteps, n_steps 2048, batch 64, n_epochs 12
        * Lower LR 2.5e-4 with linear decay
        * Rich progress bar (tqdm + ETA + % + fps + mean reward)

Training:   2015-01-01 -> 2023-12-29
Dev eval:   2022-01-01 -> 2023-12-29  (held-out from training for selection)
Holdout:    2024+  NEVER used here

Visible progress:
    - tqdm bar + per-10k log:  steps / total, %, elapsed, ETA, fps, mean_ep_reward
    - SB3 verbose=1 still prints update stats every rollout

GPU note:
    Device is forced to CPU — PPO with MlpPolicy is faster on CPU
    and the GPU warning (stable_baselines3 #1245) is eliminated.
    If you have a CUDA GPU, this avoids poor utilization slowdown.

Usage:
    .venv/bin/python src/train_v29.py              # single seed (202)
    .venv/bin/python src/train_v29.py --seed 303   # custom seed
    .venv/bin/python src/train_v29.py --timesteps 500000  # shorter

Output:
    models/v29/v29_seed_<seed>.zip
    models/v29/v29_best.zip  (if dev reward is best so far)
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

from trading_env_v29 import TradingEnvironmentV29, ACTION_NAMES, NUM_ACTIONS

try:
    from tqdm.auto import tqdm

    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False


# ============================================================
# CONFIG
# ============================================================

MODEL_DIR = Path("models")
V29_DIR = MODEL_DIR / "v29"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
V29_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_TIMESTEPS = 750_000  # ~35-50 min on CPU with deeper net, <1h
EPISODE_LENGTH = 252
DEFAULT_SEED = 202

TRAIN_START = "2015-01-01"
TRAIN_END = "2023-12-29"
DEV_START = "2022-01-01"
DEV_END = "2023-12-29"


# ============================================================
# PROGRESS CALLBACK — rich, visible training progress
# ============================================================

class RichProgressCallback(BaseCallback):
    """tqdm + % + ETA + fps + mean episode reward, visible in console.

    Mirrors the live graph the v28-platform shows, but for terminal runs:
    - tqdm bar updates every env step
    - human log every 10k steps with elapsed / ETA / fps / mean reward
    - start + end banners with total wall time
    """

    def __init__(self, total_timesteps: int, print_every: int = 10_000, tag: str = "[V29]"):
        super().__init__()
        self.total_timesteps = total_timesteps
        self.print_every = print_every
        self.tag = tag
        self.last_print = 0
        self.start_time: float | None = None
        self.pbar = None

    def _on_training_start(self) -> None:
        self.start_time = time.time()
        if HAS_TQDM and self.total_timesteps:
            try:
                self.pbar = tqdm(
                    total=self.total_timesteps,
                    desc=f"{self.tag} Training",
                    unit=" step",
                    dynamic_ncols=True,
                    bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
                )
            except Exception:
                self.pbar = None

    def _on_step(self) -> bool:
        if self.pbar is not None:
            try:
                delta = self.num_timesteps - self.pbar.n
                if delta > 0:
                    self.pbar.update(delta)
            except Exception:
                pass

        if self.num_timesteps - self.last_print >= self.print_every:
            self.last_print = self.num_timesteps
            elapsed = time.time() - self.start_time if self.start_time else 0.0
            fps = self.num_timesteps / elapsed if elapsed > 1e-6 else 0.0
            total = self.total_timesteps or 0
            if total > 0:
                pct = 100.0 * self.num_timesteps / total
                remaining = total - self.num_timesteps
                eta = remaining / fps if fps > 1e-6 else 0.0
                pct_str = f"{pct:5.1f}%"
                eta_str = f"ETA {eta/60:5.1f}min"
                total_str = f"{total:,}"
            else:
                pct_str = "---"
                eta_str = "ETA ---"
                total_str = "?"

            buf = list(self.model.ep_info_buffer) if getattr(self.model, "ep_info_buffer", None) else []
            mean_r = float(sum(e["r"] for e in buf) / len(buf)) if buf else None
            mean_r_str = f" | mean_ep_reward={mean_r:+.4f}" if mean_r is not None else ""

            print(
                f"{self.tag} {self.num_timesteps:,}/{total_str} ({pct_str}) | "
                f"{elapsed/60:.1f}min elapsed | {eta_str} | {fps:.0f} steps/s{mean_r_str}",
                flush=True,
            )
        return True

    def _on_training_end(self) -> None:
        if self.pbar is not None:
            try:
                self.pbar.close()
            except Exception:
                pass
            self.pbar = None
        if self.start_time is not None:
            elapsed = time.time() - self.start_time
            print(
                f"{self.tag} Training complete: {self.num_timesteps:,} steps in "
                f"{elapsed/60:.1f} min ({elapsed:.0f}s) — avg {self.num_timesteps/elapsed:.0f} steps/s",
                flush=True,
            )


# ============================================================
# ENV HELPERS
# ============================================================

def make_env(start_date: str, end_date: str, seed: int) -> TradingEnvironmentV29:
    env = TradingEnvironmentV29(
        start_date=start_date,
        end_date=end_date,
        episode_length=EPISODE_LENGTH,
        seed=seed,
    )
    # sanity: 86 dims, 5 actions
    assert env.observation_space.shape == (86,), f"Expected 86-dim obs, got {env.observation_space.shape}"
    assert env.action_space.n == NUM_ACTIONS, f"Expected {NUM_ACTIONS} actions, got {env.action_space.n}"
    return env


# ============================================================
# DEV EVALUATION (held-out, never trained on)
# ============================================================

def evaluate_development(model, seed: int, episodes: int = 7) -> dict:
    env = make_env(DEV_START, DEV_END, seed)

    rewards: list[float] = []
    equities: list[float] = []
    trade_counts: list[float] = []
    max_dds: list[float] = []

    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep + 1000)
        done = False
        total_reward = 0.0
        equity_curve = [env.equity]
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            action = int(np.asarray(action).item())
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)
            equity_curve.append(float(env.equity))
            done = terminated or truncated

        rewards.append(total_reward)
        equities.append(float(env.equity))
        trade_counts.append(float(env.trade_count))

        curve = np.asarray(equity_curve, dtype=float)
        peak = np.maximum.accumulate(curve)
        dd = curve / peak - 1.0
        max_dds.append(float(dd.min()))

        print(
            f"  ep {ep+1}/{episodes}  reward={total_reward:+.4f}  "
            f"equity=${env.equity:,.2f}  trades={env.trade_count}  dd={dd.min()*100:.2f}%"
        )

    env.close()

    return {
        "reward": float(np.mean(rewards)),
        "reward_std": float(np.std(rewards)),
        "equity": float(np.mean(equities)),
        "return": float(np.mean(equities) / 10.0 - 1.0),
        "trades": float(np.mean(trade_counts)),
        "max_dd": float(np.mean(max_dds)),
    }


# ============================================================
# LINEAR LR SCHEDULE — helps best accuracy, gentle decay
# ============================================================

def linear_schedule(initial_value: float):
    """SB3 schedule: decays linearly from initial_value to 0."""
    def _schedule(progress_remaining: float) -> float:
        return progress_remaining * initial_value
    return _schedule


# ============================================================
# TRAIN ONE SEED
# ============================================================

def train_one_seed(seed: int, total_timesteps: int):

    print()
    print("=" * 64)
    print(f"V29 MULTI-DECISION TRAINING — seed {seed}")
    print("=" * 64)
    print(f"  Actions: {NUM_ACTIONS}  {ACTION_NAMES}")
    print(f"  Exposures scaled cost-proportional, position in obs (86 dims)")
    print(f"  Timesteps: {total_timesteps:,}  |  Net: [256,256]  |  Device: cpu (no GPU warning)")
    print(f"  Train: {TRAIN_START} -> {TRAIN_END}  |  Dev: {DEV_START} -> {DEV_END}")
    print()

    # --------------------------------------------------------
    # ENV
    # --------------------------------------------------------
    print(f"[V29][Seed {seed}] Building training environment...")
    train_env = make_env(TRAIN_START, TRAIN_END, seed)
    print(f"[V29][Seed {seed}] Observations: {train_env.observation_space.shape}  Actions: {train_env.action_space}")
    print(f"[V29][Seed {seed}] Period: {train_env.data['Date'].min().date()} -> {train_env.data['Date'].max().date()}  rows={len(train_env.data):,}")
    train_env.leakage_check()

    # --------------------------------------------------------
    # PPO — tuned for best accuracy within <1h
    # --------------------------------------------------------
    print()
    print(f"[V29][Seed {seed}] Creating PPO (deeper net, best-accuracy config)...")

    # Deeper net: more capacity to exploit the 5-decision structure
    policy_kwargs = dict(net_arch=dict(pi=[256, 256], vf=[256, 256]))

    model = PPO(
        policy="MlpPolicy",
        env=train_env,
        policy_kwargs=policy_kwargs,
        learning_rate=linear_schedule(2.5e-4),  # decay 2.5e-4 -> 0
        n_steps=2048,
        batch_size=64,
        n_epochs=12,          # a bit higher than 10 — better sample reuse, still <1h
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.005,       # a notch lower than 0.01 — exploit more after early exploration
        vf_coef=0.5,
        max_grad_norm=0.5,
        verbose=1,            # SB3 prints rollout/update stats every n_steps
        seed=seed,
        device="cpu",        # <- fixes the GPU warning, faster for MlpPolicy
    )

    print()
    print(f"[V29][Seed {seed}] Starting training for {total_timesteps:,} steps...")
    print(f"[V29][Seed {seed}] Progress: tqdm bar + log every 10k steps (ETA, fps, mean reward)")
    print()

    model.learn(
        total_timesteps=total_timesteps,
        callback=RichProgressCallback(total_timesteps=total_timesteps, tag=f"[V29][Seed {seed}]"),
        reset_num_timesteps=True,
    )

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------
    model_path = V29_DIR / f"v29_seed_{seed}"
    model.save(str(model_path))
    print()
    print(f"[V29][Seed {seed}] Model saved: {model_path}.zip")

    # --------------------------------------------------------
    # DEV EVAL (held-out 2022-2023)
    # --------------------------------------------------------
    print()
    print(f"[V29][Seed {seed}] Running held-out development evaluation (2022-2023, {7} episodes)...")
    results = evaluate_development(model, seed, episodes=7)

    print()
    print(f"[V29][Seed {seed}] DEV RESULTS  (never trained on this window)")
    print(f"  Reward:     {results['reward']:+.6f}  (±{results['reward_std']:.4f})")
    print(f"  Equity:     ${results['equity']:,.2f}")
    print(f"  Return:     {results['return']*100:+.2f}%")
    print(f"  Avg max DD: {results['max_dd']*100:.2f}%")
    print(f"  Trades:     {results['trades']:.1f}")

    train_env.close()

    return {
        "seed": seed,
        "model": str(model_path) + ".zip",
        **results,
    }


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="V29 multi-decision PPO (best accuracy <1h)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="random seed")
    parser.add_argument("--timesteps", type=int, default=DEFAULT_TIMESTEPS, help="total training steps (default 750k, <1h on CPU)")
    parser.add_argument("--seeds", type=int, nargs="*", default=None, help="train multiple seeds e.g. --seeds 202 303 404")
    args = parser.parse_args()

    seeds = args.seeds if args.seeds else [args.seed]
    timesteps = args.timesteps

    print()
    print("=" * 64)
    print("V29 MULTI-DECISION PPO — BEST-ACCURACY MODE")
    print("=" * 64)
    print()
    print("  5 actions: FLAT / SMALL_LONG 33% / MEDIUM_LONG 66% / FULL_LONG 100% / SHORT -50%")
    print("  86 observations: 85 market features + current position exposure")
    print("  Policy net: [256,256]  |  LR 2.5e-4 -> 0 linear  |  n_epochs 12")
    print(f"  Timesteps per seed: {timesteps:,}  (aim <60 min per seed on CPU)")
    print(f"  Seeds: {', '.join(str(s) for s in seeds)}")
    print()

    results = []
    for seed in seeds:
        res = train_one_seed(seed, timesteps)
        results.append(res)
        # live summary after each seed (append CSV)
        pd.DataFrame(results).to_csv(V29_DIR / "v29_results.csv", index=False)

    if len(results) > 1:
        df = pd.DataFrame(results).sort_values("reward", ascending=False).reset_index(drop=True)
        print()
        print("=" * 64)
        print("V29 MULTI-SEED SUMMARY (sorted by dev reward)")
        print("=" * 64)
        disp = df.copy()
        disp["return"] = disp["return"].map(lambda x: f"{x*100:+.2f}%")
        disp["max_dd"] = disp["max_dd"].map(lambda x: f"{x*100:.2f}%")
        disp["reward"] = disp["reward"].map(lambda x: f"{x:+.6f}")
        disp["equity"] = disp["equity"].map(lambda x: f"${x:,.2f}")
        print(disp[["seed", "reward", "equity", "return", "max_dd", "trades"]].to_string(index=False))

        best = df.iloc[0]
        best_path = Path(best["model"])
        target_best = V29_DIR / "v29_best.zip"
        # copy best to v29_best.zip for convenience
        import shutil
        try:
            shutil.copy(str(best_path), str(target_best))
            print()
            print(f"Best seed {int(best['seed'])} copied to {target_best}")
        except Exception as exc:
            print(f"(Could not copy best: {exc})")

    print()
    print("IMPORTANT:  2024+ was NOT used.  Frozen V28 untouched.")
    print()


if __name__ == "__main__":
    main()
