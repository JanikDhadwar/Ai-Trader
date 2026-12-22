"""
============================================================
V25 RL LEARNER
============================================================

Research / paper trading ONLY.

Trains a PPO reinforcement-learning agent against the
V25 TradingEnvironment.

Training:
    2015 -> 2023

Evaluation:
    2024+ remains completely held out.

Actions:
    0 = HOLD
    1 = BUY
    2 = SELL
"""

from pathlib import Path

import time

import numpy as np

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.evaluation import evaluate_policy

from trading_env_v25 import TradingEnvironment

try:
    from tqdm.auto import tqdm

    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False


# ============================================================
# CONFIG
# ============================================================

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

MODEL_PATH = MODEL_DIR / "v25_ppo"

TOTAL_TIMESTEPS = 500_000

EPISODE_LENGTH = 252

SEED = 42


# ============================================================
# TRAINING CALLBACK — rich progress: tqdm + ETA + % + fps + mean reward
# ============================================================

class ProgressCallback(BaseCallback):

    def __init__(self, total_timesteps=None, print_every=10_000, tag="[V25]"):

        super().__init__()

        self.total_timesteps = total_timesteps
        self.print_every = print_every
        self.tag = tag
        self.last_print = 0
        self.start_time = None
        self.pbar = None

    def _on_training_start(self) -> None:
        self.start_time = time.time()
        total = self.total_timesteps or getattr(self, "_total_timesteps", None) or 0
        if HAS_TQDM and total:
            try:
                self.pbar = tqdm(
                    total=total,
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

        if (
            self.num_timesteps
            - self.last_print
            >= self.print_every
        ):

            self.last_print = (
                self.num_timesteps
            )

            elapsed = time.time() - self.start_time if self.start_time else 0.0
            fps = self.num_timesteps / elapsed if elapsed > 1e-6 else 0.0
            total = self.total_timesteps or getattr(self, "_total_timesteps", None) or 0
            if total > 0:
                pct = 100.0 * self.num_timesteps / total
                remaining = total - self.num_timesteps
                eta = remaining / fps if fps > 1e-6 else 0.0
                pct_str = f"{pct:5.1f}%"
                eta_str = f"ETA {eta/60:5.1f}min"
            else:
                pct_str = "---"
                eta_str = "ETA ---"

            buf = list(self.model.ep_info_buffer) if getattr(self.model, "ep_info_buffer", None) else []
            mean_r = float(sum(e["r"] for e in buf) / len(buf)) if buf else None
            mean_r_str = f" | mean_ep_reward={mean_r:+.4f}" if mean_r is not None else ""

            print(
                f"{self.tag} {self.num_timesteps:,}/{total:,}" if total else f"{self.tag} {self.num_timesteps:,}"
                + f" ({pct_str}) | {elapsed/60:.1f}min elapsed | {eta_str} | {fps:.0f} steps/s{mean_r_str}",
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
                f"{self.tag} Training complete: {self.num_timesteps:,} steps in {elapsed/60:.1f} min ({elapsed:.0f}s)",
                flush=True,
            )


# ============================================================
# CREATE ENVIRONMENT
# ============================================================

def create_environment():

    env = TradingEnvironment(
        episode_length=EPISODE_LENGTH,
        seed=SEED,
    )

    return env


# ============================================================
# TRAIN
# ============================================================

def train():

    print()
    print("=" * 60)
    print("V25 REINFORCEMENT LEARNING")
    print("=" * 60)

    print()
    print("[V25] Creating environment...")

    env = create_environment()

    print(
        f"[V25] Observations: "
        f"{env.observation_space.shape[0]}"
    )

    print(
        f"[V25] Actions: "
        f"{env.action_space.n}"
    )

    print(
        f"[V25] Training dates: "
        f"{env.data['Date'].min().date()} "
        f"→ "
        f"{env.data['Date'].max().date()}"
    )

    env.leakage_check()

    # --------------------------------------------------------
    # PPO
    # --------------------------------------------------------

    print()
    print("[V25] Creating PPO agent...")

    model = PPO(
        policy="MlpPolicy",
        env=env,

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

        verbose=1,

        seed=SEED,

        device="cpu",
    )

    print()
    print(
        "[V25] Starting training..."
    )

    print(
        f"[V25] Timesteps: "
        f"{TOTAL_TIMESTEPS:,}"
    )

    # --------------------------------------------------------
    # LEARNING LOOP
    # --------------------------------------------------------

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=ProgressCallback(total_timesteps=TOTAL_TIMESTEPS, tag="[V25]"),
        reset_num_timesteps=True,
    )

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    model.save(
        str(MODEL_PATH)
    )

    print()
    print(
        "[V25] Model saved:"
    )

    print(
        f"       {MODEL_PATH}.zip"
    )

    env.close()


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    train()