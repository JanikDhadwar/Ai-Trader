"""
============================================================
V27 SELF-IMPROVEMENT TRAINING LOOP
============================================================

RESEARCH / PAPER TRADING ONLY.

V26 compatibility:
    Action 0 = HOLD
    Action 1 = BUY

V26 observation space:
    85 features

The final 2024+ holdout is NOT used for model selection.

Training loop:

    V26
      ↓
    train
      ↓
    development evaluation
      ↓
    keep best
      ↓
    train again
      ↓
    repeat
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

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
CHECKPOINT_DIR = MODEL_DIR / "v27_checkpoints"

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CHECKPOINT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

START_MODEL = MODEL_DIR / "v26_ppo.zip"

BEST_MODEL = MODEL_DIR / "v27_best.zip"

NUM_ROUNDS = 10

STEPS_PER_ROUND = 100_000

EPISODE_LENGTH = 252

SEED = 42

DEV_START = "2022-01-01"

DEV_END = "2023-12-29"


# ============================================================
# 2-ACTION ENVIRONMENT
# ============================================================

class V26CompatibleEnvironment(
    TradingEnvironment
):

    def __init__(
        self,
        *args,
        **kwargs
    ):

        super().__init__(
            *args,
            **kwargs
        )

        # ----------------------------------------------------
        # V26 ONLY HAS TWO ACTIONS:
        #
        # 0 = HOLD
        # 1 = BUY
        #
        # Do NOT expose SELL to the V26 policy.
        # ----------------------------------------------------

        from gymnasium import spaces

        self.action_space = spaces.Discrete(
            2
        )


# ============================================================
# CALLBACK — rich progress with tqdm, % , ETA, fps, mean reward
# ============================================================

class ProgressCallback(
    BaseCallback
):

    def __init__(
        self,
        total_timesteps=None,
        print_every=10_000,
        tag="[V27]",
    ):

        super().__init__()

        self.total_timesteps = total_timesteps
        self.print_every = (
            print_every
        )
        self.tag = tag

        self.last_print = 0
        self.start_time = None
        self.pbar = None

    def _on_training_start(self) -> None:
        self.start_time = time.time()
        total = self.total_timesteps or 0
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

    def _on_step(self):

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
                f"{self.tag} {self.num_timesteps:,}/{total_str} ({pct_str}) | {elapsed/60:.1f}min elapsed | {eta_str} | {fps:.0f} steps/s{mean_r_str}",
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
# TRAINING ENVIRONMENT
# ============================================================

def create_training_env():

    return V26CompatibleEnvironment(

        start_date="2015-01-01",

        end_date="2023-12-29",

        episode_length=EPISODE_LENGTH,

        seed=SEED,
    )


# ============================================================
# DEVELOPMENT ENVIRONMENT
# ============================================================

def create_dev_env():

    return V26CompatibleEnvironment(

        start_date=DEV_START,

        end_date=DEV_END,

        episode_length=EPISODE_LENGTH,

        seed=SEED,
    )


# ============================================================
# DEVELOPMENT EVALUATION
# ============================================================

def evaluate_development(
    model,
    episodes=5
):

    env = create_dev_env()

    rewards = []

    final_equities = []

    trade_counts = []

    for episode in range(
        episodes
    ):

        observation, info = env.reset(
            seed=SEED + episode
        )

        done = False

        total_reward = 0.0

        while not done:

            action, _ = model.predict(

                observation,

                deterministic=True
            )

            (
                observation,
                reward,
                terminated,
                truncated,
                info,
            ) = env.step(
                action
            )

            total_reward += float(
                reward
            )

            done = (
                terminated
                or truncated
            )

        rewards.append(
            total_reward
        )

        final_equities.append(
            float(
                env.equity
            )
        )

        trade_counts.append(
            int(
                env.trade_count
            )
        )

    env.close()

    return (
        float(
            np.mean(rewards)
        ),
        float(
            np.mean(final_equities)
        ),
        float(
            np.mean(trade_counts)
        ),
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 60)
    print("V27 SELF-IMPROVEMENT LOOP")
    print("=" * 60)

    # --------------------------------------------------------
    # VERIFY MODEL
    # --------------------------------------------------------

    if not START_MODEL.exists():

        raise FileNotFoundError(
            f"Missing model: "
            f"{START_MODEL}"
        )

    # --------------------------------------------------------
    # CREATE ENVIRONMENT
    # --------------------------------------------------------

    print()
    print(
        "[V27] Creating compatible environment..."
    )

    env = create_training_env()

    print(
        f"[V27] Environment observations: "
        f"{env.observation_space}"
    )

    print(
        f"[V27] Environment actions: "
        f"{env.action_space}"
    )

    # --------------------------------------------------------
    # LOAD V26
    # --------------------------------------------------------

    print()
    print(
        "[V27] Loading V26..."
    )

    model = PPO.load(

        str(START_MODEL),

        env=env,

        device="cpu",
    )

    # --------------------------------------------------------
    # VERIFY COMPATIBILITY
    # --------------------------------------------------------

    print()
    print(
        "[V27] Model action space:"
    )

    print(
        f"       {model.action_space}"
    )

    print(
        "[V27] Environment action space:"
    )

    print(
        f"       {env.action_space}"
    )

    if (
        model.action_space
        != env.action_space
    ):

        raise RuntimeError(
            "V26/V27 action-space mismatch."
        )

    print()
    print(
        "[V27] Action-space compatibility: PASSED"
    )

    env.leakage_check()

    # --------------------------------------------------------
    # INITIAL SCORE
    # --------------------------------------------------------

    print()
    print(
        "[V27] Evaluating starting V26..."
    )

    (
        best_reward,
        best_equity,
        best_trades,
    ) = evaluate_development(
        model
    )

    print()
    print(
        "[V27] Starting development score:"
    )

    print(
        f"       Reward: "
        f"{best_reward:+.6f}"
    )

    print(
        f"       Equity: "
        f"${best_equity:,.2f}"
    )

    print(
        f"       Trades: "
        f"{best_trades:.1f}"
    )

    # --------------------------------------------------------
    # SAVE INITIAL BEST
    # --------------------------------------------------------

    model.save(
        str(BEST_MODEL)
    )

    # --------------------------------------------------------
    # TRAINING LOOP
    # --------------------------------------------------------

    for round_number in range(
        1,
        NUM_ROUNDS + 1
    ):

        print()
        print("=" * 60)

        print(
            f"V27 ROUND "
            f"{round_number}/{NUM_ROUNDS}"
        )

        print("=" * 60)

        print()
        print(
            f"[V27] Training "
            f"{STEPS_PER_ROUND:,} steps..."
        )

        model.learn(

            total_timesteps=STEPS_PER_ROUND,

            callback=ProgressCallback(total_timesteps=STEPS_PER_ROUND, tag=f"[V27][Round {round_number}]"),

            reset_num_timesteps=False,
        )

        # ----------------------------------------------------
        # CHECKPOINT
        # ----------------------------------------------------

        checkpoint = (
            CHECKPOINT_DIR
            / f"v27_round_{round_number}"
        )

        model.save(
            str(checkpoint)
        )

        print()
        print(
            f"[V27] Saved checkpoint:"
        )

        print(
            f"       {checkpoint}.zip"
        )

        # ----------------------------------------------------
        # DEVELOPMENT EVALUATION
        # ----------------------------------------------------

        (
            reward,
            equity,
            trades,
        ) = evaluate_development(
            model
        )

        print()
        print(
            "[V27] Development result:"
        )

        print(
            f"       Reward: "
            f"{reward:+.6f}"
        )

        print(
            f"       Equity: "
            f"${equity:,.2f}"
        )

        print(
            f"       Trades: "
            f"{trades:.1f}"
        )

        # ----------------------------------------------------
        # KEEP BEST
        # ----------------------------------------------------

        if reward > best_reward:

            print()
            print(
                "🔥 [V27] NEW BEST MODEL"
            )

            print(
                f"    {reward:+.6f}"
                f" > "
                f"{best_reward:+.6f}"
            )

            best_reward = reward

            best_equity = equity

            best_trades = trades

            model.save(
                str(BEST_MODEL)
            )

            print()
            print(
                f"[V27] Best saved:"
            )

            print(
                f"       {BEST_MODEL}"
            )

        else:

            print()
            print(
                "[V27] No improvement."
            )

    # --------------------------------------------------------
    # FINISH
    # --------------------------------------------------------

    env.close()

    print()
    print("=" * 60)
    print("V27 TRAINING LOOP COMPLETE")
    print("=" * 60)

    print()
    print(
        f"Best development reward: "
        f"{best_reward:+.6f}"
    )

    print(
        f"Best development equity: "
        f"${best_equity:,.2f}"
    )

    print()
    print(
        f"Best model:"
    )

    print(
        f"    {BEST_MODEL}"
    )

    print()
    print(
        "IMPORTANT:"
    )

    print(
        "    2024+ was NOT used "
        "for model selection."
    )

    print()
    print("=" * 60)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    main()