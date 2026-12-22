"""
============================================================
V29 TRADING ENVIRONMENT — MULTI-DECISION (5 ACTIONS)
============================================================

Research / paper-trading environment ONLY.

V29 upgrades over V26/V28:
    - 5 discrete actions instead of 2, for finer position sizing
      and the ability to profit in down markets:
        0 = FLAT        (0% exposure)
        1 = SMALL_LONG  (33% exposure)
        2 = MEDIUM_LONG (66% exposure)
        3 = FULL_LONG   (100% exposure)
        4 = SHORT_HALF  (-50% exposure)  — profits when market falls

    - Observation includes current position exposure as an extra
      feature (86 dims total: 85 market features + 1 position),
      so the agent can learn state-dependent sizing and avoid
      whipsaw.  Position is scaled to stay inside the -10..10 box.

    - Transaction cost is proportional to the change in exposure,
      not a flat fee — small adjustments cost less, large flips
      cost more, which is more realistic.

    - Reward is still log-equity change (risk-aware), clipped to
      [-1, 1], but now reflects graded exposure accurately.

Timing (same as V26):

    observation(t)  —  includes position(t) + 85 market features
          |
          v
      action(t)  —  chooses target exposure
          |
          v
   market return t -> t+1
          |
          v
       reward
          |
          v
   observation(t+1)

Training period remains 2015-01-01 -> 2023-12-29.
No future information ever enters the observation.
"""

from pathlib import Path

import gymnasium as gym
from gymnasium import spaces

import numpy as np
import pandas as pd


# ============================================================
# CONFIG
# ============================================================

DATA_FILE = Path("data/market_features_v14.csv")

TRAIN_START = "2015-01-01"
TRAIN_END = "2023-12-29"

INITIAL_CAPITAL = 10.0  # $10 start — matches live paper account

TRANSACTION_COST = 0.0005

DEFAULT_EPISODE_LENGTH = 252


# ============================================================
# ACTIONS — 5 DECISIONS
# ============================================================

FLAT = 0
SMALL_LONG = 1
MEDIUM_LONG = 2
FULL_LONG = 3
SHORT_HALF = 4

# Exposure per action  (fraction of capital in market)
ACTION_EXPOSURES = np.array([0.0, 0.33, 0.66, 1.0, -0.5], dtype=np.float32)
ACTION_NAMES = ["FLAT", "SMALL_LONG", "MEDIUM_LONG", "FULL_LONG", "SHORT_HALF"]
NUM_ACTIONS = len(ACTION_EXPOSURES)

# Scale position feature to stay in observation box (-10..10)
# Exposure -0.5..1.0  ->  position_feature = exposure * 5  ->  -2.5..5.0
POSITION_SCALE = 5.0


# ============================================================
# FORBIDDEN OBSERVATION WORDS
# ============================================================

FORBIDDEN_FEATURE_WORDS = {
    "future",
    "target",
    "label",
    "reward",
}


# ============================================================
# ENVIRONMENT
# ============================================================

class TradingEnvironmentV29(gym.Env):

    metadata = {
        "render_modes": ["human"],
    }

    def __init__(
        self,
        data_file=DATA_FILE,
        start_date=TRAIN_START,
        end_date=TRAIN_END,
        episode_length=DEFAULT_EPISODE_LENGTH,
        transaction_cost=TRANSACTION_COST,
        initial_capital=INITIAL_CAPITAL,
        seed=None,
    ):

        super().__init__()

        self.data_file = Path(data_file)
        self.start_date = pd.Timestamp(start_date)
        self.end_date = pd.Timestamp(end_date)
        self.episode_length = int(episode_length)
        self.transaction_cost = float(transaction_cost)
        self.initial_capital = float(initial_capital)

        # ----------------------------------------------------
        # LOAD DATA
        # ----------------------------------------------------

        self.data = pd.read_csv(self.data_file)

        if "Date" not in self.data.columns:
            raise ValueError("Dataset must contain a Date column.")

        self.data["Date"] = pd.to_datetime(self.data["Date"])

        self.data = (
            self.data.sort_values("Date")
            .replace([np.inf, -np.inf], np.nan)
            .reset_index(drop=True)
        )

        # ----------------------------------------------------
        # REWARD SOURCE — INTERNAL ONLY
        # ----------------------------------------------------

        if "future_1d_return" in self.data.columns:
            self.reward_returns = (
                self.data["future_1d_return"].astype(np.float32).to_numpy().copy()
            )
        elif "SPY_return_1d" in self.data.columns:
            self.reward_returns = (
                self.data["SPY_return_1d"].shift(-1).astype(np.float32).to_numpy().copy()
            )
            self.reward_returns[-1] = 0.0
        else:
            raise ValueError(
                "Dataset contains neither future_1d_return nor SPY_return_1d."
            )

        # ----------------------------------------------------
        # SELECT PERIOD
        # ----------------------------------------------------

        mask = (self.data["Date"] >= self.start_date) & (
            self.data["Date"] <= self.end_date
        )
        self.data = self.data.loc[mask].reset_index(drop=True)

        # Rebuild reward array after filtering so indices stay aligned
        if "future_1d_return" in self.data.columns:
            self.reward_returns = (
                self.data["future_1d_return"].astype(np.float32).to_numpy().copy()
            )
        else:
            self.reward_returns = (
                self.data["SPY_return_1d"].shift(-1).astype(np.float32).to_numpy().copy()
            )
            self.reward_returns[-1] = 0.0

        if len(self.data) < 100:
            raise ValueError("Not enough training data.")

        # ----------------------------------------------------
        # FEATURES — same 85 as V26/V28
        # ----------------------------------------------------

        self.features = self._find_features()

        if not self.features:
            raise ValueError("No usable features were found.")

        # Remove rows with missing base features
        valid_mask = ~self.data[self.features].isna().any(axis=1)
        self.data = self.data.loc[valid_mask].reset_index(drop=True)
        self.reward_returns = self.reward_returns[valid_mask.to_numpy()]

        # ----------------------------------------------------
        # OBSERVATION MATRIX — 85 base features
        # ----------------------------------------------------

        self.X = self.data[self.features].astype(np.float32).to_numpy()

        # Training-only normalization (same as V26)
        self.mean = np.nanmean(self.X, axis=0)
        self.std = np.nanstd(self.X, axis=0)
        self.std[self.std < 1e-8] = 1.0
        self.X = (self.X - self.mean) / self.std
        self.X = np.nan_to_num(self.X, nan=0.0, posinf=0.0, neginf=0.0)
        self.X = np.clip(self.X, -10.0, 10.0).astype(np.float32)

        # ----------------------------------------------------
        # GYM SPACES — 86 dims (85 market + 1 position)
        # ----------------------------------------------------

        self.action_space = spaces.Discrete(NUM_ACTIONS)

        self.observation_space = spaces.Box(
            low=-10.0,
            high=10.0,
            shape=(len(self.features) + 1,),
            dtype=np.float32,
        )

        # ----------------------------------------------------
        # STATE
        # ----------------------------------------------------

        self.current_step = 0
        self.episode_start = 0
        self.episode_end = 0

        self.position = FLAT  # legacy discrete position for log
        self.exposure = 0.0  # float exposure actually used for P&L

        self.capital = self.initial_capital
        self.equity = self.initial_capital
        self.previous_equity = self.initial_capital

        self.trade_count = 0
        self.total_reward = 0.0

    # ========================================================
    # FEATURE SELECTION — identical to V26
    # ========================================================

    def _find_features(self):
        excluded = {
            "Date",
            "future_1d_return",
            "future_3d_return",
            "future_5d_return",
            "future_10d_return",
            "target",
            "trade_reward",
            "trade_label",
        }
        features = []
        for column in self.data.columns:
            if column in excluded:
                continue
            lower = column.lower()
            if any(word in lower for word in FORBIDDEN_FEATURE_WORDS):
                continue
            if lower in {"date", "datetime", "timestamp"}:
                continue
            features.append(column)
        return features

    # ========================================================
    # LEAKAGE CHECK
    # ========================================================

    def leakage_check(self):
        leaks = []
        for feature in self.features:
            lower = feature.lower()
            for word in FORBIDDEN_FEATURE_WORDS:
                if word in lower:
                    leaks.append(feature)
                    break
        if leaks:
            raise RuntimeError("LEAKAGE DETECTED:\n" + "\n".join(leaks))
        print("[V29] Leakage check: PASSED  (86-dim incl. position)")

    # ========================================================
    # HELPERS
    # ========================================================

    def _build_observation(self, step_idx: int) -> np.ndarray:
        """Concatenate base market features with current position feature."""
        base = self.X[step_idx]
        pos_feat = np.array([self.exposure * POSITION_SCALE], dtype=np.float32)
        obs = np.concatenate([base, pos_feat]).astype(np.float32)
        # Clip just in case (position feature is already in range)
        return np.clip(obs, -10.0, 10.0)

    # ========================================================
    # RESET
    # ========================================================

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        maximum_start = max(0, len(self.X) - self.episode_length - 2)
        if maximum_start > 0:
            self.episode_start = int(self.np_random.integers(0, maximum_start + 1))
        else:
            self.episode_start = 0

        self.episode_end = min(
            self.episode_start + self.episode_length, len(self.X) - 1
        )
        self.current_step = self.episode_start

        self.position = FLAT
        self.exposure = 0.0
        self.capital = self.initial_capital
        self.equity = self.initial_capital
        self.previous_equity = self.initial_capital
        self.trade_count = 0
        self.total_reward = 0.0

        observation = self._build_observation(self.current_step)

        info = {
            "date": self.data["Date"].iloc[self.current_step],
            "equity": self.equity,
            "position": self.position,
            "exposure": self.exposure,
        }
        return observation, info

    # ========================================================
    # STEP
    # ========================================================

    def step(self, action):

        action = int(action)

        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")

        current_date = self.data["Date"].iloc[self.current_step]

        old_exposure = float(self.exposure)
        new_exposure = float(ACTION_EXPOSURES[action])
        new_position = action  # keep discrete for logging

        # ----------------------------------------------------
        # TRANSACTION COST — proportional to exposure change
        # ----------------------------------------------------
        exposure_change = abs(new_exposure - old_exposure)
        cost = exposure_change * self.transaction_cost
        if exposure_change > 1e-9:
            self.trade_count += 1

        # ----------------------------------------------------
        # NEXT-DAY MARKET RETURN (internal, never observed)
        # ----------------------------------------------------
        market_return = float(self.reward_returns[self.current_step])

        # ----------------------------------------------------
        # STRATEGY RETURN — graded exposure
        # ----------------------------------------------------
        strategy_return = new_exposure * market_return - cost

        # ----------------------------------------------------
        # UPDATE EQUITY
        # ----------------------------------------------------
        self.previous_equity = self.equity
        self.equity *= 1.0 + strategy_return
        # Guard against negative equity (should not happen with 0.5 short)
        if self.equity < 1e-6:
            self.equity = 1e-6

        self.position = new_position
        self.exposure = new_exposure
        self.capital = self.equity

        # ----------------------------------------------------
        # REWARD — log change, clipped
        # ----------------------------------------------------
        if self.previous_equity > 0:
            reward = float(np.log(self.equity / self.previous_equity))
        else:
            reward = -1.0
        reward = float(np.clip(reward, -1.0, 1.0))
        self.total_reward += reward

        # ----------------------------------------------------
        # ADVANCE
        # ----------------------------------------------------
        next_step = self.current_step + 1
        terminated = next_step >= self.episode_end
        if next_step >= len(self.X):
            terminated = True
            next_step = len(self.X) - 1
        self.current_step = next_step

        observation = self._build_observation(self.current_step)

        info = {
            "date": self.data["Date"].iloc[self.current_step],
            "previous_date": current_date,
            "action": action,
            "action_name": ACTION_NAMES[action],
            "position": self.position,
            "exposure": self.exposure,
            "old_exposure": old_exposure,
            "market_return": market_return,
            "strategy_return": strategy_return,
            "transaction_cost": cost,
            "equity": self.equity,
            "trade_count": self.trade_count,
            "total_reward": self.total_reward,
        }

        truncated = False

        return observation, reward, terminated, truncated, info

    # ========================================================
    # RENDER
    # ========================================================

    def render(self):
        date = self.data["Date"].iloc[self.current_step]
        print(
            f"[V29] {date.date()} | {ACTION_NAMES[self.position]:12s} "
            f"exp={self.exposure:+.2f} | equity=${self.equity:,.2f} | reward={self.total_reward:.6f}"
        )

    def close(self):
        pass


# ============================================================
# TEST
# ============================================================

def test_environment():
    print()
    print("=" * 60)
    print("V29 MULTI-DECISION ENVIRONMENT TEST  (5 actions, 86 obs)")
    print("=" * 60)

    env = TradingEnvironmentV29()

    print()
    print(f"Rows: {len(env.data)}")
    print(f"Base features: {len(env.features)}")
    print(f"Observation shape: {env.observation_space.shape}  (85 market + 1 position)")
    print(f"Actions: {env.action_space.n} — {ACTION_NAMES}")
    print(f"Exposures: {ACTION_EXPOSURES.tolist()}")
    print(
        f"Training period: {env.data['Date'].min().date()} → {env.data['Date'].max().date()}"
    )

    env.leakage_check()

    observation, info = env.reset(seed=42)

    print()
    print("Reset successful.")
    print(f"Observation length: {len(observation)} (should be 86)")
    print(f"Starting date: {info['date'].date()}  exposure={info['exposure']}")

    print()
    print("Running 20 simulated steps across all 5 actions...")
    for step in range(20):
        action = int(env.action_space.sample())
        observation, reward, terminated, truncated, info = env.step(action)
        print(
            f"{step+1:02d} | action={action} ({info['action_name']:12s}) "
            f"exp {info['old_exposure']:+.2f}->{info['exposure']:+.2f} | "
            f"reward={reward:+.6f} | equity=${info['equity']:,.2f} | cost={info['transaction_cost']:.5f}"
        )
        if terminated or truncated:
            print("Episode ended.")
            break

    env.close()

    print()
    print("=" * 60)
    print("V29 ENVIRONMENT TEST PASSED")
    print("=" * 60)


if __name__ == "__main__":
    test_environment()
