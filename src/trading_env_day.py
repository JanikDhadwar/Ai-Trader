"""
Day-Trading Environment — Intraday 5m bars
- 5 actions (FLAT/SMALL/MED/FULL/SHORT_HALF) same as V29
- Must be FLAT at close: if bars_to_close <=1, any non-FLAT is forced to FLAT with penalty
- Reward is next 5m SPY return * exposure - cost, clipped
- Observation = 85+ intraday market features + position + time features (bars_to_close normalized)
"""

from pathlib import Path
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd

DATA_FILE = Path("data/intraday_features.csv")
FALLBACK_FILE = Path("data/market_features_v14.csv")  # if intraday not yet built, fallback to daily
TRANSACTION_COST = 0.0005
POSITION_SCALE = 5.0
INITIAL_CAPITAL = 10.0  # $10 start — matches live paper accounts

FLAT = 0
SMALL_LONG = 1
MEDIUM_LONG = 2
FULL_LONG = 3
SHORT_HALF = 4

ACTION_EXPOSURES = np.array([0.0, 0.33, 0.66, 1.0, -0.5], dtype=np.float32)
ACTION_NAMES = ["FLAT", "SMALL_LONG", "MEDIUM_LONG", "FULL_LONG", "SHORT_HALF"]
NUM_ACTIONS = len(ACTION_EXPOSURES)

FORBIDDEN = {"future", "target", "label", "reward"}

class TradingEnvDay(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, data_file=DATA_FILE, episode_length=390, transaction_cost=TRANSACTION_COST, seed=None):  # 390 = 5 days *78
        super().__init__()
        self.data_file = Path(data_file)
        if not self.data_file.exists():
            # fallback to daily for testing before intraday built
            if FALLBACK_FILE.exists():
                self.data_file = FALLBACK_FILE
                self.is_intraday = False
            else:
                raise FileNotFoundError(f"Missing {data_file} and fallback {FALLBACK_FILE}")
        else:
            self.is_intraday = True

        self.episode_length = int(episode_length)
        self.transaction_cost = float(transaction_cost)

        self.data = pd.read_csv(self.data_file)
        # normalize datetime column name
        date_col = "Datetime" if "Datetime" in self.data.columns else "Date"
        self.data[date_col] = pd.to_datetime(self.data[date_col])
        self.date_col = date_col
        self.data = self.data.sort_values(date_col).replace([np.inf, -np.inf], np.nan).reset_index(drop=True)

        # reward returns
        if "future_5m_return" in self.data.columns:
            self.reward_returns = self.data["future_5m_return"].astype(np.float32).to_numpy().copy()
        elif "future_1d_return" in self.data.columns:
            self.reward_returns = self.data["future_1d_return"].astype(np.float32).to_numpy().copy()
        elif "SPY_return_1d" in self.data.columns:
            self.reward_returns = self.data["SPY_return_1d"].shift(-1).astype(np.float32).to_numpy().copy()
            self.reward_returns[-1] = 0.0
        else:
            raise ValueError("No future return column found")

        if len(self.data) < 200:
            raise ValueError("Not enough intraday data")

        self.features = self._find_features()
        if not self.features:
            raise ValueError("No features found")

        valid = ~self.data[self.features].isna().any(axis=1)
        self.data = self.data.loc[valid].reset_index(drop=True)
        self.reward_returns = self.reward_returns[valid.to_numpy()]

        self.X = self.data[self.features].astype(np.float32).to_numpy()
        self.mean = np.nanmean(self.X, axis=0)
        self.std = np.nanstd(self.X, axis=0)
        self.std[self.std < 1e-8] = 1.0
        self.X = (self.X - self.mean) / self.std
        self.X = np.nan_to_num(self.X, nan=0.0, posinf=0.0, neginf=0.0)
        self.X = np.clip(self.X, -10, 10).astype(np.float32)

        self.action_space = spaces.Discrete(NUM_ACTIONS)
        self.observation_space = spaces.Box(low=-10, high=10, shape=(len(self.features)+1,), dtype=np.float32)

        self.current_step = 0
        self.episode_start = 0
        self.episode_end = 0
        self.position = FLAT
        self.exposure = 0.0
        self.equity = INITIAL_CAPITAL
        self.prev_equity = INITIAL_CAPITAL
        self.trade_count = 0
        self.total_reward = 0.0

    def _find_features(self):
        exclude = {"Datetime", "Date", "future_5m_return", "future_1d_return", "future_3d_return", "future_5d_return", "target", "trade_reward"}
        feats = []
        for c in self.data.columns:
            if c in exclude:
                continue
            if any(w in c.lower() for w in FORBIDDEN):
                continue
            if c.lower() in {"datetime", "date"}:
                continue
            feats.append(c)
        return feats

    def leakage_check(self):
        leaks = [f for f in self.features if any(w in f.lower() for w in FORBIDDEN)]
        if leaks:
            raise RuntimeError("LEAKAGE " + str(leaks))
        print(f"[DAY] Leakage PASSED  obs={len(self.features)+1}  is_intraday={getattr(self,'is_intraday',True)}")

    def _bars_to_close(self, idx: int) -> int:
        if "bars_to_close" in self.data.columns:
            try:
                return int(self.data["bars_to_close"].iloc[idx])
            except:
                return 99
        return 99

    def _build_obs(self, idx: int):
        base = self.X[idx]
        pos = np.array([self.exposure * POSITION_SCALE], dtype=np.float32)
        obs = np.concatenate([base, pos]).astype(np.float32)
        return np.clip(obs, -10, 10)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        max_start = max(0, len(self.X) - self.episode_length - 2)
        if max_start > 0:
            self.episode_start = int(self.np_random.integers(0, max_start+1))
        else:
            self.episode_start = 0
        self.episode_end = min(self.episode_start + self.episode_length, len(self.X)-1)
        self.current_step = self.episode_start
        self.position = FLAT
        self.exposure = 0.0
        self.equity = INITIAL_CAPITAL
        self.prev_equity = INITIAL_CAPITAL
        self.trade_count = 0
        self.total_reward = 0.0
        obs = self._build_obs(self.current_step)
        info = {"datetime": self.data[self.date_col].iloc[self.current_step], "exposure": self.exposure}
        return obs, info

    def step(self, action):
        action = int(action)
        if not self.action_space.contains(action):
            raise ValueError(action)
        old_exp = float(self.exposure)
        new_exp = float(ACTION_EXPOSURES[action])
        # EOD force flat: if next bar is final, force FLAT
        bars_left = self._bars_to_close(self.current_step)
        if bars_left <= 1 and action != FLAT:
            # force flat at close (day trading rule: no overnight)
            new_exp = 0.0
            action = FLAT
        # cost
        exp_change = abs(new_exp - old_exp)
        cost = exp_change * self.transaction_cost
        if exp_change > 1e-9:
            self.trade_count += 1
        market_ret = float(self.reward_returns[self.current_step])
        # if forced flat at close, we still get market_ret but exposure is 0
        strat_ret = new_exp * market_ret - cost
        # overnight penalty if holding into close (should be zero after forcing, but if somehow still exposed last bar, penalize)
        if bars_left <= 1 and new_exp != 0.0:
            strat_ret -= 0.005  # extra penalty for violating day trade rule

        self.prev_equity = self.equity
        self.equity *= (1.0 + strat_ret)
        if self.equity < 1e-6:
            self.equity = 1e-6
        self.position = action
        self.exposure = new_exp
        reward = float(np.log(self.equity / self.prev_equity)) if self.prev_equity > 0 else -1.0
        reward = float(np.clip(reward, -1, 1))
        self.total_reward += reward

        next_step = self.current_step + 1
        terminated = next_step >= self.episode_end
        if next_step >= len(self.X):
            terminated = True
            next_step = len(self.X)-1
        self.current_step = next_step
        obs = self._build_obs(self.current_step)
        info = {
            "datetime": self.data[self.date_col].iloc[self.current_step],
            "action": action,
            "action_name": ACTION_NAMES[action],
            "exposure": new_exp,
            "old_exposure": old_exp,
            "market_return": market_ret,
            "strategy_return": strat_ret,
            "cost": cost,
            "equity": self.equity,
            "bars_to_close": self._bars_to_close(self.current_step),
        }
        return obs, reward, terminated, False, info

    def render(self):
        print(f"[DAY] {self.data[self.date_col].iloc[self.current_step]} exp {self.exposure:+.2f} eq ${self.equity:,.2f}")

    def close(self): pass

def test_environment():
    env = TradingEnvDay()
    print(f"Rows {len(env.data)} feats {len(env.features)} obs {env.observation_space.shape}")
    env.leakage_check()
    obs, info = env.reset(seed=42)
    print("reset", len(obs), info)
    for i in range(10):
        a = env.action_space.sample()
        obs, r, term, trunc, info = env.step(a)
        print(i, info["action_name"], f"exp {info['exposure']:.2f}", f"ret {info['market_return']:.5f}", f"eq {info['equity']:.2f} bars_to_close {info['bars_to_close']}")
        if term: break
    print("PASSED")

if __name__ == "__main__":
    test_environment()
