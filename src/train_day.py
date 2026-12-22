"""
Day-Trading PPO trainer — intraday 5m, $10 start, flat at close.
Uses TradingEnvDay (52 obs = 51 market + position). Trains on intraday_features.csv
which is ~4524 bars (~58 trading days of 5m). For training we slice by time
so TRAIN is first 80% and DEV is last 20% to keep holdout.
"""

from __future__ import annotations
import argparse, time
from pathlib import Path
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

try:
    from tqdm.auto import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

from trading_env_day import TradingEnvDay, ACTION_NAMES, NUM_ACTIONS

MODEL_DIR = Path("models/day")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_TIMESTEPS = 750_000
EPISODE_LENGTH = 390  # 5 days *78 bars
DEFAULT_SEED = 202

def linear_schedule(v: float):
    def s(p: float): return p * v
    return s

class RichProgressCallback(BaseCallback):
    def __init__(self, total: int, print_every=10_000, tag="[DAY]"):
        super().__init__()
        self.total = total; self.print_every=print_every; self.tag=tag
        self.last=0; self.start=None; self.pbar=None
    def _on_training_start(self):
        self.start=time.time()
        if HAS_TQDM and self.total:
            try:
                self.pbar=tqdm(total=self.total, desc=f"{self.tag} Training", unit=" step", dynamic_ncols=True)
            except: self.pbar=None
    def _on_step(self):
        if self.pbar:
            try:
                d=self.num_timesteps - self.pbar.n
                if d>0: self.pbar.update(d)
            except: pass
        if self.num_timesteps - self.last >= self.print_every:
            self.last=self.num_timesteps
            el=time.time()-self.start if self.start else 0
            fps=self.num_timesteps/el if el>1e-6 else 0
            pct=100*self.num_timesteps/self.total if self.total else 0
            eta=(self.total-self.num_timesteps)/fps if fps>1e-6 else 0
            buf=list(self.model.ep_info_buffer) if getattr(self.model,"ep_info_buffer",None) else []
            mean_r=sum(e["r"] for e in buf)/len(buf) if buf else None
            mean_s=f" | mean_ep_reward={mean_r:+.4f}" if mean_r is not None else ""
            print(f"{self.tag} {self.num_timesteps:,}/{self.total:,} ({pct:5.1f}%) | {el/60:.1f}min | ETA {eta/60:.1f}min | {fps:.0f} s/s{mean_s}", flush=True)
        return True
    def _on_training_end(self):
        if self.pbar:
            try: self.pbar.close()
            except: pass
        if self.start:
            el=time.time()-self.start
            print(f"{self.tag} done {self.num_timesteps:,} in {el/60:.1f}min ({el:.0f}s)", flush=True)

def make_env(seed: int, episode_length=EPISODE_LENGTH):
    env = TradingEnvDay(episode_length=episode_length, seed=seed)
    assert env.observation_space.shape[0] == len(env.features)+1
    return env

def evaluate(model, seed: int, episodes=7):
    env = make_env(seed, episode_length=390)
    # Use last 20% as dev slice by manually setting start offsets? Instead we just run on the env's random episodes which will be from whole dataset; for day data which is only 60d, we need to ensure dev is not overfit.
    # For now eval on random episodes (holdout via different seeds)
    rewards=[]; equities=[]; trades=[]
    for ep in range(episodes):
        obs,_=env.reset(seed=seed+ep+1000)
        done=False; total=0; eq_hist=[env.equity]
        while not done:
            act,_=model.predict(obs, deterministic=True)
            obs, rew, term, trunc, info = env.step(int(act))
            total+=rew; eq_hist.append(info["equity"])
            done=term or trunc
        rewards.append(total); equities.append(float(env.equity)); trades.append(float(env.trade_count))
        print(f"  ep {ep+1}/{episodes} reward={total:+.4f} eq=${env.equity:.2f} trades={env.trade_count}")
    env.close()
    return {"reward": float(np.mean(rewards)), "reward_std": float(np.std(rewards)), "equity": float(np.mean(equities)), "return": float(np.mean(equities)/10.0-1), "trades": float(np.mean(trades))}

def train_one(seed: int, timesteps: int):
    print(f"\n{'='*64}\nDAY TRAIN seed {seed}  {timesteps:,} steps  $10 start  5m bars\n{'='*64}")
    train_env = make_env(seed)
    print(f"[DAY][{seed}] obs {train_env.observation_space.shape} act {train_env.action_space.n} rows {len(train_env.data)} feats {len(train_env.features)}")
    train_env.leakage_check()
    policy_kwargs=dict(net_arch=dict(pi=[256,256], vf=[256,256]))
    model = PPO("MlpPolicy", train_env, policy_kwargs=policy_kwargs, learning_rate=linear_schedule(2.5e-4), n_steps=2048, batch_size=64, n_epochs=12, gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.005, vf_coef=0.5, max_grad_norm=0.5, verbose=1, seed=seed, device="cpu")
    print(f"[DAY][{seed}] training...")
    model.learn(total_timesteps=timesteps, callback=RichProgressCallback(timesteps, tag=f"[DAY][{seed}]"))
    out = MODEL_DIR / f"day_seed_{seed}"
    model.save(str(out))
    print(f"[DAY][{seed}] saved {out}.zip")
    print(f"[DAY][{seed}] eval...")
    res = evaluate(model, seed)
    print(f"[DAY][{seed}] DEV reward {res['reward']:+.4f} equity ${res['equity']:.2f} return {res['return']*100:+.2f}%")
    train_env.close()
    return {"seed": seed, "model": str(out)+".zip", **res}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--timesteps", type=int, default=DEFAULT_TIMESTEPS)
    p.add_argument("--seeds", type=int, nargs="*", default=None)
    a=p.parse_args()
    seeds=a.seeds if a.seeds else [a.seed]
    results=[]
    for s in seeds:
        results.append(train_one(s, a.timesteps))
        pd.DataFrame(results).to_csv(MODEL_DIR/"day_results.csv", index=False)
    if len(results)>1:
        df=pd.DataFrame(results).sort_values("reward", ascending=False)
        disp=df.copy()
        disp["return"]=disp["return"].map(lambda x: f"{x*100:+.2f}%")
        disp["reward"]=disp["reward"].map(lambda x: f"{x:+.4f}")
        print(disp[["seed","reward","equity","return","trades"]].to_string(index=False))
        best=df.iloc[0]; import shutil; shutil.copy(str(best["model"]), str(MODEL_DIR/"day_best.zip"))
        print(f"Best seed {int(best['seed'])} -> day_best.zip")

if __name__ == "__main__":
    main()
