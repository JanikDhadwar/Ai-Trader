"""Day-trading trainer — intraday 5m, $10 start, flat at close."""
from __future__ import annotations
import contextlib, json, os, sys, threading, time, uuid
from pathlib import Path
from . import config

_lock = threading.Lock()
_status = {"state":"idle","detail":"","started_at":None,"progress":[],"timesteps":0,"total_timesteps":0,"pct":0.0}

def get_status():
    with _lock: return dict(_status)
def _set(**kw):
    with _lock: _status.update(kw)

def _ensure_path():
    if str(config.SRC_DIR) not in sys.path:
        sys.path.insert(0, str(config.SRC_DIR))

@contextlib.contextmanager
def _cwd():
    o=os.getcwd(); os.chdir(config.AI_TRADER_REPO)
    try: yield
    finally: os.chdir(o)

def run_cycle(timesteps: int | None = None, triggered_by="scheduler"):
    if _status["state"]=="training":
        return {"status":"already_running"}
    timesteps = timesteps or 500000
    vid=str(uuid.uuid4())[:8]
    _set(state="training", detail="starting day model ($10 start, 5m bars)", started_at=time.time(), progress=[], timesteps=0, total_timesteps=timesteps, pct=0.0)
    try:
        _ensure_path()
        import numpy as np
        from stable_baselines3 import PPO
        from stable_baselines3.common.callbacks import BaseCallback

        from trading_env_day import TradingEnvDay

        class Prog(BaseCallback):
            def __init__(self):
                super().__init__(); self._t=time.time()
            def _on_step(self):
                if self.num_timesteps % 1000 == 0:
                    buf=list(self.model.ep_info_buffer) if self.model.ep_info_buffer else []
                    mean_r=float(sum(e["r"] for e in buf)/len(buf)) if buf else None
                    el=time.time()-self._t; fps=self.num_timesteps/el if el>1e-6 else 0; eta=(timesteps-self.num_timesteps)/fps if fps>1e-6 else 0; pct=100*self.num_timesteps/timesteps
                    with _lock:
                        _status["progress"].append({"timesteps":self.num_timesteps,"mean_episode_reward":mean_r,"t":time.time()})
                        _status["progress"]=_status["progress"][-800:]
                        _status.update(timesteps=self.num_timesteps,total_timesteps=timesteps,pct=pct,elapsed_sec=el,eta_sec=eta,fps=fps,mean_episode_reward=mean_r)
                if self.num_timesteps % 5000==0:
                    el=time.time()-self._t; fps=self.num_timesteps/el if el>1e-6 else 0; eta=(timesteps-self.num_timesteps)/fps if fps>1e-6 else 0
                    pct=100*self.num_timesteps/timesteps
                    buf=list(self.model.ep_info_buffer) if self.model.ep_info_buffer else []
                    mean_r=float(sum(e["r"] for e in buf)/len(buf)) if buf else None
                    _set(detail=f"day training {self.num_timesteps:,}/{timesteps:,} ({pct:.1f}%) ETA {eta/60:.1f}min {fps:.0f} s/s" + (f" mean {mean_r:+.3f}" if mean_r is not None else ""), timesteps=self.num_timesteps, pct=pct)
                return True

        seed=int(time.time())%100000
        _set(detail=f"building day env (52 obs, $10 start) seed={seed}")
        with _cwd():
            env=TradingEnvDay(episode_length=390, seed=seed)
            model=PPO("MlpPolicy", env, policy_kwargs=dict(net_arch=dict(pi=[256,256],vf=[256,256])), seed=seed, verbose=0, device="cpu", learning_rate=3e-4, n_steps=2048, batch_size=64, n_epochs=10, gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.01)
            _set(detail=f"training day PPO 5 actions 52 obs {timesteps:,} steps seed={seed} $10")
            model.learn(total_timesteps=timesteps, callback=Prog())
        # evaluate quickly
        with _cwd():
            dev=TradingEnvDay(episode_length=390, seed=seed)
            rews=[]
            for _ in range(5):
                obs,_=dev.reset(seed=seed)
                done=False; tot=0
                while not done:
                    a,_=model.predict(obs, deterministic=True)
                    obs, rew, term, trunc,_=dev.step(int(a)); tot+=rew; done=term or trunc
                rews.append(tot)
            mean_dev=float(np.mean(rews))
        # save model
        out=Path("models/day")/f"day_seed_{seed}.zip"
        out.parent.mkdir(parents=True, exist_ok=True)
        with _cwd():
            model.save(str(out))
        # also save best
        import shutil
        try:
            src = config.AI_TRADER_REPO / out if not out.is_absolute() else out
            dst = config.AI_TRADER_REPO / "models/day/day_best.zip"
            if src.exists():
                shutil.copy(str(src), str(dst))
        except:
            pass

        _set(state="idle", detail=f"day cycle complete seed {seed} mean_rew {mean_dev:+.3f} $10", timesteps=timesteps, pct=100.0)
        return {"status":"ok", "seed":seed, "mean_dev":mean_dev}
    except Exception as e:
        _set(state="error", detail=str(e))
        return {"status":"error","error":str(e)}

def train_async(timesteps=None, triggered_by="manual"):
    t=threading.Thread(target=run_cycle, args=(timesteps,triggered_by), daemon=True)
    t.start()
