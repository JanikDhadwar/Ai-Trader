# Integration notes

This platform is wired directly to `github.com/JanikDhadwar/Ai-Trader`.
Nothing about your model, its training data, or its frozen weights is
reimplemented — the backend shells out to (or directly imports) your
actual scripts.

## What talks to what

| Platform file | Talks to |
|---|---|
| `repo_bridge.py` | Runs your real `multi_data_loader.py`, `features_live_v24.py`, `v28_safety_gate.py`, `v28_paper_runner.py`, `v28_paper_report.py` as subprocesses, using your repo's own `.venv`. Reads the real CSV/JSON files they produce. |
| `champion.py` | Reads/writes a small platform-only pointer file that says which model is the current champion. Reuses your `v28_paper_account.py` / `v28_validation.py` directly (imported, not copied) to run inference with a *promoted* challenger, the same way your own runner does it for the frozen model. |
| `trainer.py` | Trains challengers using the same `trading_env_v25.TradingEnvironment` your V27/V28 seeds were trained with, and the same 2-action wrapper pattern from `v27_training_loop.py` / `v28_multi_seed.py`. |
| `experience.py` | Builds the "experience dataset" (product plan section 8) from your real paper log + equity + trades, scored by the reward config you set in the UI. |
| `scheduler.py` | The only thing that decides *when* any of the above runs. |

## Why the frozen model is safe

Your own README says: *"Do not retrain, fine-tune, overwrite, or optimize
this frozen model from paper results."* This platform obeys that exactly:

- `repo_bridge.py` never opens `v28_seed_202_FROZEN.zip` for writing.
- `trainer.py` always creates a **brand-new** model file under
  `models/v28/v28_platform_candidates/<version>/model.zip`. It never
  writes into `models/v28/v28_seed_202_FROZEN.zip`, and never deletes or
  renames any existing model file.
- Promotion (`champion.write_pointer`) only ever writes to
  `data/platform/champion_pointer.json` — a new file this platform owns.
  Your repo's own `v28_paper_runner.py` is completely untouched and will
  always still run the frozen model correctly if you ever run it by hand.
- Every training run — passed or rejected — is kept forever in
  `data/platform/training_runs.json` and its own candidate folder. Nothing
  is overwritten (product plan section 7).

## Champion/challenger promotion, concretely

1. Default state: pointer says `V28-FROZEN`. Every day, `repo_bridge.py`
   runs your unmodified `v28_paper_runner.py`.
2. If you switch on closed-market training, the scheduler triggers it
   (`trainer.run_challenger_cycle`). It trains a fresh PPO model, evaluates
   it on the 2022–2023 development window, and compares it to the
   champion's **real** logged paper stats (computed the same way
   `v28_paper_report.py` computes them).
3. If the candidate is suspiciously good (win-rate implausibly high) or
   materially worse than the champion's real Sharpe, it's marked
   `rejected` and the pointer doesn't change.
4. If it passes, the pointer is updated to point at the candidate. From
   the next scheduled run onward, `champion.py`'s generalized runner
   (which mirrors `v28_paper_runner.py`'s exact logic, parameterized by
   model path) is used instead of the frozen runner — same paper account,
   same continuity, different brain making the day's call.
5. The frozen model is still there, untouched, forever, and you can always
   revert by deleting `data/platform/champion_pointer.json`.

## If you want to change training cadence, timesteps, or thresholds

All in `backend/app/config.py`:

- `CHALLENGER_TIMESTEPS` — PPO steps per daily training cycle (env var
  `V28_CHALLENGER_TIMESTEPS`, default 100,000). Lower this if a full daily
  cycle is too slow on your hardware.
- `MIN_SHARPE_VS_CHAMPION_RATIO`, `MAX_PLAUSIBLE_WIN_RATE`,
  `MAX_ACCEPTABLE_DRAWDOWN` — promotion safety thresholds.
- `DAILY_RUN_AFTER` — what time (ET) the platform considers it safe to
  assume the day's final bar has posted.
