# V28 AI Trading Platform

A web control layer around your real, frozen V28 paper-trading system
(`github.com/JanikDhadwar/Ai-Trader`). Paper trading only — real market
data, simulated money, no brokerage connection.

- **Paper Trading tab** — real equity, P&L, drawdown, trades, and the
  latest AI decision, all read from your repo's own persistent files.
- **AI Lab tab** — reward configuration, model registry, and the
  champion/challenger training history. Automatic training is off until you
  switch on both Auto and closed-market training.
- **Hard-blocked when disconnected** — if your repo, frozen model, or real
  market data aren't reachable and verified, the UI shows nothing but an
  "AI DISCONNECTED" screen. No mock data, ever.

Nothing runs by itself until you switch it on. The platform has no login,
so it only accepts requests from its own page on the same computer.

Windows, from the repo root (sets up on the first run, then starts):

```bat
scripts\platform_windows.bat
```

Use `--port` if port 8000 is taken.

Linux setup: see `ARCH_SETUP.md`.
How it's wired to your actual code: see `INTEGRATION.md`.

```bash
export AI_TRADER_REPO=~/Ai-Trader
./run.sh
# open http://127.0.0.1:8000
```
