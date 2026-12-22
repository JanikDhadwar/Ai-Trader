# V28 AI Trading Platform

A web control layer around your real, frozen V28 paper-trading system
(`github.com/Theshadow4837/Ai-Trader`). Paper trading only — real market
data, simulated money, no brokerage connection.

- **Paper Trading tab** — real equity, P&L, drawdown, trades, and the
  latest AI decision, all read from your repo's own persistent files.
- **AI Lab tab** — reward configuration, model registry, and the
  champion/challenger training history. Training runs automatically once
  per real trading day while paper trading is enabled — there's no
  "train" button to click for the normal loop.
- **Hard-blocked when disconnected** — if your repo, frozen model, or real
  market data aren't reachable and verified, the UI shows nothing but an
  "AI DISCONNECTED" screen. No mock data, ever.

Setup: see `ARCH_SETUP.md`.
How it's wired to your actual code: see `INTEGRATION.md`.

```bash
export AI_TRADER_REPO=~/Ai-Trader
./run.sh
# open http://127.0.0.1:8000
```
