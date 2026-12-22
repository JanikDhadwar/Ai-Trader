# Setup on Arch Linux

This wires the platform to your real Ai-Trader repo. There is one shared
Python virtualenv — the Ai-Trader repo's own `.venv` — used by both your
model code and the platform backend, so there's never a version mismatch
between the stable-baselines3/torch your models were built with and what
the platform trains challengers with.

## 1. System packages

```bash
sudo pacman -Syu --needed python python-pip git base-devel
```

Arch ships a very recent Python. stable-baselines3/torch can lag behind
brand-new Python releases — if step 3 fails to build torch, install a
slightly older Python via pyenv or AUR (`python311`) and use that instead
of the system `python` in the commands below.

## 2. Clone your repo (skip if you already have it)

```bash
cd ~
git clone https://github.com/Theshadow4837/Ai-Trader.git
cd Ai-Trader
```

## 3. Create the repo's virtualenv and install ITS requirements

```bash
python -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
```

This installs stable-baselines3, torch, gymnasium, pandas, numpy, and
yfinance — everything `v28_paper_runner.py` and the training scripts
already need.

## 4. Verify the repo on its own first

Before touching the platform at all, confirm the existing system works
exactly as documented in its README:

```bash
.venv/bin/python src/multi_data_loader.py
.venv/bin/python src/features_live_v24.py
.venv/bin/python src/v28_safety_gate.py
.venv/bin/python src/v28_paper_runner.py
.venv/bin/python src/v28_paper_report.py
```

If any of these fail, fix that first — the platform is a layer on top and
will refuse to run (hard-blocked, "AI DISCONNECTED") until these succeed.

## 5. Unzip the platform and point it at your repo

```bash
cd ~
unzip v28-platform.zip
export AI_TRADER_REPO=~/Ai-Trader
```

Add that `export` line to `~/.bashrc` or `~/.zshrc` so it's set every
session, or pass it inline each time as shown below.

## 6. Install the platform's extra requirements (into the SAME venv)

`run.sh` does this automatically, but to do it manually:

```bash
~/Ai-Trader/.venv/bin/pip install -r ~/v28-platform/backend/requirements.txt
```

## 7. Run it

```bash
cd ~/v28-platform
AI_TRADER_REPO=~/Ai-Trader ./run.sh
```

Open `http://127.0.0.1:8000` in a browser. If the repo/model aren't
reachable and verified (frozen model SHA-256 checked on every request),
you'll see a hard "AI DISCONNECTED" screen — no data, no fake numbers —
until it's fixed.

## 8. (Optional) Run it in the background / on boot

A simple systemd user service:

```bash
mkdir -p ~/.config/systemd/user
cat > ~/.config/systemd/user/v28-platform.service <<'EOF'
[Unit]
Description=V28 AI Trading Platform

[Service]
Environment=AI_TRADER_REPO=%h/Ai-Trader
WorkingDirectory=%h/v28-platform
ExecStart=%h/v28-platform/run.sh
Restart=on-failure

[Install]
WantedBy=default.target
EOF

systemctl --user daemon-reload
systemctl --user enable --now v28-platform.service
journalctl --user -u v28-platform.service -f
```

## What actually happens once it's running

- The backend polls every minute. It does **nothing** until you click
  **Enable Paper Trading** in the UI.
- Once enabled, it waits for each real NYSE trading day's session to
  close (4:15 PM ET, a few minutes after the actual close to make sure
  yfinance has posted the day's final bar), then runs your real daily
  pipeline — real `multi_data_loader.py` → real `features_live_v24.py` →
  real `v28_safety_gate.py` → real `v28_paper_runner.py` → real
  `v28_paper_report.py` — exactly once for that date.
- Immediately after, it kicks off one automatic challenger-training cycle
  in the background (a real PPO model trained on your real historical
  data, evaluated on the same held-out 2022–2023 window your V27/V28
  models were validated on). This is the "trains every day paper trading
  is enabled" loop.
- The frozen model file (`v28_seed_202_FROZEN.zip`) is never opened for
  writing by any part of this platform. A challenger only ever gets used
  going forward if it's promoted, and promotion only updates a small
  pointer file — see `INTEGRATION.md`.
- V28 makes one decision per trading day from the daily close (that's how
  the model itself is built — it isn't an intraday model), so there is
  nothing to show "throughout the day"; the dashboard reflects that day's
  decision once it exists.
