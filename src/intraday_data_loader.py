"""Download and validate intraday (5m) bars for day-trading."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import yfinance as yf

TICKERS = {
    "SPY": "SPY",
    "QQQ": "QQQ",
    "IWM": "IWM",
    "DIA": "DIA",
    "VIX": "^VIX",
}

# yfinance limits: 1m -> 7d, 5m -> 60d, 15m -> 60d, 60m -> 730d
INTERVAL = "5m"
PERIOD = "60d"
DATA_DIR = Path("data/intraday")
REQUIRED_COLUMNS = ["Datetime", "Open", "High", "Low", "Close", "Volume"]


def clean_intraday(data: pd.DataFrame, name: str) -> pd.DataFrame:
    if data.empty:
        raise RuntimeError(f"No intraday data for {name}")
    data = data.copy()
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    # yfinance with interval returns Datetime index
    data.index.name = "Datetime"
    data = data.reset_index()
    # handle column name variations
    if "Datetime" not in data.columns:
        if "Date" in data.columns:
            data = data.rename(columns={"Date": "Datetime"})
        elif "index" in data.columns:
            data = data.rename(columns={"index": "Datetime"})
    # ensure columns exist
    for c in ["Open", "High", "Low", "Close", "Volume"]:
        if c not in data.columns:
            raise RuntimeError(f"{name} missing {c}")
    data["Datetime"] = pd.to_datetime(data["Datetime"], errors="coerce", utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None)
    for c in ["Open", "High", "Low", "Close", "Volume"]:
        data[c] = pd.to_numeric(data[c], errors="coerce")
    data = data.dropna(subset=["Datetime", "Open", "High", "Low", "Close"])
    data = data.sort_values("Datetime").drop_duplicates("Datetime", keep="last").reset_index(drop=True)
    if len(data) == 0:
        raise RuntimeError(f"{name} has no valid rows")
    if (data[["Open", "High", "Low", "Close"]] <= 0).any().any():
        raise RuntimeError(f"{name} non-positive OHLC")
    if (data["Volume"] < 0).any():
        raise RuntimeError(f"{name} negative volume")
    # filter to regular session 09:30-16:00 ET
    data["time"] = data["Datetime"].dt.time
    # keep only 09:30 inclusive to 16:00 exclusive on intraday
    data = data[(data["Datetime"].dt.time >= pd.to_datetime("09:30").time()) & (data["Datetime"].dt.time <= pd.to_datetime("16:00").time())]
    data = data.drop(columns=["time"])
    data = data.sort_values("Datetime").reset_index(drop=True)
    return data[REQUIRED_COLUMNS]


def download_intraday(name: str, ticker: str) -> pd.DataFrame:
    print(f"Downloading {name} ({ticker}) {INTERVAL} {PERIOD}...")
    raw = yf.download(
        ticker,
        period=PERIOD,
        interval=INTERVAL,
        auto_adjust=True,
        progress=False,
        multi_level_index=False,
    )
    data = clean_intraday(raw, name)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out = DATA_DIR / f"{name}_{INTERVAL}.csv"
    data.to_csv(out, index=False)
    print(f"Saved {len(data)} bars to {out}  latest: {data['Datetime'].iloc[-1]}")
    return data


def main() -> None:
    print("=" * 60)
    print("INTRADAY DATA UPDATE  (5m bars, ~60d)")
    print("=" * 60)
    results = {}
    for name, ticker in TICKERS.items():
        results[name] = download_intraday(name, ticker)
        print()
    # sync check: same latest trading day
    latest = {k: v["Datetime"].iloc[-1].strftime("%Y-%m-%d %H:%M") for k, v in results.items()}
    print(latest)


if __name__ == "__main__":
    main()
