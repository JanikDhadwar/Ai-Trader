"""Build intraday feature file for day-trading from 5m bars."""

from pathlib import Path
import pandas as pd
import numpy as np

INTRADAY_DIR = Path("data/intraday")
OUTPUT_FILE = Path("data/intraday_features.csv")
INTERVAL = "5m"

TICKERS = ["SPY", "QQQ", "IWM", "DIA", "VIX"]


def load_intraday(ticker: str) -> pd.DataFrame:
    p = INTRADAY_DIR / f"{ticker}_{INTERVAL}.csv"
    if not p.exists():
        raise FileNotFoundError(f"Missing {p} — run intraday_data_loader.py first")
    df = pd.read_csv(p)
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    return df.sort_values("Datetime").reset_index(drop=True)


def add_intraday_features(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    df = df.copy()
    close = df["Close"]
    # 5m bars: 12 = 1h, 78 = 1 trading day
    for n, label in [(6, "30m"), (12, "1h"), (78, "1d")]:
        if len(df) > n:
            df[f"{prefix}_return_{label}"] = close / close.shift(n) - 1
    # rolling vol (1h =12 bars)
    df[f"{prefix}_vol_12"] = close.pct_change().rolling(12).std()
    df[f"{prefix}_vol_78"] = close.pct_change().rolling(78).std()
    # sma distance on 5m close: 78 (~1d)
    for w in [78]:
        sma = close.rolling(w).mean()
        df[f"{prefix}_sma{w}"] = sma
        df[f"{prefix}_dist_sma{w}"] = close / sma - 1
    # range
    df[f"{prefix}_range"] = (df["High"] - df["Low"]) / close
    # volume ratio - handle 0 volume (VIX)
    vol_mean = df["Volume"].rolling(78).mean().replace(0, np.nan)
    df[f"{prefix}_vol_ratio"] = df["Volume"] / vol_mean
    df[f"{prefix}_vol_ratio"] = df[f"{prefix}_vol_ratio"].replace([np.inf, -np.inf], np.nan).fillna(1.0)
    return df


def main():
    print("=" * 60)
    print("INTRADAY FEATURE BUILD  (5m)")
    print("=" * 60)
    # load and featurize each ticker
    combined = None
    for ticker in TICKERS:
        df = load_intraday(ticker)
        df = add_intraday_features(df, ticker)
        keep = ["Datetime"] + [c for c in df.columns if c.startswith(f"{ticker}_")]
        df = df[keep]
        if combined is None:
            combined = df
        else:
            combined = combined.merge(df, on="Datetime", how="inner")
    # time-of-day features (critical for day trading: must be flat at close)
    combined["minutes_since_open"] = (combined["Datetime"].dt.hour * 60 + combined["Datetime"].dt.minute) - (9 * 60 + 30)
    combined["bars_since_open"] = combined["minutes_since_open"] // 5
    # bars to close: 78 bars per day (09:30-16:00 = 390 min /5 =78)
    combined["bars_to_close"] = 78 - combined["bars_since_open"]
    combined["is_open"] = ((combined["bars_since_open"] >= 0) & (combined["bars_since_open"] < 78)).astype(int)
    combined["is_final_hour"] = (combined["bars_to_close"] <= 12).astype(int)  # last hour
    combined["is_final_bar"] = (combined["bars_to_close"] <= 1).astype(int)
    # sort and forward fill? drop rows where any feature is na due to rolling windows
    combined = combined.sort_values("Datetime").reset_index(drop=True)
    before = len(combined)
    # Require only SPY core warmup (78 bars ~1 day), fill rest gracefully
    # VIX volume can be 0 leading to NaNs, so we fill after dropping SPY warmup
    combined = combined.dropna(subset=["SPY_return_1d", "SPY_vol_78", "SPY_sma78"]).reset_index(drop=True)
    # fill remaining minor NaNs (e.g., other tickers' edge) with 0
    numeric_cols = combined.select_dtypes(include=[np.number]).columns
    combined[numeric_cols] = combined[numeric_cols].fillna(0)
    print(f"Dropped {before - len(combined)} warmup rows, {len(combined)} bars remain")
    # add target for training: next 5m return (internal, will be used as reward_returns)
    spy_close = combined.merge(load_intraday("SPY")[["Datetime", "Close"]].rename(columns={"Close": "SPY_close_raw"}), on="Datetime", how="left")["SPY_close_raw"]
    # compute next-bar return
    combined["future_5m_return"] = spy_close.shift(-1) / spy_close - 1
    combined["future_5m_return"] = combined["future_5m_return"].fillna(0)

    # save
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(OUTPUT_FILE, index=False)
    print(f"Saved {len(combined)} rows to {OUTPUT_FILE}")
    print(f"Columns: {len(combined.columns)-1} features + Datetime")
    print(combined.tail(3).to_string())


if __name__ == "__main__":
    main()
