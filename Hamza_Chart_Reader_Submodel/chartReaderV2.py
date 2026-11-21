from pathlib import Path

import numpy as np
import pandas as pd

INPUT = Path("data/processed/stock_features.csv")
OUTPUT = Path("data/processed/chart_reader_v2_features.csv")

BASE_FEATURES = [
    "return_1d","return_5d","return_10d","return_20d",
    "close_vs_sma_10","close_vs_sma_20","close_vs_sma_50","close_vs_sma_100","close_vs_sma_200",
    "trend_slope_10","trend_strength_10_20","trend_strength_20_50",
    "trend_up","trend_down","volatility_10d","volatility_20d",
    "consolidation_range_10","intraday_return","daily_range_pct",
    "volume_ratio_20","volume_confirmation",
    "distance_from_resistance_20","distance_from_support_20",
    "breakout_up_20","breakdown_20",
    "higher_high","higher_low","lower_high","lower_low",
    "bullish_reversal","bearish_reversal",
]

REQUIRED = ["Date","Ticker","Open","High","Low","Close","Volume","target_up"]


def add_v2(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["Ticker","Date"]).reset_index(drop=True)
    g = df.groupby("Ticker", group_keys=False)

    prev_high = g["High"].shift(1)
    prev_low = g["Low"].shift(1)
    prior4_high = g["High"].transform(lambda s: s.shift(2).rolling(4, min_periods=4).max())
    prior4_low = g["Low"].transform(lambda s: s.shift(2).rolling(4, min_periods=4).min())

    df["swing_high_event"] = (
        prev_high.notna() & prior4_high.notna() & (prev_high >= prior4_high)
    ).astype("int8")
    df["swing_low_event"] = (
        prev_low.notna() & prior4_low.notna() & (prev_low <= prior4_low)
    ).astype("int8")

    sh = prev_high.where(df["swing_high_event"].eq(1))
    sl = prev_low.where(df["swing_low_event"].eq(1))

    df["swing_high_level"] = sh.groupby(df["Ticker"]).ffill()
    df["swing_low_level"] = sl.groupby(df["Ticker"]).ffill()

    prior_sh = sh.groupby(df["Ticker"]).ffill().groupby(df["Ticker"]).shift(1)
    prior_sl = sl.groupby(df["Ticker"]).ffill().groupby(df["Ticker"]).shift(1)

    df["v2_higher_high"] = (df["swing_high_event"].eq(1) & prior_sh.notna() & (prev_high > prior_sh)).astype("int8")
    df["v2_lower_high"] = (df["swing_high_event"].eq(1) & prior_sh.notna() & (prev_high < prior_sh)).astype("int8")
    df["v2_higher_low"] = (df["swing_low_event"].eq(1) & prior_sl.notna() & (prev_low > prior_sl)).astype("int8")
    df["v2_lower_low"] = (df["swing_low_event"].eq(1) & prior_sl.notna() & (prev_low < prior_sl)).astype("int8")

    df["distance_to_swing_high"] = df["Close"] / df["swing_high_level"] - 1
    df["distance_to_swing_low"] = df["Close"] / df["swing_low_level"] - 1

    known_high = df.groupby("Ticker")["swing_high_level"].shift(1)
    known_low = df.groupby("Ticker")["swing_low_level"].shift(1)
    prev_close = g["Close"].shift(1)

    df["bullish_bos"] = (
        known_high.notna() & (df["Close"] > known_high) & (prev_close <= known_high)
    ).astype("int8")
    df["bearish_bos"] = (
        known_low.notna() & (df["Close"] < known_low) & (prev_close >= known_low)
    ).astype("int8")

    candle_range = df["High"] - df["Low"]
    safe_range = candle_range.replace(0, np.nan)
    body = (df["Close"] - df["Open"]).abs()
    upper = df["High"] - df[["Open","Close"]].max(axis=1)
    lower = df[["Open","Close"]].min(axis=1) - df["Low"]

    df["candle_body_pct"] = body / safe_range
    df["upper_wick_pct"] = upper / safe_range
    df["lower_wick_pct"] = lower / safe_range
    df["close_position_in_range"] = (df["Close"] - df["Low"]) / safe_range

    flat = candle_range.eq(0)
    df.loc[flat, ["candle_body_pct","upper_wick_pct","lower_wick_pct","close_position_in_range"]] = 0.0

    prior_vol20 = g["Volume"].transform(lambda s: s.shift(1).rolling(20, min_periods=20).mean())
    high_volume = df["Volume"] > prior_vol20

    df["breakout_volume_confirmation"] = (
        (df["breakout_up_20"].eq(1) | df["bullish_bos"].eq(1)) & high_volume
    ).astype("int8")
    df["breakdown_volume_confirmation"] = (
        (df["breakdown_20"].eq(1) | df["bearish_bos"].eq(1)) & high_volume
    ).astype("int8")

    return df


def main():
    if not INPUT.exists():
        raise FileNotFoundError(f"{INPUT} not found")

    available = set(pd.read_csv(INPUT, nrows=0).columns)
    wanted = REQUIRED + BASE_FEATURES
    missing = [c for c in wanted if c not in available]
    if missing:
        raise ValueError("Missing expected columns: " + ", ".join(missing))

    print(f"Loading selected columns from {INPUT} ...")
    df = pd.read_csv(INPUT, usecols=wanted)
    print("Loaded:", df.shape)

    df = add_v2(df)

    v2 = [
        "swing_high_event","swing_low_event","swing_high_level","swing_low_level",
        "v2_higher_high","v2_higher_low","v2_lower_high","v2_lower_low",
        "distance_to_swing_high","distance_to_swing_low",
        "bullish_bos","bearish_bos",
        "candle_body_pct","upper_wick_pct","lower_wick_pct","close_position_in_range",
        "breakout_volume_confirmation","breakdown_volume_confirmation",
    ]

    cols = ["Date","Ticker"] + BASE_FEATURES + v2 + ["target_up"]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    df[cols].to_csv(OUTPUT, index=False)

    print("Saved:", OUTPUT)
    print("Output shape:", df[cols].shape)
    print("Tickers:", df["Ticker"].nunique())
    print("Date range:", df["Date"].min().date(), "to", df["Date"].max().date())
    print("Missing targets:", int(df["target_up"].isna().sum()))
    for c in ["swing_high_event","swing_low_event","bullish_bos","bearish_bos",
              "breakout_volume_confirmation","breakdown_volume_confirmation"]:
        print(f"{c}: {int(df[c].sum())}")


if __name__ == "__main__":
    main()
