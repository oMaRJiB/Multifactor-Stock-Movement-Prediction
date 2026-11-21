"""Build weekly GPR on the project's stock dates from the archived daily Stata file.

Source: Caldara and Iacoviello (2022), Measuring Geopolitical Risk.
https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.dta
Pass another official .dta path or URL to use a different download.
"""
import argparse
from itertools import count
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
SNAPSHOT = DATA / "raw/gpr/data_gpr_daily_recent_downloaded_20261120.dta"
FEATURE = "GPR_weekly_mean_lagged"


def build_features(source):
    daily = pd.read_stata(source, columns=["date", "DAY", "GPRD"])
    dates = daily["date"]
    if not pd.api.types.is_datetime64_any_dtype(dates):
        raise ValueError("Expected a Stata date in the date column.")
    if dates.isna().any() or dates.duplicated().any():
        raise ValueError("Daily GPR dates must be nonmissing and unique.")
    if dates.ne(pd.to_datetime(daily["DAY"], format="%Y%m%d")).any():
        raise ValueError("Stata date and DAY disagree.")
    if not pd.api.types.is_numeric_dtype(daily["GPRD"]):
        raise ValueError("Expected numerical daily GPRD values.")

    # W-SUN bins cover Monday through Sunday, including weekends.
    weeks = daily.set_index("date")["GPRD"].astype("float64").resample("W-SUN")
    weekly = weeks.mean().loc[weeks.count().eq(7)].rename(FEATURE)
    if weekly.empty:
        raise ValueError("No full weeks of daily GPR data.")
    weekly.index = (weekly.index + pd.Timedelta(days=3)).astype("datetime64[ns]")
    releases = weekly.rename_axis("available_on").reset_index()

    prices = pd.read_csv(DATA / "processed/stock_prices_semicleaned.csv", usecols=["Date"])
    trading_dates = pd.to_datetime(prices["Date"], format="%Y-%m-%d").astype("datetime64[ns]")
    if trading_dates.isna().any():
        raise ValueError("Stock data contains a missing Date.")
    calendar = trading_dates.drop_duplicates().sort_values().reset_index(drop=True).to_frame()
    aligned = pd.merge_asof(calendar, releases, left_on="Date", right_on="available_on",
                            direction="backward")
    if not aligned["Date"].equals(calendar["Date"]) or not aligned["Date"].is_unique:
        raise ValueError("The trading calendar changed during alignment.")
    if aligned["available_on"].gt(aligned["Date"]).any():
        raise ValueError("GPR assigned before its availability date.")
    if aligned.loc[aligned["Date"] < releases["available_on"].min(), FEATURE].notna().any():
        raise ValueError("A pre-release date received a GPR value.")
    return aligned[["Date", FEATURE]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", default=SNAPSHOT)
    features = build_features(parser.parse_args().source)
    for version in count():
        suffix = f"_{version}" if version else ""
        path = DATA / "processed" / f"gpr_features{suffix}.csv"
        try:
            features.to_csv(path, index=False, mode="x", date_format="%Y-%m-%d")
        except FileExistsError:
            continue
        print(f"Saved {path} ({len(features)} trading dates, {features[FEATURE].isna().sum()} missing)")
        break


if __name__ == "__main__":
    main()
