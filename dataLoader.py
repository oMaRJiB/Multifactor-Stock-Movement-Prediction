#RUN THIS FILE TO DOWNLOAD DATA
import yfinance as yf
import pandas as pd
from pathlib import Path
import requests
import os

RAW_DIR = Path("data/raw")
PRICES = RAW_DIR / "stock_prices_raw.csv"
METADATA = RAW_DIR / "stock_metadata_raw.csv"
API_KEY = os.getenv("FRED_API")

class dataLoader:
    def __init__(self, csv:Path, tickerColHead:str):
        self.stocks = pd.read_csv(csv)[tickerColHead].dropna().astype(str).str.strip()
        self.stocks = self.stocks[self.stocks != ""].drop_duplicates()

    def load(self):
        """ Load stored data"""
        try:
            return pd.read_csv(PRICES), pd.read_csv(METADATA)
        except FileNotFoundError as e:
            raise FileNotFoundError("Stored data not found. Run downloadTickers() first.") from e

    def downloadTicker(self, tick_sym:str):
        ticker = yf.Ticker(tick_sym)
        frame = yf.download(tickers=tick_sym,
                            period="max",
                            interval="1d",
                            group_by='column',
                            auto_adjust=False,
                            repair=True,
                            progress=True)
        if frame.empty:
            print(f"WARNING: no rows returned for {tick_sym}")
            return pd.DataFrame(), pd.DataFrame()

        # yfinance versions may return MultiIndex columns even for one ticker.
        if isinstance(frame.columns, pd.MultiIndex):
            frame.columns = frame.columns.get_level_values(0)

        frame = frame.reset_index()
        frame["Ticker"] = tick_sym

        try:
            info_dict = ticker.info
            if info_dict and isinstance(info_dict, dict):
                # Convert the flat metadata dictionary into a single-row dataframe
                info_frame = pd.DataFrame([info_dict])
            else:
                info_frame = pd.DataFrame([{"Ticker": tick_sym}])
        except Exception as e:
            print(f"WARNING: Could not fetch info metadata for {tick_sym}: {e}")
            info_frame = pd.DataFrame([{"Ticker": tick_sym}])

        return frame, info_frame

    def downloadTickers(self,overwrite=False, append=False):
        if((not overwrite) and (PRICES.is_file() and METADATA.is_file())):
            return
        if(append):
            pass
        else:   
            stock_frames = []
            info_frames = []
        for ticker in self.stocks:
            try:
                price_df, info_df = self.downloadTicker(ticker)
                if(not price_df.empty):
                    stock_frames.append(price_df)

                if(not info_df.empty):
                    info_frames.append(info_df)

            except Exception as e:
                print(f"WARNING: failed to download {ticker}: {e}")

        if(not stock_frames):
            raise RuntimeError("No stock data downloaded. Check internet access and ticker symbols.")

        prices = pd.concat(stock_frames, ignore_index=True)
        metadata = pd.concat(info_frames, ignore_index=True, sort=False)

        prices["Date"] = pd.to_datetime(prices["Date"], utc=True).dt.tz_convert(None)
        prices = prices.sort_values(["Ticker", "Date"]).reset_index(drop=True)

        RAW_DIR.mkdir(parents=True, exist_ok=True)
        prices.to_csv(PRICES, index=False)
        metadata.to_csv(METADATA, index=False)