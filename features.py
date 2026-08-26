import numpy as np
import pandas as pd


def get_features(df, end_date, start_date=None, max_gap_hours=6):
    df = df.copy().sort_values("timestamp")
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="s")
    df = df.set_index("timestamp")

    df = df.resample("1h").last()
    df["price"] = df["price"].ffill(limit=max_gap_hours)

    price = df["price"].clip(0.01, 0.99)

    df["logit_price"] = np.log(price / (1 - price))
    df["price_delta_1h"] = df["price"].diff(1)
    df["price_delta_24h"] = df["price"].diff(24)
    df["rolling_mean_24h"] = df["price"].rolling(24).mean()
    df["rolling_std_24h"] = df["price"].rolling(24).std()
    df["volatility_24h"] = df["price"].pct_change().rolling(24).std()
    df["range_24h"] = df["price"].rolling(24).max() - df["price"].rolling(24).min()
    df["price_vs_24h_mean"] = df["price"] - df["rolling_mean_24h"]

    
    end = pd.to_datetime(end_date, utc=True).tz_localize(None)
    start = pd.to_datetime(start_date, utc=True).tz_localize(None) if start_date else df.index[0]
    total_hours = max((end - start).total_seconds() / 3600, 1e-9)
    df["hours_to_end"] = (end - df.index).total_seconds() / 3600
    df["frac_elapsed"] = 1 - (df["hours_to_end"] / total_hours)
    df["dist_from_50"] = abs(df["price"] - 0.5)

    df = df.dropna()  
    return df.reset_index()
