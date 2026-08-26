# Turns polydata.db into windowed sequence datasets for the LSTM

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from features import get_features

db_path = Path(__file__).parent / "polydata.db"

WINDOW = 48              # hours of history per training example
STRIDE = 6               # hours between consecutive windows from the same outcome -
                          # windowing every hour would overlap ~98% and blow up both
                          # memory and sample redundancy on long-lived markets
MIN_HISTORY_HOURS = 72   # skip outcomes with too little price history to be useful
VAL_FRACTION = 0.15
RANDOM_SEED = 0

FEATURES = [
    "price", "logit_price", "price_delta_1h", "price_delta_24h",
    "rolling_mean_24h", "rolling_std_24h", "volatility_24h",
    "frac_elapsed", "dist_from_50", "price_vs_24h_mean"
]


class market_data(Dataset):
    def __init__(self, markets_df_list, stride=STRIDE):
        sequences = []
        labels = []

        for df, label in markets_df_list:
            features = df[FEATURES].values

            for i in range(0, len(features) - WINDOW + 1, stride):
                sequences.append(features[i:i + WINDOW])
                labels.append(float(label))

        self.sequences: torch.Tensor = torch.tensor(np.array(sequences, dtype=np.float32))
        self.labels: torch.Tensor = torch.tensor(labels, dtype=torch.float32)
        self.mean: torch.Tensor | None = None
        self.std: torch.Tensor | None = None

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, i):
        return self.sequences[i], self.labels[i]


def _ensure_schema(conn):
    # data_prep.py can run against polydata.db without fetch.py ever having
    # been restarted since start_date was added - migrate here too so this
    # module doesn't depend on fetch.py's init_db() having already run
    cols = {row[1] for row in conn.execute("PRAGMA table_info(markets)")}
    if "start_date" not in cols:
        conn.execute("ALTER TABLE markets ADD COLUMN start_date TEXT")
        conn.commit()


def _resolved_outcomes(conn):
    return conn.execute("""
        SELECT o.token_id, o.market_id, o.is_winner, m.start_date, m.end_date
        FROM outcomes o
        JOIN markets m ON m.id = o.market_id
        WHERE m.resolved = 1 AND o.is_winner IS NOT NULL
    """).fetchall()


def _price_history(conn, token_id):
    return pd.read_sql_query(
        "SELECT timestamp, price FROM prices WHERE token_id = ? ORDER BY timestamp",
        conn, params=(token_id,)
    )


def load_datasets(conn=None, stride=STRIDE):
    """Build train/val torch Datasets from polydata.db.

    Splits by market_id (not by window) so a market's outcomes never end up
    on both sides of the split - two outcomes of the same market are mirror
    images of each other and would leak between train and val. Labels come
    from outcomes.is_winner (set by fetch.py's mark_resolved), not the
    outcome text, since outcome labels aren't reliably "YES"/"NO" - many
    markets are categorical (team names, numeric ranges, etc).
    """
    own_conn = conn is None
    conn = conn or sqlite3.connect(db_path, timeout=30)
    try:
        _ensure_schema(conn)
        outcomes = _resolved_outcomes(conn)

        rng = np.random.default_rng(RANDOM_SEED)
        market_ids = sorted({row[1] for row in outcomes})
        rng.shuffle(market_ids)
        # reserve at least one val market once there's enough to split, but
        # never claim the only market and leave nothing to train on
        if len(market_ids) > 1 and VAL_FRACTION > 0:
            n_val = max(1, min(len(market_ids) - 1, round(len(market_ids) * VAL_FRACTION)))
        else:
            n_val = 0
        val_markets = set(market_ids[:n_val])

        train_list, val_list = [], []
        for token_id, market_id, is_winner, start_date, end_date in outcomes:
            prices = _price_history(conn, token_id)
            if len(prices) < MIN_HISTORY_HOURS:
                continue
            feats = get_features(prices, end_date, start_date)
            if len(feats) < WINDOW:
                continue

            target = val_list if market_id in val_markets else train_list
            target.append((feats, is_winner))
    finally:
        if own_conn:
            conn.close()

    train_ds = market_data(train_list, stride=stride)
    val_ds = market_data(val_list, stride=stride)

    # normalize using train statistics only, so val performance isn't
    # inflated by leaking its own distribution into the scaling
    if len(train_ds):
        mean = train_ds.sequences.mean(dim=(0, 1))
        std = train_ds.sequences.std(dim=(0, 1))
        std[std == 0] = 1.0
    else:
        mean = torch.zeros(len(FEATURES))
        std = torch.ones(len(FEATURES))

    if len(train_ds):
        train_ds.sequences = (train_ds.sequences - mean) / std
    if len(val_ds):
        val_ds.sequences = (val_ds.sequences - mean) / std
    train_ds.mean, train_ds.std = mean, std

    # returned (not just used internally) so callers can persist exactly which
    # markets were held out - re-deriving this later from the seed alone stops
    # being reliable once new markets resolve and the shuffled pool grows
    return train_ds, val_ds, sorted(val_markets)


if __name__ == "__main__":
    train_ds, val_ds, val_market_ids = load_datasets()
    print(f"train windows: {len(train_ds)}, val windows: {len(val_ds)}, val markets: {len(val_market_ids)}")
