# Scores a market's live outcomes with a trained checkpoint from training.py

import argparse
import sqlite3
from pathlib import Path

import pandas as pd
import torch

from create_lstm import lstm
from data_prep import WINDOW
from features import get_features

db_path = Path(__file__).parent / "polydata.db"
CHECKPOINT_PATH = Path(__file__).parent / "lstm_checkpoint.pt"


def load_model(checkpoint_path=CHECKPOINT_PATH):
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = lstm(input_size=ckpt["input_size"])
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt["feature_columns"], ckpt["mean"], ckpt["std"]


def _market_and_outcomes(conn, market_id):
    market = conn.execute(
        "SELECT question, start_date, end_date, resolved FROM markets WHERE id = ?",
        (market_id,)
    ).fetchone()
    if market is None:
        raise ValueError(f"no market with id {market_id!r} in {db_path}")

    outcomes = conn.execute(
        "SELECT token_id, outcome_label FROM outcomes WHERE market_id = ?",
        (market_id,)
    ).fetchall()
    return market, outcomes


def _price_history(conn, token_id):
    return pd.read_sql_query(
        "SELECT timestamp, price FROM prices WHERE token_id = ? ORDER BY timestamp",
        conn, params=(token_id,)
    )


def predict_market(market_id, model, feature_columns, mean, std, conn=None):
    """Returns (question, resolved, [(outcome_label, model_prob_or_None, last_price), ...]).
    model_prob is None when there isn't enough price history yet to fill one window."""
    own_conn = conn is None
    conn = conn or sqlite3.connect(db_path, timeout=30)
    try:
        (question, start_date, end_date, resolved), outcomes = _market_and_outcomes(conn, market_id)

        results = []
        for token_id, label in outcomes:
            prices = _price_history(conn, token_id)
            last_price = float(prices["price"].iloc[-1]) if len(prices) else None

            if len(prices) < WINDOW:
                results.append((label, None, last_price))
                continue

            feats = get_features(prices, end_date, start_date)
            if len(feats) < WINDOW:
                results.append((label, None, last_price))
                continue

            window = feats[feature_columns].to_numpy(dtype="float32")[-WINDOW:]
            x = (torch.from_numpy(window) - mean) / std
            with torch.no_grad():
                prob = model(x.unsqueeze(0)).item()

            results.append((label, prob, last_price))
    finally:
        if own_conn:
            conn.close()

    return question, bool(resolved), results


def main():
    parser = argparse.ArgumentParser(description="Score a Polymarket market's outcomes with the trained LSTM")
    parser.add_argument("market_id", help="Gamma market id, matching the id column in polydata.db's markets table")
    parser.add_argument("--checkpoint", default=str(CHECKPOINT_PATH))
    args = parser.parse_args()

    model, feature_columns, mean, std = load_model(Path(args.checkpoint))
    question, resolved, results = predict_market(args.market_id, model, feature_columns, mean, std)

    print(f"{question}  (resolved={resolved})")
    for label, prob, last_price in results:
        price_str = f"{last_price:.3f}" if last_price is not None else "n/a"
        if prob is None:
            print(f"  {label:20s}  not enough price history yet (last_price={price_str})")
        else:
            print(f"  {label:20s}  model_p={prob:.3f}   market_price={price_str}")


if __name__ == "__main__":
    main()
