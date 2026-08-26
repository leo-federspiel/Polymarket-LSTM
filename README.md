# Polymarket-LSTM

Predicts Polymarket outcome probabilities from historical price behavior using an LSTM,
trained on real market resolutions.

## Pipeline

```
fetch.py  --continuously-->  polydata.db  --> data_prep.py --> training.py --> lstm_checkpoint.pt --> predict.py
(daemon, keep running)         (SQLite)      (feature windows)   (train loop)     (saved model)      (score a live market)
```

- **`fetch.py`** - long-running daemon. Every hour: syncs markets/outcomes from the
  Gamma API, pulls hourly price history for every open outcome from the CLOB API, and
  marks markets resolved (with each outcome's final win/loss) once their end date has
  passed. Start it once and leave it running - the rest of the pipeline reads whatever
  is currently in `polydata.db`, so more history accumulates the longer it runs.
- **`features.py`** - turns one outcome's raw price series into a model-ready feature
  frame (logit price, rolling mean/std/volatility, time-to-resolution, etc.), resampled
  onto an hourly grid so gaps in collection don't corrupt the rolling windows.
- **`data_prep.py`** - reads resolved markets out of `polydata.db`, builds sliding
  48-hour feature windows per outcome, and splits train/val **by market** (so a
  market's two outcomes never end up on opposite sides of the split).
- **`create_lstm.py`** - the model: a 2-layer LSTM -> sigmoid, outputting P(this
  outcome wins).
- **`training.py`** - trains the model on `data_prep.py`'s output, checkpointing to
  `lstm_checkpoint.pt` whenever validation loss improves.
- **`predict.py`** - loads the checkpoint and scores a given market's current
  outcomes from their live price history.

## Setup

```bash
python3 -m venv .lstm
source .lstm/bin/activate
pip install -r requirements.txt
```

## Running it

```bash
# 1. Start the data collector and leave it running
nohup python fetch.py > fetch.log 2>&1 &

# 2. Train (rerun any time you want a model off the current DB snapshot)
python training.py

# 3. Score a market's outcomes with the trained model
python predict.py <market_id>
```

Find a `market_id` with:
```bash
sqlite3 polydata.db "SELECT id, question FROM markets WHERE resolved = 0 LIMIT 10;"
```

## Notes / known limitations

- **Outcome probabilities don't sum to 1.** Each outcome is scored independently -
  the model never sees the other outcomes in the same market, so there's nothing
  enforcing complementarity. Treat each `model_p` as a standalone estimate, not a
  normalized distribution.
- **Predicting on a resolved market is a backtest, not a forecast** - `predict.py`
  doesn't check `resolved` status, so it happily scores a closed market using
  whatever price history is on file (which is usually already collapsed near 0/1 by
  that point).
- `polydata.db` is SQLite in **WAL mode**, so `data_prep.py`/`predict.py` can read
  concurrently while `fetch.py` is writing without hitting "database is locked".
- `fetch.py` is resilient to transient network drops (retries with backoff, bounded
  timeouts) and to the machine sleeping mid-cycle - it just picks back up, no manual
  recovery needed. If you want to prevent the sleeps outright: `caffeinate -s python fetch.py`.
- `polydata.db`, `fetch.log`, and `lstm_checkpoint.pt` are gitignored - they're
  local, regenerable state, not part of the checked-in project.
