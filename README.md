# Polymarket-LSTM

Predicts Polymarket outcome probabilities from historical price behavior using an LSTM,
trained on real market resolutions.

## Pipeline

```
fetch.py  --continuously-->  polydata.db  --> data_prep.py --> training.py --> lstm_checkpoint.pt --> predict.py
(daemon, keep running)         (SQLite)      (feature windows)   (train loop)     (saved model)      (score a live market)
```

- **`fetch.py`**: long-running scraper. Every hour, it syncs markets/outcomes from the
  Gamma API, pulls hourly price history for every open outcome from the CLOB API, and
  marks markets resolved (with each outcome's final win/loss) once their end date has
  passed. Just leave it on in the background because `polydata.db` accumulates more history the longer it runs.
- **`features.py`**: turns one outcome's raw price series into a model-ready feature
  frame (rolling mean/std/volatility, time-to-resolution, etc.).
- **`data_prep.py`**: reads resolved markets out of `polydata.db`, builds sliding
  48-hour feature windows per outcome, and splits train/val by market (so
  two outcomes from the same market never end up on opposite sides of the split).
- **`create_lstm.py`**: makes a 2-layer LSTM -> sigmoid, outputting the P(this
  outcome wins).
- **`training.py`**: trains the model on `data_prep.py`'s output, checkpointing to
  `lstm_checkpoint.pt` whenever validation loss improves (preventing overfitting).
- **`predict.py`**: loads the checkpoint and scores a given market's current
  outcomes from their live price history.

## Setup

```bash
python3 -m venv .lstm
source .lstm/bin/activate
pip install -r requirements.txt
```

## How to Run

```bash
# 1. Start the data collector and leave it running
nohup python fetch.py > fetch.log 2>&1 &

# 2. Train it
python training.py

# 3. Score outcomes with the trained model
python predict.py <market_id>
```
## Notes

- The outcome probabilities don't sum to 1. Each outcome is scored independently,
  so the model never sees the other outcomes in the same market. 'Yes'/'No' still
  has arbitrage because each is treated as a standalone.
- Predictions for resolved markets are not forcasts. Running `predict.py`
  doesn't check `resolved` status, so it scores the closed market using
  the price history on file (which is usually already near 0/1 by
  that point).
- `fetch.py` may sleep mid-cycle due to the user's computer, but it just picks back up, without manual
  recovery needed. `caffeinate -s python fetch.py` kicks it back up if it slows.
- `polydata.db`, `fetch.log`, and `lstm_checkpoint.pt` are gitignored.
