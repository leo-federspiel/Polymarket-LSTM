# Trains the LSTM outcome-prediction model on resolved Polymarket markets

import json
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from create_lstm import lstm
from data_prep import FEATURES, load_datasets

EPOCHS = 30
PATIENCE = 5   # stop once val_loss hasn't improved for this many epochs in a row
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
CHECKPOINT_PATH = Path(__file__).parent / "lstm_checkpoint.pt"
# overwritten after every epoch while a run is in progress, so a dashboard can
# show live training status - the run's final state also gets appended to
# HISTORY_PATH so past runs stay visible after the process exits
CURRENT_RUN_PATH = Path(__file__).parent / "training_current.json"
HISTORY_PATH = Path(__file__).parent / "training_history.jsonl"


def train(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    for sequences, labels in loader:
        sequences, labels = sequences.to(device), labels.to(device)

        optimizer.zero_grad()
        preds = model(sequences)
        loss = criterion(preds, labels)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    with torch.no_grad():
        for sequences, labels in loader:
            sequences, labels = sequences.to(device), labels.to(device)
            preds = model(sequences)
            loss = criterion(preds, labels)
            total_loss += loss.item()
    return total_loss / len(loader)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _write_current_run(run):
    with open(CURRENT_RUN_PATH, "w") as f:
        json.dump(run, f, indent=2)


def main():
    device = get_device()
    started_at = datetime.now(timezone.utc).isoformat()
    train_ds, val_ds, val_market_ids = load_datasets()
    print(f"train windows: {len(train_ds)}, val windows: {len(val_ds)} (device={device})")

    if len(train_ds) == 0:
        raise RuntimeError(
            "No training data available - check polydata.db has resolved "
            "markets with enough price history"
        )

    run = {
        "started_at": started_at,
        "device": str(device),
        "train_windows": len(train_ds),
        "val_windows": len(val_ds),
        "val_markets": len(val_market_ids),
        "epochs": [],
        "status": "running",
    }
    _write_current_run(run)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = lstm(input_size=len(FEATURES)).to(device)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_score = float("inf")
    epochs_without_improvement = 0
    stopped_early = False
    for epoch in range(1, EPOCHS + 1):
        train_loss = train(model, train_loader, optimizer, criterion, device)
        val_loss = evaluate(model, val_loader, criterion, device) if len(val_ds) else float("nan")

        print(f"epoch {epoch:3d}  train_loss={train_loss:.4f}  val_loss={val_loss:.4f}")

        # fall back to train_loss when there's no val set, so a checkpoint
        # still gets saved instead of every "score < best" comparing against nan
        score = val_loss if len(val_ds) else train_loss
        if score < best_score:
            best_score = score
            epochs_without_improvement = 0
            torch.save({
                "model_state": model.state_dict(),
                "feature_columns": FEATURES,
                "mean": train_ds.mean,
                "std": train_ds.std,
                "input_size": len(FEATURES),
                # exact markets held out of this run's training set - lets a
                # backtester evaluate on genuinely out-of-sample markets even
                # after polydata.db has grown well past this run's snapshot
                "val_market_ids": val_market_ids,
            }, CHECKPOINT_PATH)
        else:
            epochs_without_improvement += 1

        run["epochs"].append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        run["best_score"] = best_score
        _write_current_run(run)

        # only trust the patience signal when there's an actual val set - with
        # no val set, score falls back to train_loss, which just keeps
        # improving and would never trigger a meaningful stop anyway
        if len(val_ds) and epochs_without_improvement >= PATIENCE:
            print(f"No val improvement for {PATIENCE} epochs - stopping early "
                  f"at epoch {epoch}/{EPOCHS}.")
            stopped_early = True
            break

    run["stopped_early"] = stopped_early
    run["status"] = "done"
    run["finished_at"] = datetime.now(timezone.utc).isoformat()
    _write_current_run(run)
    with open(HISTORY_PATH, "a") as f:
        f.write(json.dumps(run) + "\n")

    print(f"Best score={best_score:.4f}, checkpoint saved to {CHECKPOINT_PATH}")


if __name__ == "__main__":
    main()
