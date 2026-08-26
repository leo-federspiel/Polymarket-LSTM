# Backtests the trained LSTM's signal on out-of-sample markets and runs a
# Monte Carlo evaluation of how robust that performance is.
#
# "Out-of-sample" here means markets the checkpoint's training run held out of
# its training set (data_prep.load_datasets()'s market-level val split) -
# training.py persists exactly which market_ids those were into the
# checkpoint itself (val_market_ids), so this stays correct even after
# polydata.db has grown well past the size it was at training time. Older
# checkpoints saved before that existed fall back to re-deriving the split
# from the same seed, which is only approximate once new markets have
# resolved since training (see _val_market_ids below).

import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from create_lstm import lstm
from features import get_features
from data_prep import (
    db_path, WINDOW, STRIDE, MIN_HISTORY_HOURS, VAL_FRACTION, RANDOM_SEED,
    _ensure_schema, _resolved_outcomes, _price_history,
)

CHECKPOINT_PATH = Path(__file__).parent / "lstm_checkpoint.pt"
RESULTS_PATH = Path(__file__).parent / "backtest_results.json"

EDGE_THRESHOLD = 0.05   # only trade when |model_p - market_price| exceeds this
FEE = 0.02              # flat round-trip cost as a fraction of stake
STAKE = 1.0
N_SIMS = 5000
SWEEP_THRESHOLDS = [0.02, 0.05, 0.08, 0.12, 0.18, 0.25]


# ── model / split loading ───────────────────────────────────────────────────

def load_model(checkpoint_path=CHECKPOINT_PATH):
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = lstm(input_size=ckpt["input_size"])
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt["feature_columns"], ckpt["mean"], ckpt["std"], ckpt.get("val_market_ids")


def _rederive_val_market_ids(outcomes):
    """Best-effort fallback for checkpoints saved before val_market_ids was
    persisted. Only exact if polydata.db hasn't gained newly-resolved markets
    since that checkpoint was trained - otherwise the reshuffled pool differs
    and some "val" markets here may actually have been trained on."""
    rng = np.random.default_rng(RANDOM_SEED)
    market_ids = sorted({row[1] for row in outcomes})
    rng.shuffle(market_ids)
    if len(market_ids) > 1 and VAL_FRACTION > 0:
        n_val = max(1, min(len(market_ids) - 1, round(len(market_ids) * VAL_FRACTION)))
    else:
        n_val = 0
    return set(market_ids[:n_val])


# ── signal construction ─────────────────────────────────────────────────────

def build_signals(conn, model, feature_columns, mean, std, val_market_ids, stride=STRIDE):
    """One row per WINDOW-aligned point in every out-of-sample outcome's price
    history: what the model would have predicted at that point, the market's
    price at that point, and the outcome's eventual resolution."""
    outcomes = _resolved_outcomes(conn)
    if val_market_ids is None:
        val_market_ids = _rederive_val_market_ids(outcomes)
        approximate_split = True
    else:
        val_market_ids = set(val_market_ids)
        approximate_split = False

    rows = []
    for token_id, market_id, is_winner, start_date, end_date in outcomes:
        if market_id not in val_market_ids:
            continue
        prices = _price_history(conn, token_id)
        if len(prices) < MIN_HISTORY_HOURS:
            continue
        feats = get_features(prices, end_date, start_date)
        if len(feats) < WINDOW:
            continue

        values = feats[feature_columns].to_numpy(dtype="float32")
        timestamps = feats["timestamp"].to_numpy()
        market_prices = feats["price"].to_numpy(dtype="float32")

        starts = range(0, len(values) - WINDOW + 1, stride)
        windows = np.stack([values[i:i + WINDOW] for i in starts])
        x = (torch.from_numpy(windows) - mean) / std
        with torch.no_grad():
            preds = model(x).numpy()  # one forward pass per outcome, not per window

        for j, i in enumerate(starts):
            rows.append({
                "market_id": market_id,
                "token_id": token_id,
                "timestamp": timestamps[i + WINDOW - 1],
                "market_price": float(market_prices[i + WINDOW - 1]),
                "model_p": float(preds[j]),
                "is_winner": int(is_winner),
            })

    return pd.DataFrame(rows), approximate_split


# ── trade simulation ────────────────────────────────────────────────────────

def first_signal_trades(signals, edge_threshold):
    """One trade per outcome: the first time its signal crossed the edge
    threshold. Using every window as a separate 'trade' would pseudo-replicate
    the same market many times over (they share one is_winner outcome and
    overlapping price history) and overstate how much independent evidence
    the backtest actually has."""
    if signals.empty:
        return signals.assign(edge=[], side=[])
    df = signals.copy()
    df["edge"] = df["model_p"] - df["market_price"]
    df["side"] = np.where(df["edge"] > edge_threshold, "buy",
                  np.where(df["edge"] < -edge_threshold, "sell", "skip"))
    crossed = df[df["side"] != "skip"].sort_values("timestamp")
    return crossed.groupby("token_id", as_index=False).first()


def simulate_strategy(trades, fee=FEE, stake=STAKE):
    """buy = take the 'yes' side of this token at market_price, held to
    settlement; sell = take the complementary side. pnl is in probability-
    point units per unit stake (stake=1 by default)."""
    if trades.empty:
        return trades.assign(pnl=[])
    trades = trades.copy()
    payoff_buy = trades["is_winner"] - trades["market_price"]
    payoff_sell = trades["market_price"] - trades["is_winner"]
    trades["pnl"] = np.where(trades["side"] == "buy", payoff_buy, payoff_sell) * stake
    trades["pnl"] -= fee * stake
    return trades


def max_drawdown(trades):
    if trades.empty:
        return 0.0
    ordered = trades.sort_values("timestamp")
    cum = ordered["pnl"].cumsum()
    return float((cum.cummax() - cum).max())


def strategy_stats(trades):
    if trades.empty:
        return {"n_trades": 0}
    pnl = trades["pnl"].to_numpy()
    return {
        "n_trades": len(trades),
        "win_rate": float((pnl > 0).mean()),
        "mean_pnl": float(pnl.mean()),
        "total_pnl": float(pnl.sum()),
        # per-trade mean/std, NOT a Sharpe ratio - it has no time axis, so it
        # can't be annualized and treats same-day and year-apart trades
        # identically. See time_bucketed_metrics() for the real thing.
        "per_trade_mean_std_ratio": float(pnl.mean() / pnl.std()) if pnl.std() > 0 else None,
        "max_drawdown": max_drawdown(trades),
    }


def time_bucketed_metrics(trades, periods_per_year=365):
    """Sharpe/Sortino/Calmar/profit factor computed on a real daily return
    series. Every ratio here uses the SAME basis - the mean pnl of trades
    opened each day, i.e. the return on a single flat $1 stake blended across
    however many signals fired that day - so they're at least internally
    consistent. That basis is still a real simplification worth remembering:
    it assumes unlimited capital/liquidity to take every signal every day
    with no concurrent-position limit, no compounding, and pnl books to the
    entry day even though it only actually realizes at resolution. None of
    these numbers describe a realistic portfolio-level return - they describe
    the edge on a single repeated unit stake."""
    if trades.empty or len(trades) < 2:
        return {}

    df = trades.copy()
    df["date"] = pd.to_datetime(df["timestamp"]).dt.date
    daily = df.groupby("date")["pnl"].mean().sort_index()
    if len(daily) < 2:
        return {"n_days_span": 1}

    n_days = (daily.index.max() - daily.index.min()).days + 1
    mean_r, std_r = daily.mean(), daily.std()
    sharpe = float(mean_r / std_r * np.sqrt(periods_per_year)) if std_r > 0 else None

    downside = daily[daily < 0]
    downside_std = downside.std() if len(downside) > 1 else None
    sortino = float(mean_r / downside_std * np.sqrt(periods_per_year)) if downside_std else None

    annualized_return = float(mean_r * periods_per_year)

    # drawdown on the same per-stake daily-mean basis as everything else
    # above, not the aggregate multi-trade cumulative curve used elsewhere -
    # mixing bases would make calmar's numerator and denominator incomparable
    cum = daily.cumsum()
    dd = float((cum.cummax() - cum).max())
    calmar = float(annualized_return / dd) if dd > 0 else None

    gross_win = df.loc[df["pnl"] > 0, "pnl"].sum()
    gross_loss = df.loc[df["pnl"] < 0, "pnl"].sum()
    profit_factor = float(gross_win / abs(gross_loss)) if gross_loss < 0 else None

    return {
        "n_days_span": n_days,
        "sharpe": sharpe,
        "sortino": sortino,
        "calmar": calmar,
        "annualized_return": annualized_return,
        "profit_factor": profit_factor,
    }


# ── calibration ──────────────────────────────────────────────────────────────

def calibration_table(signals, n_bins=10):
    if signals.empty:
        return []
    df = signals.copy()
    df["bin"] = pd.cut(df["model_p"], bins=np.linspace(0, 1, n_bins + 1), include_lowest=True)
    grouped = (
        df.groupby("bin", observed=True)
        .agg(n=("is_winner", "size"), mean_model_p=("model_p", "mean"), actual_rate=("is_winner", "mean"))
        .reset_index()
    )
    return [
        {"bin": str(r["bin"]), "n": int(r["n"]), "mean_model_p": float(r["mean_model_p"]),
         "actual_rate": float(r["actual_rate"])}
        for _, r in grouped.iterrows()
    ]


# ── Monte Carlo ──────────────────────────────────────────────────────────────

def bootstrap_mean_pnl(trades, n_sims=N_SIMS, rng=None):
    """Resample the realized trades with replacement to get a distribution
    over mean pnl/trade - a confidence interval on the strategy's expected
    performance given the trades we actually observed."""
    rng = rng or np.random.default_rng(RANDOM_SEED)
    pnl = trades["pnl"].to_numpy()
    n = len(pnl)
    if n == 0:
        return np.array([])
    idx = rng.integers(0, n, size=(n_sims, n))
    return pnl[idx].mean(axis=1)


def null_baseline_mean_pnl(trades, fee=FEE, stake=STAKE, n_sims=N_SIMS, rng=None):
    """Same entry points and eventual outcomes, but side chosen at random
    (50/50) each simulation instead of by the model's edge - the bar the
    model's actual mean pnl has to clear to be better than chance on these
    exact markets, not just positive."""
    rng = rng or np.random.default_rng(RANDOM_SEED)
    n = len(trades)
    if n == 0:
        return np.array([])
    market_price = trades["market_price"].to_numpy()
    is_winner = trades["is_winner"].to_numpy()
    payoff_buy = is_winner - market_price
    payoff_sell = market_price - is_winner
    side = rng.integers(0, 2, size=(n_sims, n))
    pnl = np.where(side == 0, payoff_buy[None, :], payoff_sell[None, :]) * stake - fee * stake
    return pnl.mean(axis=1)


# ── report ───────────────────────────────────────────────────────────────────

def threshold_sweep(signals, thresholds, fee, stake):
    rows = []
    for t in thresholds:
        trades = simulate_strategy(first_signal_trades(signals, t), fee, stake)
        stats = strategy_stats(trades)
        stats["edge_threshold"] = t
        rows.append(stats)
    return rows


def run_backtest(checkpoint_path, edge_threshold, fee, stake, stride, n_sims):
    model, feature_columns, mean, std, ckpt_val_ids = load_model(checkpoint_path)

    conn = sqlite3.connect(db_path, timeout=30)
    try:
        _ensure_schema(conn)
        signals, approximate_split = build_signals(
            conn, model, feature_columns, mean, std, ckpt_val_ids, stride=stride
        )
    finally:
        conn.close()

    trades = simulate_strategy(first_signal_trades(signals, edge_threshold), fee, stake)
    stats = strategy_stats(trades)
    time_metrics = time_bucketed_metrics(trades)

    bootstrap = bootstrap_mean_pnl(trades, n_sims=n_sims)
    null = null_baseline_mean_pnl(trades, fee=fee, stake=stake, n_sims=n_sims)

    beats_chance_p = None
    if len(null) and stats.get("n_trades"):
        beats_chance_p = float((null >= stats["mean_pnl"]).mean())

    result = {
        "checkpoint": str(checkpoint_path),
        "approximate_split": approximate_split,
        "n_signal_windows": len(signals),
        "n_val_markets": signals["market_id"].nunique() if len(signals) else 0,
        "edge_threshold": edge_threshold,
        "fee": fee,
        "stake": stake,
        "strategy": stats,
        "time_bucketed": time_metrics,
        "monte_carlo": {
            "n_sims": n_sims,
            "bootstrap_mean_pnl_p5_p50_p95": (
                [float(x) for x in np.percentile(bootstrap, [5, 50, 95])] if len(bootstrap) else None
            ),
            "null_mean_pnl_p5_p50_p95": (
                [float(x) for x in np.percentile(null, [5, 50, 95])] if len(null) else None
            ),
            "prob_null_beats_actual": beats_chance_p,
        },
        "threshold_sweep": threshold_sweep(signals, SWEEP_THRESHOLDS, fee, stake),
        "calibration": calibration_table(signals),
    }
    return result


def print_report(result):
    print(f"checkpoint: {result['checkpoint']}")
    if result["approximate_split"]:
        print("WARNING: this checkpoint predates persisted val_market_ids - the "
              "out-of-sample split was re-derived and may be approximate if "
              "polydata.db has grown since this checkpoint was trained. "
              "Retrain to get an exact split.")
    print(f"out-of-sample: {result['n_val_markets']} markets, {result['n_signal_windows']} signal windows")
    print()

    s = result["strategy"]
    print(f"strategy (edge_threshold={result['edge_threshold']}, fee={result['fee']}, stake={result['stake']}):")
    if s["n_trades"] == 0:
        print("  no trades crossed the edge threshold")
    else:
        print(f"  trades:       {s['n_trades']}")
        print(f"  win rate:     {s['win_rate']:.1%}")
        print(f"  mean pnl:     {s['mean_pnl']:+.4f}/trade")
        print(f"  total pnl:    {s['total_pnl']:+.4f}")
        print(f"  max drawdown: {s['max_drawdown']:.4f}")
    print()

    tm = result.get("time_bucketed") or {}
    if tm.get("sharpe") is not None:
        print(f"time-bucketed, per-$1-stake basis (over {tm['n_days_span']} days, annualized x sqrt(365)):")
        print("  NOTE: assumes unlimited capital/liquidity to take every signal every day, "
              "no compounding, no concurrent-position limit - not a realistic portfolio return.")
        print(f"  sharpe:            {tm['sharpe']:.2f}")
        print(f"  sortino:           {tm['sortino']:.2f}" if tm.get("sortino") is not None else "  sortino:           n/a (no down days)")
        print(f"  calmar:            {tm['calmar']:.2f}" if tm.get("calmar") is not None else "  calmar:            n/a")
        print(f"  profit factor:     {tm['profit_factor']:.2f}" if tm.get("profit_factor") is not None else "  profit factor:     n/a (no losing trades)")
        print(f"  annualized return: {tm['annualized_return']:+.2f}")
        print()

    mc = result["monte_carlo"]
    print(f"monte carlo ({mc['n_sims']} sims):")
    if mc["bootstrap_mean_pnl_p5_p50_p95"]:
        p5, p50, p95 = mc["bootstrap_mean_pnl_p5_p50_p95"]
        print(f"  bootstrap mean pnl/trade   90% CI: [{p5:+.4f}, {p95:+.4f}]  (median {p50:+.4f})")
    if mc["null_mean_pnl_p5_p50_p95"]:
        p5, p50, p95 = mc["null_mean_pnl_p5_p50_p95"]
        print(f"  random-side null mean pnl  90% CI: [{p5:+.4f}, {p95:+.4f}]  (median {p50:+.4f})")
    if mc["prob_null_beats_actual"] is not None:
        print(f"  P(random side does at least as well as the model): {mc['prob_null_beats_actual']:.1%}")
    print()

    print("threshold sweep:")
    print(f"  {'threshold':>9}  {'trades':>7}  {'win%':>6}  {'mean pnl':>9}  {'total pnl':>10}")
    for row in result["threshold_sweep"]:
        if row["n_trades"] == 0:
            print(f"  {row['edge_threshold']:>9}  {0:>7}  {'-':>6}  {'-':>9}  {'-':>10}")
        else:
            print(f"  {row['edge_threshold']:>9}  {row['n_trades']:>7}  "
                  f"{row['win_rate']*100:>5.1f}%  {row['mean_pnl']:>+9.4f}  {row['total_pnl']:>+10.4f}")
    print()

    print("calibration (all signal windows, not just trades):")
    print(f"  {'bin':>14}  {'n':>7}  {'mean model_p':>12}  {'actual rate':>11}")
    for row in result["calibration"]:
        print(f"  {row['bin']:>14}  {row['n']:>7}  {row['mean_model_p']:>12.3f}  {row['actual_rate']:>11.3f}")


def main():
    parser = argparse.ArgumentParser(
        description="Backtest + Monte Carlo evaluation of the trained LSTM's signal, out-of-sample"
    )
    parser.add_argument("--checkpoint", default=str(CHECKPOINT_PATH))
    parser.add_argument("--edge-threshold", type=float, default=EDGE_THRESHOLD)
    parser.add_argument("--fee", type=float, default=FEE)
    parser.add_argument("--stake", type=float, default=STAKE)
    parser.add_argument("--stride", type=int, default=STRIDE)
    parser.add_argument("--n-sims", type=int, default=N_SIMS)
    parser.add_argument("--out", default=str(RESULTS_PATH))
    args = parser.parse_args()

    result = run_backtest(
        Path(args.checkpoint), args.edge_threshold, args.fee, args.stake, args.stride, args.n_sims
    )
    print_report(result)

    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nFull results written to {args.out}")


if __name__ == "__main__":
    main()
