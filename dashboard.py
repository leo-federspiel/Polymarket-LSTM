"""
Status dashboard for the Polymarket-LSTM pipeline - generates dashboard.html
(no server needed).

Run:      python3 dashboard.py
Then:     open dashboard.html

Or keep it updating while fetch.py/training.py run in the background:
          python3 dashboard.py --watch      (regenerates every 30s - just
                                              refresh the browser tab)
"""
import json
import re
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT              = Path(__file__).parent
DB_PATH           = ROOT / "polydata.db"
LOG_PATH          = ROOT / "fetch.log"
CHECKPOINT_PATH   = ROOT / "lstm_checkpoint.pt"
CURRENT_RUN_PATH  = ROOT / "training_current.json"
HISTORY_PATH      = ROOT / "training_history.jsonl"
BACKTEST_PATH     = ROOT / "backtest_results.json"
OUTPUT            = ROOT / "dashboard.html"

SYNC_INTERVAL_SECONDS = 3600  # matches fetch.py
WATCH_INTERVAL_SECONDS = 30


# ── process / log inspection ────────────────────────────────────────────────

def _process_running(script_name):
    try:
        out = subprocess.run(["ps", "aux"], capture_output=True, text=True, timeout=5).stdout
    except Exception:
        return False
    return any(script_name in line and "grep" not in line for line in out.splitlines())


def _tail_log(path, n=500):
    if not path.is_file():
        return []
    with open(path, "r", errors="ignore") as f:
        return f.readlines()[-n:]


_TS_RE = re.compile(r"^\[(\d{4}-\d{2}-\d{2}[ T][\d:.+-]+)\]")

def fetch_status():
    running = _process_running("fetch.py")
    lines = _tail_log(LOG_PATH)

    last_ts, last_line = None, None
    errors = []
    for line in reversed(lines):
        m = _TS_RE.match(line)
        if m and last_ts is None:
            last_ts, last_line = m.group(1), line.strip()
        if "Error in" in line and len(errors) < 5:
            errors.append(line.strip())

    age_seconds, stale = None, False
    if last_ts:
        try:
            last_dt = datetime.fromisoformat(last_ts)
            age_seconds = (datetime.now(timezone.utc) - last_dt).total_seconds()
            stale = age_seconds > SYNC_INTERVAL_SECONDS * 3
        except ValueError:
            pass

    return {
        "running": running,
        "last_line": last_line,
        "age_seconds": age_seconds,
        "stale": stale,
        "recent_errors": errors,
    }


# ── database stats ──────────────────────────────────────────────────────────

def db_stats():
    if not DB_PATH.is_file():
        return None
    conn = sqlite3.connect(DB_PATH, timeout=30)
    try:
        markets  = conn.execute("SELECT COUNT(*) FROM markets").fetchone()[0]
        resolved = conn.execute("SELECT COUNT(*) FROM markets WHERE resolved=1").fetchone()[0]
        outcomes = conn.execute("SELECT COUNT(*) FROM outcomes").fetchone()[0]
        labeled  = conn.execute("SELECT COUNT(*) FROM outcomes WHERE is_winner IS NOT NULL").fetchone()[0]
        prices   = conn.execute("SELECT COUNT(*) FROM prices").fetchone()[0]
        daily = conn.execute("""
            SELECT substr(updated_at, 1, 10) AS day, COUNT(*)
            FROM markets GROUP BY day ORDER BY day DESC LIMIT 14
        """).fetchall()
    finally:
        conn.close()
    return {
        "markets": markets, "resolved": resolved, "outcomes": outcomes,
        "labeled": labeled, "prices": prices,
        "size_bytes": DB_PATH.stat().st_size,
        "daily": list(reversed(daily)),
    }


# ── training / checkpoint ───────────────────────────────────────────────────

def training_info():
    current = None
    if CURRENT_RUN_PATH.is_file():
        try:
            current = json.loads(CURRENT_RUN_PATH.read_text())
        except (json.JSONDecodeError, OSError):
            current = None

    process_running = _process_running("training.py")
    if current and current.get("status") == "running" and not process_running:
        current["status"] = "interrupted"

    history = []
    if HISTORY_PATH.is_file():
        for line in HISTORY_PATH.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                history.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    checkpoint = None
    if CHECKPOINT_PATH.is_file():
        stat = CHECKPOINT_PATH.stat()
        checkpoint = {
            "mtime": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
            "size_bytes": stat.st_size,
            "feature_columns": [], "input_size": None,
        }
        try:
            ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
            checkpoint["feature_columns"] = ckpt.get("feature_columns", [])
            checkpoint["input_size"] = ckpt.get("input_size")
        except Exception:
            pass

    return {"current": current, "history": history, "checkpoint": checkpoint, "process_running": process_running}


# ── backtest ─────────────────────────────────────────────────────────────────

def backtest_info():
    if not BACKTEST_PATH.is_file():
        return None
    try:
        return json.loads(BACKTEST_PATH.read_text())
    except (json.JSONDecodeError, OSError):
        return None


# ── formatting helpers ──────────────────────────────────────────────────────

def _fmt_n(n):
    return f"{n:,}"

def _fmt_bytes(n):
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"

def _fmt_age(seconds):
    if seconds is None:
        return "unknown"
    if seconds < 60:
        return f"{seconds:.0f}s ago"
    if seconds < 3600:
        return f"{seconds/60:.0f}m ago"
    if seconds < 86400:
        return f"{seconds/3600:.1f}h ago"
    return f"{seconds/86400:.1f}d ago"


# ── SVG charts ───────────────────────────────────────────────────────────────

def _loss_curve_svg(epochs):
    if not epochs:
        return ""
    W, H = 480, 200
    PL, PR, PT, PB = 40, 16, 16, 24
    chart_w, chart_h = W - PL - PR, H - PT - PB
    n = len(epochs)

    vals = [e["train_loss"] for e in epochs] + \
           [e["val_loss"] for e in epochs if isinstance(e.get("val_loss"), (int, float)) and e["val_loss"] == e["val_loss"]]
    if not vals:
        return ""
    lo, hi = min(vals), max(vals)
    if hi - lo < 1e-9:
        hi = lo + 1.0

    def xy(i, v):
        x = PL + chart_w * i / max(n - 1, 1)
        y = PT + chart_h - chart_h * (v - lo) / (hi - lo)
        return x, y

    def polyline(key, color):
        pts = []
        for i, e in enumerate(epochs):
            v = e.get(key)
            if not isinstance(v, (int, float)) or v != v:
                continue
            x, y = xy(i, v)
            pts.append(f"{x:.1f},{y:.1f}")
        if len(pts) < 2:
            return ""
        return f'<polyline points="{" ".join(pts)}" fill="none" stroke="{color}" stroke-width="2"/>'

    grid = []
    for frac in (0, 0.5, 1):
        y = PT + chart_h - chart_h * frac
        val = lo + (hi - lo) * frac
        grid.append(f'<line x1="{PL}" y1="{y:.1f}" x2="{W-PR}" y2="{y:.1f}" stroke="#eee"/>')
        grid.append(f'<text x="{PL-6}" y="{y+3:.1f}" text-anchor="end" font-size="9" fill="#888">{val:.3f}</text>')

    legend = (
        f'<rect x="{PL}" y="2" width="10" height="10" fill="#4c78a8"/>'
        f'<text x="{PL+14}" y="11" font-size="10" fill="#444">train</text>'
        f'<rect x="{PL+58}" y="2" width="10" height="10" fill="#e45756"/>'
        f'<text x="{PL+72}" y="11" font-size="10" fill="#444">val</text>'
    )

    return (f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
            f'xmlns="http://www.w3.org/2000/svg" font-family="sans-serif">'
            f'{"".join(grid)}{polyline("train_loss", "#4c78a8")}{polyline("val_loss", "#e45756")}{legend}</svg>')


def _growth_bar_svg(daily):
    n = len(daily)
    if n == 0:
        return ""
    BAR_W, GAP = 22, 6
    PL, PR, PT, PB = 34, 10, 10, 26
    max_v = max(c for _, c in daily) or 1
    H_chart = 100
    W = PL + n * BAR_W + (n - 1) * GAP + PR
    H = PT + H_chart + PB
    els = [f'<line x1="{PL}" y1="{PT+H_chart}" x2="{W-PR}" y2="{PT+H_chart}" stroke="#ddd"/>']
    for i, (day, count) in enumerate(daily):
        x = PL + i * (BAR_W + GAP)
        h = H_chart * count / max_v
        y = PT + H_chart - h
        els.append(f'<rect x="{x}" y="{y:.1f}" width="{BAR_W}" height="{h:.1f}" fill="#4c78a8" rx="2"/>')
        els.append(f'<text x="{x+BAR_W/2:.1f}" y="{y-4:.1f}" text-anchor="middle" font-size="9" fill="#333">{count}</text>')
        els.append(f'<text x="{x+BAR_W/2:.1f}" y="{PT+H_chart+14}" text-anchor="middle" font-size="8" fill="#666">{day[5:]}</text>')
    return (f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
            f'xmlns="http://www.w3.org/2000/svg" font-family="sans-serif">{"".join(els)}</svg>')


# ── HTML ─────────────────────────────────────────────────────────────────────

CSS = """
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;
  background:#f5f7fa;color:#1a1a2e;padding:24px}
h1{font-size:26px;font-weight:700;margin-bottom:4px}
.subtitle{color:#666;font-size:13px;margin-bottom:20px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:16px}
.card{background:#fff;border-radius:8px;box-shadow:0 1px 4px rgba(0,0,0,.1);padding:20px}
.card h2{font-size:15px;font-weight:700;margin-bottom:12px;display:flex;align-items:center;gap:8px}
.dot{width:9px;height:9px;border-radius:50%;display:inline-block}
.dot.ok{background:#54a24b}
.dot.warn{background:#e4a24b}
.dot.bad{background:#e45756}
.stat-row{display:flex;justify-content:space-between;font-size:13px;padding:4px 0;
  border-bottom:1px solid #f0f0f0}
.stat-row:last-child{border-bottom:none}
.stat-row .label{color:#666}
.stat-row .value{font-weight:600}
.mono{font-family:ui-monospace,Menlo,monospace;font-size:11px;color:#555;
  background:#f7f7f9;padding:6px 8px;border-radius:4px;margin-top:6px;
  white-space:pre-wrap;word-break:break-all}
.errors{margin-top:8px}
.errors .mono{color:#a33;background:#fdf2f2;margin-top:4px}
table.hist{border-collapse:collapse;width:100%;font-size:12px;margin-top:10px}
table.hist th{text-align:left;color:#666;font-weight:600;padding:4px 8px;
  border-bottom:2px solid #eee;white-space:nowrap}
table.hist td{padding:4px 8px;border-bottom:1px solid #f3f3f3;white-space:nowrap}
.badge{font-size:10px;padding:2px 8px;border-radius:10px;font-weight:600}
.badge.running{background:#e8f0fe;color:#4c78a8}
.badge.done{background:#e9f7ec;color:#387d3c}
.badge.interrupted{background:#fdf2f2;color:#a33}
.badge.warn{background:#fdf6e3;color:#a67c1f}
.empty{color:#999;font-size:12px;font-style:italic}
/* charts and tables can get wider than the card as epochs/dates/rows pile up -
   scroll them inside their own box instead of spilling past the card edge */
.chart-wrap, .table-wrap{overflow-x:auto;max-width:100%;margin-top:6px}
.chart-wrap svg{display:block}
.card{overflow:hidden}
h3.subhead{font-size:12px;font-weight:700;color:#666;margin-top:14px;margin-bottom:2px;
  text-transform:uppercase;letter-spacing:.03em}
"""

def _card_open(title, dot=None):
    dot_html = f'<span class="dot {dot}"></span>' if dot else ""
    return f'<div class="card"><h2>{dot_html}{title}</h2>'

def _stat(label, value):
    return f'<div class="stat-row"><span class="label">{label}</span><span class="value">{value}</span></div>'

def build_html():
    now = datetime.now(timezone.utc)
    fs = fetch_status()
    db = db_stats()
    ti = training_info()

    # fetcher card
    if not fs["running"]:
        dot = "bad"
    elif fs["stale"]:
        dot = "warn"
    else:
        dot = "ok"
    status_word = "running" if fs["running"] else "not running"
    fetcher_card = _card_open("Fetcher", dot)
    fetcher_card += _stat("Process", status_word)
    fetcher_card += _stat("Last log activity", _fmt_age(fs["age_seconds"]))
    if fs["stale"] and fs["running"]:
        fetcher_card += '<div class="empty">last activity is older than 3 sync cycles - check fetch.log</div>'
    if fs["last_line"]:
        fetcher_card += f'<div class="mono">{fs["last_line"]}</div>'
    if fs["recent_errors"]:
        fetcher_card += '<div class="errors"><div class="stat-row"><span class="label">Recent errors</span></div>'
        for e in fs["recent_errors"][:3]:
            fetcher_card += f'<div class="mono">{e[:200]}</div>'
        fetcher_card += '</div>'
    fetcher_card += "</div>"

    # database card
    db_card = _card_open("Database", "ok" if db else "bad")
    if db:
        db_card += _stat("Markets", _fmt_n(db["markets"]))
        db_card += _stat("Resolved markets", _fmt_n(db["resolved"]))
        db_card += _stat("Outcomes", _fmt_n(db["outcomes"]))
        db_card += _stat("Labeled outcomes", _fmt_n(db["labeled"]))
        db_card += _stat("Price rows", _fmt_n(db["prices"]))
        db_card += _stat("File size", _fmt_bytes(db["size_bytes"]))
        chart = _growth_bar_svg(db["daily"])
        if chart:
            db_card += (f'<div class="stat-row"><span class="label">Markets synced/day</span></div>'
                        f'<div class="chart-wrap">{chart}</div>')
    else:
        db_card += '<div class="empty">polydata.db not found</div>'
    db_card += "</div>"

    # training card
    cur = ti["current"]
    live_untracked = ti["process_running"] and not (cur and cur.get("status") == "running")
    train_dot = "ok" if (cur and cur.get("status") == "running") or live_untracked else \
                "warn" if not ti["history"] else None
    training_card = _card_open("Training", train_dot)
    if live_untracked:
        training_card += (
            '<div class="stat-row"><span class="label">Latest run</span>'
            '<span class="badge running">running</span></div>'
            '<div class="empty">training.py is running now, but this run started before '
            'live progress tracking was added - it\'ll show up here once it finishes and '
            'appears in training_history.jsonl, or on its next run.</div>'
        )
    elif cur:
        badge_class = cur.get("status", "done")
        training_card += (
            f'<div class="stat-row"><span class="label">Latest run</span>'
            f'<span class="badge {badge_class}">{cur.get("status","?")}</span></div>'
        )
        training_card += _stat("Started", cur.get("started_at", "?"))
        training_card += _stat("Train / val windows", f'{_fmt_n(cur.get("train_windows",0))} / {_fmt_n(cur.get("val_windows",0))}')
        training_card += _stat("Device", cur.get("device", "?"))
        epochs = cur.get("epochs", [])
        training_card += _stat("Epochs completed", len(epochs))
        if "best_score" in cur:
            training_card += _stat("Best score", f'{cur["best_score"]:.4f}')
        chart = _loss_curve_svg(epochs)
        if chart:
            training_card += f'<div class="chart-wrap">{chart}</div>'
    else:
        training_card += '<div class="empty">no training run recorded yet - run python training.py</div>'

    if ti["history"]:
        rows = "".join(
            f'<tr><td>{h.get("started_at","?")[:16].replace("T"," ")}</td>'
            f'<td>{_fmt_n(h.get("train_windows",0))}</td>'
            f'<td>{len(h.get("epochs",[]))}</td>'
            f'<td>{h.get("best_score", float("nan")):.4f}</td></tr>'
            for h in reversed(ti["history"][-10:])
        )
        training_card += (
            '<div class="table-wrap"><table class="hist"><thead><tr><th>Started</th><th>Train windows</th>'
            f'<th>Epochs</th><th>Best score</th></tr></thead><tbody>{rows}</tbody></table></div>'
        )
    training_card += "</div>"

    # model / checkpoint card
    ck = ti["checkpoint"]
    model_card = _card_open("Model checkpoint", "ok" if ck else "bad")
    if ck:
        model_card += _stat("Saved", ck["mtime"])
        model_card += _stat("Size", _fmt_bytes(ck["size_bytes"]))
        model_card += _stat("Input features", ck["input_size"] if ck["input_size"] is not None else "?")
        if ck["feature_columns"]:
            model_card += f'<div class="mono">{", ".join(ck["feature_columns"])}</div>'
    else:
        model_card += '<div class="empty">lstm_checkpoint.pt not found - run python training.py</div>'
    model_card += "</div>"

    # backtest card
    bt = backtest_info()
    backtest_card = _card_open("Signal Backtest", "ok" if bt else "warn")
    if bt:
        if bt.get("approximate_split"):
            backtest_card += (
                '<div class="stat-row"><span class="label">Split</span>'
                '<span class="badge warn">approximate</span></div>'
                '<div class="empty">this checkpoint predates the exact val-market-id split - '
                'retrain for a trustworthy result</div>'
            )
        backtest_card += _stat("Out-of-sample markets", _fmt_n(bt.get("n_val_markets", 0)))
        backtest_card += _stat("Signal windows", _fmt_n(bt.get("n_signal_windows", 0)))
        backtest_card += _stat("Edge threshold / fee", f'{bt.get("edge_threshold")} / {bt.get("fee")}')

        s = bt.get("strategy", {})
        if s.get("n_trades"):
            backtest_card += '<h3 class="subhead">Strategy</h3>'
            backtest_card += _stat("Trades", _fmt_n(s["n_trades"]))
            backtest_card += _stat("Win rate", f'{s["win_rate"]:.1%}')
            backtest_card += _stat("Mean pnl/trade", f'{s["mean_pnl"]:+.4f}')
            backtest_card += _stat("Total pnl", f'{s["total_pnl"]:+.4f}')
            backtest_card += _stat("Max drawdown", f'{s["max_drawdown"]:.4f}')
        else:
            backtest_card += '<div class="empty">no trades crossed the edge threshold</div>'

        tm = bt.get("time_bucketed") or {}
        if tm.get("sharpe") is not None:
            backtest_card += f'<h3 class="subhead">Risk-adjusted, per-$1-stake (over {_fmt_n(tm["n_days_span"])} days)</h3>'
            backtest_card += (
                '<div class="empty">assumes unlimited capital/liquidity to take every signal, '
                'no compounding - not a realistic portfolio return</div>'
            )
            backtest_card += _stat("Sharpe", f'{tm["sharpe"]:.2f}')
            if tm.get("sortino") is not None:
                backtest_card += _stat("Sortino", f'{tm["sortino"]:.2f}')
            if tm.get("calmar") is not None:
                backtest_card += _stat("Calmar", f'{tm["calmar"]:.2f}')
            if tm.get("profit_factor") is not None:
                backtest_card += _stat("Profit factor", f'{tm["profit_factor"]:.2f}')
            backtest_card += _stat("Annualized return", f'{tm["annualized_return"]:+.2f}')

        mc = bt.get("monte_carlo", {})
        if mc.get("bootstrap_mean_pnl_p5_p50_p95") or mc.get("prob_null_beats_actual") is not None:
            backtest_card += f'<h3 class="subhead">Monte Carlo ({_fmt_n(mc.get("n_sims", 0))} sims)</h3>'
            if mc.get("bootstrap_mean_pnl_p5_p50_p95"):
                p5, _, p95 = mc["bootstrap_mean_pnl_p5_p50_p95"]
                backtest_card += _stat("Bootstrap 90% CI", f'[{p5:+.4f}, {p95:+.4f}]')
            if mc.get("null_mean_pnl_p5_p50_p95"):
                p5, _, p95 = mc["null_mean_pnl_p5_p50_p95"]
                backtest_card += _stat("Random-side 90% CI", f'[{p5:+.4f}, {p95:+.4f}]')
            if mc.get("prob_null_beats_actual") is not None:
                backtest_card += _stat("P(random beats model)", f'{mc["prob_null_beats_actual"]:.1%}')

        sweep = bt.get("threshold_sweep") or []
        if sweep:
            def _sweep_row(r):
                if not r.get("n_trades"):
                    return f'<tr><td>{r["edge_threshold"]}</td><td>0</td><td>-</td><td>-</td></tr>'
                return (f'<tr><td>{r["edge_threshold"]}</td><td>{_fmt_n(r["n_trades"])}</td>'
                        f'<td>{r["win_rate"]:.1%}</td><td>{r["mean_pnl"]:+.4f}</td></tr>')
            backtest_card += (
                '<h3 class="subhead">Threshold sweep</h3>'
                '<div class="table-wrap"><table class="hist"><thead><tr>'
                '<th>Threshold</th><th>Trades</th><th>Win%</th><th>Mean pnl</th>'
                f'</tr></thead><tbody>{"".join(_sweep_row(r) for r in sweep)}</tbody></table></div>'
            )

        calibration = bt.get("calibration") or []
        if calibration:
            cal_rows = "".join(
                f'<tr><td>{c["bin"]}</td><td>{_fmt_n(c["n"])}</td>'
                f'<td>{c["mean_model_p"]:.3f}</td><td>{c["actual_rate"]:.3f}</td></tr>'
                for c in calibration
            )
            backtest_card += (
                '<h3 class="subhead">Calibration</h3>'
                '<div class="table-wrap"><table class="hist"><thead><tr>'
                '<th>Bin</th><th>n</th><th>Model p</th><th>Actual rate</th>'
                f'</tr></thead><tbody>{cal_rows}</tbody></table></div>'
            )
    else:
        backtest_card += '<div class="empty">no backtest results yet - run python backtest.py</div>'
    backtest_card += "</div>"

    cards = fetcher_card + db_card + training_card + model_card + backtest_card

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Polymarket-LSTM Dashboard</title>
<style>{CSS}</style>
</head>
<body>
<h1>Polymarket-LSTM Dashboard</h1>
<p class="subtitle">Snapshot generated {now.strftime("%Y-%m-%d %H:%M:%S UTC")} - rerun python dashboard.py for fresh numbers</p>
<div class="grid">{cards}</div>
</body>
</html>"""


def main():
    watch = "--watch" in sys.argv
    while True:
        html = build_html()
        with open(OUTPUT, "w", encoding="utf-8") as f:
            f.write(html)
        if not watch:
            print(f"Done -> {OUTPUT}")
            print("Open with:  open dashboard.html")
            break
        print(f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')}] updated {OUTPUT}")
        time.sleep(WATCH_INTERVAL_SECONDS)


if __name__ == "__main__":
    main()
