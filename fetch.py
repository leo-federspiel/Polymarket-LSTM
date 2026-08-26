# Continuously checks price histories on Polymarket for training

import json
import time
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import requests

gamma = "https://gamma-api.polymarket.com"
db_path = Path(__file__).parent / "polydata.db"

SYNC_INTERVAL_SECONDS = 3600  # matches the hourly price fidelity used below


def init_db():
    conn = sqlite3.connect(db_path, timeout=30)
    # WAL lets data_prep.py / predict.py read concurrently while this
    # process writes, instead of hitting "database is locked" on every
    # commit - persists in the db file, so this only matters once
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS markets (
            id TEXT PRIMARY KEY,
            question TEXT,
            end_date TEXT,
            start_date TEXT,
            resolved INTEGER DEFAULT 0,
            updated_at TEXT
        )
    """)
    # migrate DBs created before start_date was tracked
    cols = {row[1] for row in conn.execute("PRAGMA table_info(markets)")}
    if "start_date" not in cols:
        conn.execute("ALTER TABLE markets ADD COLUMN start_date TEXT")
    # One row per outcome, not per market, so markets with more than two
    # outcomes (or "NO"/"YES"-less categorical markets) are represented correctly.
    conn.execute("""
        CREATE TABLE IF NOT EXISTS outcomes (
            token_id TEXT PRIMARY KEY,
            market_id TEXT NOT NULL REFERENCES markets(id),
            outcome_label TEXT,
            is_winner INTEGER
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS prices (
            token_id TEXT,
            timestamp INTEGER,
            price REAL,
            PRIMARY KEY (token_id, timestamp)
        )
    """)
    conn.commit()
    return conn


def fetch(link, params=None, retries=5):
    for attempt in range(retries):
        try:
            response = requests.get(link, params=params, timeout=10)
            if response.status_code == 429:
                time.sleep(2 ** attempt)
                continue
            response.raise_for_status()
            return response.json()
        except requests.HTTPError as e:
            status = e.response.status_code if e.response is not None else None
            if status is not None and 400 <= status < 500:
                raise  # client error (bad request, not found, ...) - retrying won't help
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    return None


def sync_markets(conn):
    offset = 0
    new_markets = 0
    new_outcomes = 0
    while True:
        try:
            data = fetch(f"{gamma}/markets", params={
                "limit": 100,
                "offset": offset,
                "order": "id",
                "ascending": "false"
            })
        except requests.HTTPError as e:
            if e.response is not None and e.response.status_code == 422:
                break  # hit the API's max offset depth - nothing more to walk this cycle
            raise
        if not data:
            break

        page_new_markets = 0
        page_new_outcomes = 0
        for m in data:
            token_ids = json.loads(m.get("clobTokenIds") or "[]")
            outcome_labels = json.loads(m.get("outcomes") or "[]")
            if not token_ids:
                continue

            cur = conn.execute("""
                INSERT OR IGNORE INTO markets (id, question, end_date, start_date, updated_at)
                VALUES (?, ?, ?, ?, ?)
            """, (
                m["id"],
                m.get("question", ""),
                m.get("endDate", ""),
                m.get("startDate", ""),
                datetime.now(timezone.utc).isoformat()
            ))
            page_new_markets += cur.rowcount
            if cur.rowcount == 0:
                # already tracking this market from before start_date was added -
                # backfill it now that we've seen this market again
                conn.execute(
                    "UPDATE markets SET start_date = ? WHERE id = ? AND (start_date IS NULL OR start_date = '')",
                    (m.get("startDate", ""), m["id"])
                )

            for i, token_id in enumerate(token_ids):
                label = outcome_labels[i] if i < len(outcome_labels) else str(i)
                cur = conn.execute("""
                    INSERT OR IGNORE INTO outcomes (token_id, market_id, outcome_label)
                    VALUES (?, ?, ?)
                """, (token_id, m["id"], label))
                page_new_outcomes += cur.rowcount

        new_markets += page_new_markets
        new_outcomes += page_new_outcomes
        conn.commit()

        if len(data) < 100:
            break
        # markets are walked newest-first (order=id, descending, and ids are
        # assigned sequentially) - once a full page has nothing new, every
        # older page has already been synced too, so there's no need to
        # re-walk the entire catalog every cycle
        if offset > 0 and page_new_markets == 0 and page_new_outcomes == 0:
            break
        offset += 100
        time.sleep(0.5)
    print(f"[{datetime.now(timezone.utc)}] Synced markets: {new_markets} new markets, {new_outcomes} new outcomes")


def sync_prices(conn):
    outcomes = conn.execute("""
        SELECT o.token_id FROM outcomes o
        JOIN markets m ON m.id = o.market_id
        WHERE m.resolved = 0
    """).fetchall()

    for (token_id,) in outcomes:
        # find latest timestamp we already have
        row = conn.execute(
            "SELECT MAX(timestamp) FROM prices WHERE token_id = ?",
            (token_id,)
        ).fetchone()
        latest_ts = row[0] or 0

        data = fetch(
            "https://clob.polymarket.com/prices-history",
            params={
                "market": token_id,
                "interval": "all",
                "fidelity": 60,  # hourly
                "startTs": latest_ts  # only new data
            }
        )

        history = data.get("history", []) if data else []
        new_points = [
            (token_id, h["t"], h["p"])
            for h in history
            if h["t"] > latest_ts  # deduplicate at insertion too
        ]

        if new_points:
            conn.executemany(
                "INSERT OR IGNORE INTO prices (token_id, timestamp, price) VALUES (?, ?, ?)",
                new_points
            )
            conn.commit()

        time.sleep(0.3)  # pace requests

    print(f"[{datetime.now(timezone.utc)}] Price sync complete ({len(outcomes)} outcomes)")


def mark_resolved(conn):
    # check only markets we're actually tracking, still think are open, and
    # whose end date has passed - a market can't close before its end date,
    # so there's no point re-checking far-future markets every cycle
    now = datetime.now(timezone.utc).isoformat()
    unresolved_ids = [
        row[0] for row in conn.execute(
            "SELECT id FROM markets WHERE resolved = 0 AND end_date <= ?",
            (now,)
        ).fetchall()
    ]

    newly_resolved = 0
    for market_id in unresolved_ids:
        m = fetch(f"{gamma}/markets/{market_id}")
        if not m or not m.get("closed"):
            continue

        token_ids = json.loads(m.get("clobTokenIds") or "[]")
        outcome_prices = json.loads(m.get("outcomePrices") or "[]")

        conn.execute("UPDATE markets SET resolved = 1 WHERE id = ?", (market_id,))
        # each outcome settles to its own price (~1.0 for the winner,
        # ~0.0 otherwise) - works for binary AND multi-outcome markets
        for i, token_id in enumerate(token_ids):
            if i < len(outcome_prices):
                is_winner = float(outcome_prices[i]) > 0.5
                conn.execute(
                    "UPDATE outcomes SET is_winner = ? WHERE token_id = ?",
                    (int(is_winner), token_id)
                )
        newly_resolved += 1
        conn.commit()
        time.sleep(0.1)

    print(f"[{datetime.now(timezone.utc)}] Marked {newly_resolved}/{len(unresolved_ids)} checked markets resolved")


def run():
    conn = init_db()
    print(f"Using database at {db_path}")

    while True:
        cycle_start = time.monotonic()

        # each step runs independently so a failure in one (e.g. sync_prices
        # hitting a bad token) doesn't skip the others for this cycle.
        # sync_prices runs before mark_resolved so a market that resolves
        # mid-cycle still gets its final pre-resolution prices fetched
        # (sync_prices only pulls tokens still marked unresolved)
        for step in (sync_markets, sync_prices, mark_resolved):
            try:
                step(conn)
            except Exception as e:
                print(f"[{datetime.now(timezone.utc)}] Error in {step.__name__}: {e}")

        elapsed = time.monotonic() - cycle_start
        sleep_for = max(0, SYNC_INTERVAL_SECONDS - elapsed)
        print(f"Cycle took {elapsed:.0f}s, sleeping {sleep_for:.0f}s...")
        time.sleep(sleep_for)


if __name__ == "__main__":
    run()
