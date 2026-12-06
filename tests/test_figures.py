import json
import sqlite3

from flair import decisions
from flair.evaluation.figures import BLIND_REVIEW_DAY, Figure, last_run_metrics, reviews, sales, table_text
from flair.ingest import store
from flair.pricing import targets

DAY = 86400


def check(conn, table, lid, state, due=0, checked=DAY):
    conn.execute(
        f"INSERT INTO {table} (source, listing_id, horizon_h, due_at, checked_at, state) VALUES ('vinted', ?, 24, ?, ?, ?)",
        (lid, due, checked, state),
    )


def candidate(agent, lid, deal_score):
    agent.execute(
        "INSERT INTO candidates (listing_id, scored_at, first_seen_at, title, price, p50, low, deal_score, sale_rank, "
        "priority, shortlisted, neighbours) VALUES (?, 0, 0, 't', 50, 100, 70, ?, 0.5, 1, 0, '[]')",
        (lid, deal_score),
    )


def verdict(agent, lid, v):
    agent.execute(
        "INSERT INTO verdicts (listing_id, model, created_at, verdict) VALUES (?, 'm', 0, ?)",
        (lid, json.dumps({"verdict": v})),
    )


def test_sold_within_a_day_by_stage_reads_both_revisit_tables(tmp_path):
    db = store.connect(tmp_path / "v.sqlite")
    check(db, "liquidity_checks", 1, "sold")  # tracked at random, cheaper than usual
    check(db, "liquidity_checks", 2, "active")
    check(db, "liquidity_checks", 3, "gone")  # gone without a sale signal: ignored
    check(db, "watch_checks", 10, "sold")  # shortlisted, agent says deal
    check(db, "watch_checks", 11, "reserved")
    check(db, "watch_checks", 12, "active")
    check(db, "liquidity_checks", 99, "active", due=3 * DAY, checked=3 * DAY)  # sets the snapshot, not yet mature
    db.commit()
    agent = decisions.connect(tmp_path / "a.sqlite")
    candidate(agent, 1, 1.5)
    candidate(agent, 2, 0.4)
    for lid, v in ((10, "affaire"), (11, "douteuse"), (12, "affaire")):
        verdict(agent, lid, v)
    agent.commit()
    got = {f.what.split(":")[1].split(" (n=")[0].strip(): f.value for f in sales(db, agent)}
    assert got == {
        "all tracked jackets": "50%",
        "cheaper than usual (score ≥ 1)": "100%",
        "the shortlist": "67%",
        "the agent's deals": "50%",
        "listings revisited at 24 h": "3",
    }


def test_sold_within_stops_at_until(tmp_path):
    db = store.connect(tmp_path / "v.sqlite")
    check(db, "liquidity_checks", 1, "sold", due=0, checked=DAY / 4)
    check(db, "liquidity_checks", 2, "active", due=DAY)  # due after the cut: left out
    check(db, "liquidity_checks", 3, "sold", due=0, checked=DAY)  # due before the cut, visited after: left out
    check(db, "liquidity_checks", 99, "active", due=5 * DAY, checked=5 * DAY)  # sets the snapshot
    db.commit()
    assert targets.sold_within(db, 24) == {1: True, 2: False, 3: True}
    assert targets.sold_within(db, 24, until=DAY / 2) == {1: True}


def test_blind_review_counts_the_agent_deals_of_that_day(tmp_path):
    agent = decisions.connect(tmp_path / "a.sqlite")
    day = int(sqlite3.connect(":memory:").execute("SELECT unixepoch(?)", (BLIND_REVIEW_DAY,)).fetchone()[0])
    rows = [
        (1, day, "valid", "affaire"),
        (2, day, "reject", "affaire"),
        (3, day, "valid", "douteuse"),
        (4, 0, "valid", "affaire"),
    ]
    for lid, t, decision, v in rows:
        agent.execute(
            "INSERT INTO reviews (listing_id, created_at, decision, agent) VALUES (?, ?, ?, ?)",
            (lid, t, decision, json.dumps({"verdict": v})),
        )
    assert reviews(agent)[0].value == "1/2"


def test_last_run_metrics_takes_the_latest_run_of_that_name(tmp_path):
    path = tmp_path / "mlflow.db"
    conn = sqlite3.connect(path)
    conn.executescript(
        """CREATE TABLE experiments (experiment_id INTEGER, name TEXT);
           CREATE TABLE runs (run_uuid TEXT, experiment_id INTEGER, name TEXT, start_time INTEGER, lifecycle_stage TEXT);
           CREATE TABLE latest_metrics (run_uuid TEXT, key TEXT, value REAL);
           INSERT INTO experiments VALUES (1, 'price_v1'), (2, 'other');
           INSERT INTO runs VALUES ('old', 1, 'test', 1, 'active'), ('new', 1, 'test', 2, 'active'),
                                   ('gone', 1, 'test', 3, 'deleted'), ('valid', 1, 'validation', 4, 'active'),
                                   ('else', 2, 'test', 5, 'active');
           INSERT INTO latest_metrics VALUES ('old', 'm', 1), ('new', 'm', 2), ('gone', 'm', 3), ('valid', 'm', 4),
                                             ('else', 'm', 5);"""
    )
    conn.commit()
    assert last_run_metrics(path, "price_v1") == {"m": 2}
    assert last_run_metrics(path, "missing") == {}


def test_table_marks_figures_that_no_longer_match():
    text = table_text([Figure("a", "25%", "25%", "x"), Figure("b", "52%", "66%", "y")])
    assert "=  x" in text and "≠  y" in text
