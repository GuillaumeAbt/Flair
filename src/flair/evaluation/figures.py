"""Every figure published on the project page and in the README, recomputed from the data and set beside its
published value.

A figure comes from one of three places: a query on the collector and agent databases, the last MLflow run of a
training command, or a saved evaluation run rescored without calling the model again. Nothing here trains a model or
calls one, so the whole table takes seconds. A published value that no longer matches is marked `≠`: either the page
or the method needs a look.

Sold within a day is read the same way for every group: the state seen at the 24 h revisit (sold or reserved,
against still online; gone without a sale signal is ignored), from the random tracking sample or from the revisits
of the shortlisted listings.

    uv run flair eval figures
"""

import argparse
import json
import sqlite3
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from flair.config import Paths
from flair.evaluation import sell_eval
from flair.pricing import targets

PRICE_EXPERIMENT, SALE_EXPERIMENT = "price_v1", "sale_v1"  # flair.pricing.train / flair.pricing.sale
BLIND_REVIEW_DAY = "2026-11-13"  # the review of the shortlist the agent was not tuned on, its opinion hidden
SELL_RUN, SELL_RUN_V1 = "sell_v2.jsonl", "sell_v1.jsonl"  # the condition set in code, and chosen by the model
# The figures drawn from the live collection stop at this date, so that they do not move as it goes on.
UNTIL = "2026-12-07"
FIND_SET = "find_v1.jsonl"  # the first blind test of `flair find`, judged on 2026-12-04
MLX = "mlx-community/Qwen3-VL-8B-Instruct-4bit"
OLLAMA = "qwen3-vl:8b-instruct"


@dataclass(frozen=True)
class Figure:
    what: str
    published: str  # as written on the page
    value: str  # recomputed, formatted the same way
    source: str  # the command or data it comes from

    @property
    def matches(self) -> bool:
        return self.value == self.published


def pct(x: float) -> str:
    return f"{x:.0%}"


def ratio(hits: Iterable[bool]) -> str:
    hits = list(hits)
    return f"{sum(hits)}/{len(hits)}"


def share(hits: Iterable[bool]) -> str:
    hits = list(hits)
    return pct(sum(hits) / len(hits)) if hits else "-"


def last_run_metrics(mlflow_db: Path, experiment: str, run: str = "test") -> dict[str, float]:
    """Metrics of the latest run named `run` in `experiment`, read straight from MLflow's SQLite store."""
    conn = sqlite3.connect(f"file:{mlflow_db}?mode=ro", uri=True)
    row = conn.execute(
        "SELECT r.run_uuid FROM runs r JOIN experiments e USING (experiment_id) "
        "WHERE e.name = ? AND r.name = ? AND r.lifecycle_stage = 'active' ORDER BY r.start_time DESC LIMIT 1",
        (experiment, run),
    ).fetchone()
    if row is None:
        return {}
    return dict(conn.execute("SELECT key, value FROM latest_metrics WHERE run_uuid = ?", row))


def price(paths: Paths) -> list[Figure]:
    m = last_run_metrics(Path(paths.mlflow_uri.removeprefix("sqlite:///")), PRICE_EXPERIMENT)
    src = "flair price --test (last MLflow run)"
    if not m:
        return [Figure("price model", "25%", "no run", src)]
    return [
        Figure("price: median error, test set", "25%", pct(m["test/median_ape"]), src),
        Figure("price: median error of one global median", "49%", pct(m["test/global_median/median_ape"]), src),
        Figure("price: listings within 20%", "42%", pct(m["test/within_20"]), src),
        Figure("price: calibrated range holds the price", "80%", pct(m["test/coverage_cqr"]), src),
    ]


def sale(paths: Paths) -> list[Figure]:
    m = last_run_metrics(Path(paths.mlflow_uri.removeprefix("sqlite:///")), SALE_EXPERIMENT)
    src = "flair sale --test (last MLflow run)"
    if not m:
        return [Figure("sale-speed model", "0.75", "no run", src)]
    return [
        Figure("sale speed: AUC within a day, validation", "0.75", f"{m['valid/1d/auc/model']:.2f}", src),
        Figure("sale speed: AUC of the relative price alone", "0.71", f"{m['valid/1d/auc/rel_price']:.2f}", src),
    ]


def until() -> float:
    return datetime.fromisoformat(UNTIL).timestamp()


def verdicts(agent: sqlite3.Connection) -> dict[int, str]:
    """Latest verdict of each listing the agent inspected before UNTIL: every shortlisted listing since the agent
    runs."""
    return {
        lid: json.loads(v)["verdict"]
        for lid, v in agent.execute(
            "SELECT listing_id, verdict FROM verdicts WHERE error IS NULL AND created_at < ? ORDER BY created_at",
            (until(),),
        )
    }


def sales(db: sqlite3.Connection, agent: sqlite3.Connection) -> list[Figure]:
    """Share of jackets sold within a day, from the 24 h revisits: all tracked jackets, the cheaper than
    usual, the shortlist and the agent's deals. Counted until `UNTIL`, so that the published figures stay fixed."""
    tracked = targets.sold_within(db, 24, until=until())
    every = targets.sold_within(db, 24, ("liquidity_checks", "watch_checks"), until=until())
    cheap = {
        lid
        for (lid,) in agent.execute(
            "SELECT listing_id FROM candidates WHERE deal_score >= 1 AND scored_at < ?", (until(),)
        )
    }
    seen = verdicts(agent)
    src = f"listings revisited at 24 h (collector), until {UNTIL}"

    def group(ids: Iterable[int], pool: dict[int, bool]) -> list[bool]:
        return [pool[i] for i in ids if i in pool]

    rows = [
        ("sold within a day: all tracked jackets", "30%", list(tracked.values())),
        ("sold within a day: cheaper than usual (score ≥ 1)", "59%", group(cheap, tracked)),
        ("sold within a day: the shortlist", "66%", group(seen, every)),
        ("sold within a day: the agent's deals", "73%", group([i for i, v in seen.items() if v == "affaire"], every)),
    ]
    figures = [Figure(f"{what} (n={len(hits)})", pub, share(hits), src) for what, pub, hits in rows]
    return figures + [Figure("shortlist: listings revisited at 24 h", "1108", f"{len(group(seen, every))}", src)]


def reviews(agent: sqlite3.Connection) -> list[Figure]:
    rows = agent.execute(
        "SELECT decision, date(created_at, 'unixepoch') FROM reviews WHERE json_extract(agent, '$.verdict') = 'affaire'"
    ).fetchall()
    blind = [d == "valid" for d, day in rows if day == BLIND_REVIEW_DAY]
    return [
        Figure(f"agent's deals confirmed, blind review of {BLIND_REVIEW_DAY}", "34/37", ratio(blind), "reviews table")
    ]


def speed(agent: sqlite3.Connection) -> list[Figure]:
    def minutes_per_hundred(model: str) -> float:
        (mean,) = agent.execute(
            # Verdicts given from the text alone (imitation, avowed defect) take no time and look at no photo.
            "SELECT avg(seconds) FROM verdicts WHERE model = ? AND error IS NULL AND created_at < ? "
            "AND coalesce(json_extract(verdict, '$.photos_seen'), 1) = 1",
            (model, until()),
        ).fetchone()
        return (mean or float("nan")) * 100 / 60

    src = f"verdicts table, seconds per listing (flair agent), until {UNTIL}"
    return [
        Figure("minutes for 100 listings, MLX", "7.8", f"{minutes_per_hundred(MLX):.1f}", src),
        Figure("minutes for 100 listings, Ollama", "133", f"{minutes_per_hundred(OLLAMA):.0f}", src),
    ]


def speed_matrix(paths: Paths) -> list[Figure]:
    path = paths.eval / "speed_matrix.json"
    src = "flair eval speed"
    if not path.exists():
        return [Figure("sale-speed matrix", "15,901", "no run", src)]
    m = json.loads(path.read_text())
    src = f"{src} ({path.name})"
    day = {r["label"]: r["sold"]["1d"] for r in m["rows"]}
    return [
        Figure("listings behind the sale-speed matrix", "15,901", f"{m['listings']:,}", src),
        Figure("sold within a day, asking 30% or more below", "55%", pct(day["30% or more below"]), src),
        Figure("sold within a day, asking the usual price", "31%", pct(day["within 10%"]), src),
    ]


def seller(paths: Paths) -> list[Figure]:
    """The seller-side figures, recomputed from the saved `flair eval sell` runs, without calling the model."""
    figures = []
    run = paths.eval / SELL_RUN
    if run.exists():
        rows = [json.loads(line) for line in run.read_text().splitlines()]
        hits, errors = sell_eval.shares(rows), sell_eval.price_errors(rows)
        src = f"flair eval sell --n 100 --seed 1 --until 2026-11-20T17:00 ({run.name}, rescored)"
        figures += [
            Figure("sell: brand read as declared", "92%", share(hits["brand right"]), src),
            Figure("sell: seconds to fill in a listing", "5", f"{np.mean([r['seconds'] for r in rows]):.0f}", src),
            Figure("sell: size right", "52%", share(hits["size right"]), src),
            Figure("sell: condition right, worn jackets", "74%", share(hits["condition right (not new)"]), src),
            Figure("sell: price error, comparables", "47%", pct(np.median(errors["price from the photos"])), src),
            Figure("sell: price error, brand median", "45%", pct(np.median(errors["brand median alone"])), src),
        ]
    first = paths.eval / SELL_RUN_V1
    if first.exists():
        rows = [json.loads(line) for line in first.read_text().splitlines()]
        worn = [r for r in rows if r["sheet"] and r["condition"] in sell_eval.CONDITIONS[:3]]
        src = f"flair eval sell, first version ({first.name})"
        figures += [
            Figure(
                "sell v1: condition chosen by the model, right on worn jackets",
                "22%",
                share(r["sheet"]["condition"] == r["condition"] for r in worn),
                src,
            ),
            Figure(
                "sell v1: condition “good” out of 100",
                "87",
                str(sum(bool(r["sheet"]) and r["sheet"]["condition"] == "Bon état" for r in rows)),
                src,
            ),
        ]
    return figures


def find(paths: Paths, k: int = 5) -> list[Figure]:
    """The first blind test of `flair find`: both systems' saved answers to the frozen requests, and the verdicts."""
    from flair.app.judge import judged
    from flair.evaluation.find_eval import load

    base = paths.eval / FIND_SET
    src = f"flair eval find --set data/eval/{FIND_SET} --score"
    runs = {s: base.with_suffix(f".{s}.jsonl") for s in ("filters", "agent")}
    if not all(r.exists() for r in runs.values()) or not base.with_suffix(".judged.jsonl").exists():
        return [Figure("find: first blind test", "47%", "no run", src)]
    verdicts = judged(base.with_suffix(".judged.jsonl"))
    top = {s: {(row["id"], x["listing_id"]) for row in load(r) for x in row["results"][:k]} for s, r in runs.items()}
    n = len(load(base))
    right = {s: [verdicts[g] for g in given if g in verdicts] for s, given in top.items()}
    alone = sum(1 for g in top["agent"] - top["filters"] if verdicts.get(g))
    return [
        Figure("find: requests in the first test", "20", f"{n}", src),
        Figure("find: listings judged blind", "120", f"{len(verdicts)}", src),
        Figure(f"find: P@{k}, filters set by hand", "83%", pct(sum(right["filters"]) / (k * n)), src),
        Figure(f"find: P@{k}, agent", "47%", pct(sum(right["agent"]) / (k * n)), src),
        Figure("find: agent's answers judged right", "92%", share(right["agent"]), src),
        Figure("find: right answers only the agent found", "25", f"{alone}", src),
    ]


def scale(db: sqlite3.Connection) -> list[Figure]:
    (n,) = db.execute(
        "SELECT count(*) FROM listings WHERE source = 'vinted' AND first_seen_at < ?", (until(),)
    ).fetchone()
    return [Figure("listings read, rounded down to 10,000", "160,000", f"{n // 10_000 * 10_000:,}", "listings table")]


def collect(paths: Paths, agent_db: Path) -> list[Figure]:
    """Every published figure, section by section, recomputed from the databases and the saved runs."""
    db = sqlite3.connect(f"file:{paths.db}?mode=ro", uri=True)
    agent = sqlite3.connect(f"file:{agent_db}?mode=ro", uri=True)
    sections: list[Callable[[], list[Figure]]] = [
        lambda: price(paths),
        lambda: sale(paths),
        lambda: scale(db),
        lambda: sales(db, agent),
        lambda: reviews(agent),
        lambda: speed(agent),
        lambda: speed_matrix(paths),
        lambda: seller(paths),
        lambda: find(paths),
    ]
    return [f for section in sections for f in section()]


def table_text(figures: list[Figure]) -> str:
    width = max(len(f.what) for f in figures)
    lines = [f"{'figure':<{width}}  {'page':>9}  {'now':>9}     source"]
    for f in figures:
        mark = "=" if f.matches else "≠"
        lines.append(f"{f.what:<{width}}  {f.published:>9}  {f.value:>9}  {mark}  {f.source}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Recompute every figure of the project page from the data.")
    ap.add_argument("--db", type=Path, default=Paths.default().db)
    ap.add_argument("--agent-db", type=Path, default=None, help="default: next to --db")
    args = ap.parse_args(argv)
    paths = Paths(args.db)
    figures = collect(paths, args.agent_db or paths.agent_db)
    print(table_text(figures))
    stale = sum(not f.matches for f in figures)
    print(f"\n{len(figures)} figures, {stale} no longer match the page")
    return 0
