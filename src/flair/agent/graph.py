"""The LangGraph graph: inspect → human review (interrupt) → record, one thread per listing, saved in SQLite."""

import sqlite3
import time
from pathlib import Path
from typing import Any, NotRequired, TypedDict

from flair import decisions
from flair.agent import llm
from flair.agent.checks import Found
from flair.agent.decide import without_photos
from flair.agent.llm import ENGINE, MODEL
from flair.config import DB_NAME, Paths


class State(TypedDict):
    listing_id: int
    listing: dict[str, Any]
    photos: list[str]  # absolute paths
    verdict: NotRequired[dict[str, Any] | None]
    review: NotRequired[dict[str, Any]]


def load_pricer(agent_db: Path):
    """Price model of the last scoring pass (`config.Paths.pricer`, next to the databases), if it exists."""
    import pickle

    path = Paths(agent_db.parent / DB_NAME).pricer
    return pickle.loads(path.read_bytes()) if path.exists() else None


def build(agent_db: Path, model: str = MODEL, loop: bool = False, pricer: Any = None, engine: str = ENGINE):
    """`pricer`: the pass's price model; if given, the price agent re-checks the candidates still marked "deal".
    `engine`: inspection engine (text calls stay on Ollama)."""
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import interrupt

    from flair.agent.mlx_vision import MODEL as mlx_model

    run = llm.ask
    if loop:
        from flair.agent.loop import investigate as run

    def inspect(state: State) -> dict[str, Any]:
        """Graph node: the agent's verdict on one listing (admitted defects read beforehand, photos, and for a deal
        the price checked again in code), saved with its timing. On any error the verdict is None: human review stays
        possible."""
        conn = decisions.connect(agent_db)
        t0 = time.monotonic()
        try:
            read = state["listing"].get("avowed")  # picked out in advance by inspect_shortlist (Ollama cache)
            extra = {"read": [Found(**d) for d in read]} if read is not None and run is llm.ask else {}
            quick = without_photos(state["listing"], extra["read"]) if extra else None
            if run is llm.ask:
                extra["engine"] = engine
            v = quick or run(state["listing"], [Path(p) for p in state["photos"]], model, **extra)
            if pricer is not None and v["verdict"] == "affaire" and state["listing_id"] in pricer.rows:
                from flair.agent.price_check import check as check_price

                v["price_check"] = check_price(state["listing"], pricer)  # rule and explanation, in code
                if not v["price_check"]["still_deal"]:  # the price gap is explained: not a deal
                    v["verdict"] = "a_ecarter"
            used = mlx_model if (v.get("timing") or {}).get("engine") == "mlx" else model
            decisions.save_verdict(conn, state["listing_id"], used, v, time.monotonic() - t0)
            return {"verdict": v}
        except Exception as e:  # the thread continues: human review stays possible without an agent opinion
            decisions.save_verdict(conn, state["listing_id"], model, None, time.monotonic() - t0, repr(e)[:300])
            return {"verdict": None}

    def review(state: State) -> dict[str, Any]:
        return {"review": interrupt({"listing_id": state["listing_id"], "verdict": state.get("verdict")})}

    def record(state: State) -> dict[str, Any]:
        r = state.get("review") or {}
        decisions.save_review(
            decisions.connect(agent_db), state["listing_id"], r["decision"], r.get("reason"), r.get("note")
        )
        return {}

    g = StateGraph(State)
    g.add_node("inspect", inspect)
    g.add_node("review", review)
    g.add_node("record", record)
    g.add_edge(START, "inspect")
    g.add_edge("inspect", "review")
    g.add_edge("review", "record")
    g.add_edge("record", END)
    from langgraph.checkpoint.sqlite import SqliteSaver

    db = sqlite3.connect(agent_db.with_name(agent_db.stem + "_checkpoints.sqlite"), check_same_thread=False)
    return g.compile(checkpointer=SqliteSaver(db))


def thread(listing_id: int) -> dict[str, Any]:
    return {"configurable": {"thread_id": str(listing_id)}}


def resume_with_review(
    agent_db: Path, listing_id: int, decision: str, reason: str | None = None, note: str | None = None
) -> None:
    """Human review: resumes the agent's thread if it is waiting, otherwise records directly."""
    from langgraph.types import Command

    graph = build(agent_db)
    if graph.get_state(thread(listing_id)).next == ("review",):
        graph.invoke(Command(resume={"decision": decision, "reason": reason, "note": note}), thread(listing_id))
    else:
        decisions.save_review(decisions.connect(agent_db), listing_id, decision, reason, note)
