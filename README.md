# Flair

**Flair knows what a second-hand jacket is worth.** It spots the deals, writes the listing from the photos, and finds
the jacket you describe in one sentence. Barbour, Carhartt, Arc'teryx, Alpha Industries and a few other brands, on
160,000 listings read since October.

Everything runs on one laptop: local models only, no paid API, no photo leaves the machine.
**[Project page](https://guillaumeabt.github.io/Flair/)** (French and English).

| | |
|---|---|
| **Buy** | every 2 hours, the 50 best deals among fresh listings, inspected by a vision model, then reviewed by a human |
| **Sell** | `flair sell photos…`: brand, model, size, condition and defects read from the photos, a price from comparable listings, and the chance of selling within a day |
| **Find** | `flair find "…"`: a request in plain words ("a khaki N-3B parka with a fur hood, under €80"), answered by a tool-using agent with five listings of the last week (in test) |

## How it works

```mermaid
flowchart LR
    C["Collector<br/>(private)"] --> DB[("SQLite<br/>listings, revisits")]
    DB --> X["Text<br/>rules + OCR"]
    DB --> P["Photos<br/>SigLIP 2 vectors"]

    subgraph BUY ["Buy, every 2 hours"]
        M["Expected price<br/>LightGBM quantiles, CQR"] --> S["Deal score × sale speed<br/>shortlist of 50"]
        S --> A["Agent<br/>Qwen3-VL 8B, MLX"]
        A --> H(["Human review"])
    end
    X --> M
    P --> M

    subgraph SELL ["Sell: flair sell"]
        U(["Seller's photos"]) --> R["Qwen3-VL reads<br/>brand, size, defects"]
        R --> SE(["Listing, price,<br/>chance to sell in a day"])
    end
    DB -->|"comparables,<br/>sale curves"| SE

    subgraph FIND ["Find: flair find"]
        Q(["A request<br/>in one sentence"]) --> FA["Agent with tools<br/>search, describe, inspect"]
        FA --> F(["Five listings<br/>and their reasons"])
    end
    DB -->|"last week's listings"| FA
    P -->|"look-alike search"| FA
    S -->|"deal score"| FA
```

1. **Text** (`extract/`): brand, model, material, hood and admitted defects, read by multilingual rules from the title,
   the description and the label text (OCR).
2. **Photos** (`features/`): a frozen image encoder gives one vector per listing; light heads add the garment type, the
   hood (zero-shot) and a visible-wear score.
3. **Expected price** (`pricing/model.py`): LightGBM quantiles (10, 50, 90%), with prices drawn from visual neighbours,
   the title and the image, computed on past listings only. The 80% interval is calibrated by conformal prediction.
4. **Sale speed** (`pricing/sale.py`): a classifier of a sale within a day, and a discrete-time survival model, both
   learned from revisits of a random sample of listings.
5. **Shortlist** (`pricing/score.py`): gap to the expected price relative to the interval, crossed with the sale speed.
6. **Agent** (`agent/`): a LangGraph graph has the vision model answer factual questions only (brand on the label,
   sleeves, defects); the verdict and the price explanation are computed in code, so they stay checkable.
7. **Human review** (`app/review.py`): every decision is kept, to measure the agent against what I judge a deal.

## Models and tools

| Role | Model or library |
|---|---|
| Image vectors, zero-shot | [SigLIP 2](https://huggingface.co/google/siglip2-base-patch16-224) (`google/siglip2-base-patch16-224`), frozen |
| Vision agent, seller side, find | [Qwen3-VL 8B Instruct](https://huggingface.co/mlx-community/Qwen3-VL-8B-Instruct-4bit), 4-bit, on [MLX](https://github.com/ml-explore/mlx) via [mlx-vlm](https://github.com/Blaizzy/mlx-vlm); [Ollama](https://ollama.com) as the agent's fallback |
| JSON answers | [llguidance](https://github.com/guidance-ai/llguidance): generation constrained by the schema |
| Price and sale speed | [LightGBM](https://lightgbm.readthedocs.io), [scikit-learn](https://scikit-learn.org), runs tracked in [MLflow](https://mlflow.org) |
| Agent graph | [LangGraph](https://langchain-ai.github.io/langgraph/), SQLite checkpoints |
| OCR | Apple Vision, via [ocrmac](https://github.com/straussmaximilian/ocrmac) |
| Pages | [FastAPI](https://fastapi.tiangolo.com) |

## Results

Measured on listings never used for tuning, with a temporal split, and my own reviews as ground truth.
`flair eval figures` recomputes every one of them, as published on the project page (figures up to 7 December 2026).

| | |
|---|---|
| Expected asking price | median error **25%** on the test set (49% for a global median); 42% of listings within ±20% |
| Calibrated interval | holds the price **80%** of the time, as intended |
| Sale within a day | **30%** of all tracked jackets; 59% of those cheaper than usual; 66% of the shortlist; **73%** of the agent's deals |
| Agent, blind review | **34 of its 37** "deals" confirmed (50 fresh listings, agent opinion hidden); earlier, larger reviews: 75 to 81% |
| Speed | **7.8 min** for 100 listings with MLX, against 133 with Ollama |
| Sell | brand read right 92% of the time, condition 74% on worn jackets, about 5 s per listing |
| Find, first test | P@5 **83%** for hand-written filters, 47% for the agent, which answered too little but found 25 right listings the filters missed; a second test, on 40 new requests, is under way |

## Three decisions, measured

- **The model observes, the code decides.** Picking the condition itself, the vision model said "good" 87 times in
  100 and was right on 22% of worn jackets. It now only lists defects, and the code works out the condition: 74%.
- **Photos alone can't price a jacket.** From photos alone, comparable listings err by 47%, and the full price model
  does no better; with the seller's text, the error drops to 25%.
- **Same verdicts, seventeen times faster.** Qwen3-VL on the Mac's GPU with MLX instead of Ollama: 7.8 minutes for a
  hundred listings instead of 133, so the shortlist is checked every two hours.

## Limits

- These are **asking prices**: what a jacket finally sells for is never visible.
- Sale speed comes from sampled revisits; a listing that disappears is not counted as sold.
- The human stays in the loop: the tool suggests, it never buys.

## Data and source etiquette

- No seller identifier or profile is collected or stored.
- Collection is sequential, at a reasonable pace with random delays and no logged-in account; if the source blocks,
  it slows down and then stops, it never works around protections.
- The core only depends on the `Source` interface (`ingest/source.py`). **The collector is not in this repository**:
  the code can be read and the tests pass without it, but the full pipeline needs a database of listings.

## Installation

Built for macOS on Apple Silicon. Needs [uv](https://docs.astral.sh/uv/) and `libomp` for LightGBM
(`brew install libomp`).

```bash
uv sync --all-extras   # torch (SigLIP), MLX and Apple OCR, MLflow
uv run pytest
```

A plain `uv sync` is enough to read the code and run the tests, as the CI does on Linux (`ruff check`,
`ruff format --check`, tests).

One pass, each stage in its own process (torch and LightGBM cannot share one):

```bash
uv run flair run       # embed → features → score → agent
uv run flair review    # review page: http://127.0.0.1:8766
uv run flair find "une parka N-3B kaki avec capuche fourrure, moins de 80 €"
```

`uv run flair --help` lists every command.

**On Linux**, the adaptation is small: the Apple-only parts are optional extras. The inspection agent already has
an Ollama engine (`flair agent --engine ollama`), which the seller side and find would call the same way; the OCR
would go through Tesseract or PaddleOCR; launchd becomes cron or a systemd timer. torch, LightGBM and the rest run
as they are.

## Layout

```
src/flair/
  ingest/      source interface, SQLite store, collector loop
  extract/     rules, lexicon, OCR, weak labels
  features/    image encoder, vision heads, feature table
  pricing/     price model, sale speed, scoring, shortlist
  agent/       inspection agent, seller side, find agent
  app/         review, annotation and judging pages
  evaluation/  evaluation sets, metrics, published figures
tests/         unit tests, no model and no network
```
