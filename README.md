# Flair

Deal detector for second-hand jackets (Barbour, Carhartt, Arc'teryx, Alpha Industries…). Every day, among thousands
of fresh listings, it finds those whose asking price is well below the expected price, has a local vision model
inspect them, and hands them to a human for review.

Everything runs locally on an Apple Silicon Mac: no paid LLM, no photo leaves the machine.

## How it works

```
listings ──► extraction ──► photos ──► expected price ──► score ──► agent ──► human review
            (rules + OCR)  (SigLIP)   (LightGBM)          (shortlist (Qwen3-VL    (web page)
                                                           of 50)     via MLX)
```

1. **Extraction** (`extract/rules.py`, `extract/ocr.py`): brand, model, material, hood and avowed defects, read by
   multilingual rules from the title, the description and the label text (Apple Vision OCR).
2. **Photos** (`features/embed.py`, `features/vision.py`): a frozen image encoder (SigLIP 2) gives one vector per
   listing. Light heads derive the garment type, the hood and a visible-wear score from it.
3. **Expected price** (`pricing/model.py`): LightGBM quantiles, with three prices drawn from other listings (visual
   neighbours, title, image) computed on the past only. Intervals are calibrated (CQR); runs are tracked in MLflow.
4. **Sale speed** (`pricing/sale.py`): probability that a jacket sells within one or two days, given its relative
   price.
5. **Score and shortlist** (`pricing/score.py`): gap to the expected price relative to the uncertainty, crossed with
   the sale speed; 50 listings per pass.
6. **Agent** (`agent/graph.py`, `agent/decide.py`, `agent/price_check.py`): a LangGraph graph has Qwen3-VL 8B (MLX)
   inspect the photos and description. The model only answers factual questions (brand read on the label, sleeves,
   defects); the verdict and the price explanation are computed in code, so they stay checkable.
7. **Human review** (`app/review.py`): a review page with photos, neighbours and the agent's opinion. Every decision is
   kept, to measure the agent against what I actually judge to be a deal.

## Some results

- **Expected asking price**: median error of 25% on the test set (49% for the global median), 42% of listings within
  ±20%. An asking price is hard to predict exactly (same jacket, different sellers), hence quantiles rather than a
  point price.
- **The market agrees with the score**: read at the revisit a day after listing, on every shortlist from early
  November to 4 December, 30% of all tracked jackets sold within a day; 59% of those the price model finds cheaper than usual; 66% of
  the shortlist (price × sale speed, 922 listings); 71% of the agent's "deals".
- **Agent, on a fresh shortlist reviewed blind** (50 listings never used for tuning, agent opinion hidden during the
  review): 34 of its 37 "deals" were real deals (92%). A small sample: the earlier, larger reviews gave 75 to 81%.
- **Speed**: moving the vision model from Ollama to MLX brings a 100-listing review pass from about 78 to 7.9 min,
  at comparable quality.

Measurements use listings that were not used for tuning, a temporal split, and my own reviews as ground truth.

## Three decisions, measured

- **The model observes, the code decides the condition.** Picking the condition itself, the vision model said
  "good" 87 times in 100 and was right on 22% of worn jackets. It now only lists defects and the code works out the
  condition: 74%. Limit: always answering "very good" scores the same, since light wear barely shows on photos.
- **Photos alone can't price a jacket.** From photos alone, comparable listings err by 47% and the full price model
  does no better; with the seller's text, the error drops to 25%. The comparables stay: as accurate, simpler,
  explained in one sentence.
- **Same verdicts, ten times faster.** Running Qwen3-VL with MLX on the Mac's GPU instead of Ollama takes a hundred
  listings from 78 to 7.9 minutes, with comparable verdicts: the shortlist is checked every two hours.

`flair eval figures` recomputes every figure of the project page in under a second, next to its published value, and
names where each comes from: a query on the databases, the last MLflow run of `flair price --test` or
`flair sale --test`, or a saved `flair eval sell` run rescored without calling the model. A figure that no longer
matches is marked `≠`.

## Known limits

- These are **asking prices**, not sale prices.
- Sale speed comes from sampled revisits, with an indirect sale signal.
- The human stays in the loop: the tool suggests, it never buys.

## Data and source etiquette

- No seller identifier or profile is collected or stored.
- Collection is sequential, at a reasonable pace with random delays and no logged-in account; if the source blocks,
  it slows down and then stops, it never works around protections.
- The core only depends on the `Source` interface (`ingest/source.py`). **The collector is not in this repository.**
  Without it the code can be read and the tests pass, but the full pipeline needs a database of listings.

## Installation

Requirements: macOS on Apple Silicon (MLX and Apple Vision), [uv](https://docs.astral.sh/uv/), Python 3.14 (pinned in
`.python-version`) and `libomp` for LightGBM (`brew install libomp`).

```bash
uv sync --all-extras   # everything: torch (SigLIP), MLX and Apple OCR, MLflow
uv run pytest
```

The heavy dependencies are extras (`embed`, `mlx`, `tracking`): a plain `uv sync` is enough to read the code and run
the tests, as the CI does (GitHub Actions on Linux: `ruff check`, `ruff format --check`, tests).

One pass, each stage in its own process (torch and LightGBM cannot share one):

```bash
uv run flair embed     # new photos → SigLIP vectors
uv run flair features  # price model features
uv run flair score     # scoring, shortlist
uv run flair agent     # agent opinion (Qwen3-VL 8B via MLX)
uv run flair review    # review page: http://127.0.0.1:8766
```

`uv run flair run` chains the first four stages (`--from`, `--to`, `--dry-run`); `uv run flair --help` lists every
command, and `--db` (or `FLAIR_DATA`) points at another data folder. The models (SigLIP, Qwen3-VL) are downloaded on
first use.

## Layout

```
src/flair/
  ingest/      source interface, SQLite store, collector loop, population of listings
  extract/     rules, lexicon, OCR, weak labels (stage 1)
  features/    image encoder (torch), vision heads, feature table (stage 2)
  pricing/     price model (LightGBM), sale targets, training, scoring, shortlist (stages 3 and 4)
  agent/       inspection agent (LangGraph, local VLM), verdict in code, price check
  app/         review and annotation pages
  evaluation/  evaluation sets and metrics
  cli.py       the `flair` command; config.py: data paths (FLAIR_DATA, FLAIR_DB)
tests/         unit tests, no model and no network; architecture rules (layers, torch/LightGBM split)
```

Code, comments, logs and command-line messages are in English. What is data stays in French, the language of the
listings and of the reviewer: the model prompts, the title lexicon, the review pages and the texts written for a
listing (its description, the price explanation).
