"""Field-by-field evaluation of an extraction against the human annotation.

For each field, over the non-excluded listings:
- coverage: share of listings where the extraction gives a value;
- precision: correct values among those the human could rule on
  (a value extracted where the human put "?" is "unverifiable");
- recall: correct values among those the human ruled on.

Precision is also broken down by source (vinted, text, OCR). The ablation
reruns the rules without the OCR text: the difference measures what OCR contributes.

    uv run flair eval fields --db data/vinted.sqlite --sample data/eval/eval_v1.jsonl
"""

import argparse
import json
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from flair.config import Paths
from flair.extract.lexicon import GENERIC_GARMENTS
from flair.extract.rules import ListingText, extract
from flair.ingest import store
from flair.schema import Extraction, JacketAttributes

FIELDS = list(JacketAttributes.model_fields)
PIT_TOLERANCE_CM = 2.0


def same(name: str, pred: Any, truth: Any) -> bool:
    if name == "pit_to_pit_cm":
        return abs(pred - truth) <= PIT_TOLERANCE_CM
    return pred == truth


@dataclass
class FieldScore:
    n: int = 0  # listings evaluated
    predicted: int = 0
    labelled: int = 0  # the human ruled
    correct: int = 0
    unverifiable: int = 0  # extracted, but "?" on the human side
    too_generic: int = 0  # garment_type: generic jacket/coat where the human is specific
    by_source: Counter[tuple[str, bool]] = field(default_factory=Counter)  # (source, correct) over the verifiable ones

    @property
    def coverage(self) -> float:
        return self.predicted / self.n if self.n else 0.0

    @property
    def checked(self) -> int:
        return self.predicted - self.unverifiable

    @property
    def precision(self) -> float | None:
        return self.correct / self.checked if self.checked else None

    @property
    def recall(self) -> float | None:
        return self.correct / self.labelled if self.labelled else None


def score(pairs: Iterable[tuple[Extraction, JacketAttributes]]) -> dict[str, FieldScore]:
    """Field-by-field scores of the extractions against the human truth: coverage, precision by source,
    predictions that cannot be checked, and garment types too generic."""
    scores = {f: FieldScore() for f in FIELDS}
    for ext, truth in pairs:
        for name, s in scores.items():
            pred, gold = getattr(ext.attributes, name), getattr(truth, name)
            s.n += 1
            s.labelled += gold is not None
            if pred is None:
                continue
            s.predicted += 1
            if gold is None:
                s.unverifiable += 1
                continue
            ok = same(name, pred, gold)
            s.correct += ok
            s.by_source[(ext.sources[name].value, ok)] += 1
            if name == "garment_type" and not ok and pred in GENERIC_GARMENTS and gold not in GENERIC_GARMENTS:
                s.too_generic += 1
    return scores


@dataclass
class Case:
    listing_id: int
    field: str
    pred: Any
    truth: Any
    source: str


def errors(pairs: Iterable[tuple[Extraction, JacketAttributes]]) -> list[Case]:
    out = []
    for ext, truth in pairs:
        for name in sorted(ext.attributes.filled()):
            pred, gold = getattr(ext.attributes, name), getattr(truth, name)
            if gold is not None and not same(name, pred, gold):
                out.append(Case(ext.listing_id, name, pred, gold, ext.sources[name].value))
    return out


def ocr_changes(
    with_ocr: list[Extraction], without: list[Extraction], truths: list[JacketAttributes]
) -> Counter[tuple[str, str]]:
    """Fields that OCR changes, classified: gained (correct), lost (wrong), unverifiable."""
    out: Counter[tuple[str, str]] = Counter()
    for a, b, t in zip(with_ocr, without, truths, strict=True):
        for name in FIELDS:
            pa, pb, gold = getattr(a.attributes, name), getattr(b.attributes, name), getattr(t, name)
            if pa == pb:
                continue
            if gold is None:
                out[(name, "uncheckable")] += 1
            elif pa is not None and same(name, pa, gold):
                out[(name, "right")] += 1
            elif pb is not None and same(name, pb, gold):
                out[(name, "broke a right value")] += 1
            else:
                out[(name, "wrong")] += 1
    return out


def pct(x: float | None) -> str:
    return "—" if x is None else f"{x:.0%}"


def table(scores: dict[str, FieldScore], baseline: dict[str, FieldScore] | None = None) -> str:
    """The scores as a Markdown table; with `baseline`, a last column gives the scores without OCR."""
    head = "| Field | Coverage | Precision | Recall | Checkable | By source (right/checkable) |"
    lines = [head, "|---|---|---|---|---|---|"]
    if baseline:
        lines[0] = head + " Without OCR (cov. / prec.) |"
        lines[1] += "---|"
    for name, s in scores.items():
        sources = sorted({src for src, _ in s.by_source})
        detail = ", ".join(
            f"{src} {s.by_source[(src, True)]}/{s.by_source[(src, True)] + s.by_source[(src, False)]}"
            for src in sources
        )
        prec = pct(s.precision) + (f" ({s.too_generic} too generic)" if s.too_generic else "")
        row = f"| {name} | {pct(s.coverage)} | {prec} | {pct(s.recall)} | {s.checked} | {detail} |"
        if baseline:
            b = baseline[name]
            row += f" {pct(b.coverage)} / {pct(b.precision)} |"
        lines.append(row)
    return "\n".join(lines)


def load_truths(path: Path) -> dict[int, JacketAttributes]:
    out = {}
    for line in path.read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            if not rec["excluded"]:
                out[rec["listing_id"]] = JacketAttributes.model_validate(rec["attributes"])
    return out


def run(
    rows: list[dict[str, Any]], truths: dict[int, JacketAttributes], ocr: Callable[[int], str]
) -> tuple[list[Extraction], list[Extraction], list[JacketAttributes]]:
    """Extracts every annotated listing twice, with and without the OCR text of its photos, to measure what
    the OCR adds."""
    rows = [r for r in rows if r["listing_id"] in truths]

    def text(r: dict[str, Any], with_ocr: bool) -> ListingText:
        return ListingText(
            r["listing_id"],
            r.get("brand"),
            r["title"],
            r.get("description") or "",
            (r.get("attributes") or {}).get("material"),
            ocr(r["listing_id"]) if with_ocr else "",
        )

    return (
        [extract(text(r, True)) for r in rows],
        [extract(text(r, False)) for r in rows],
        [truths[r["listing_id"]] for r in rows],
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=Paths.default().db)
    ap.add_argument("--sample", type=Path, required=True)
    ap.add_argument("--annotations", type=Path, default=None, help="default: <sample>.annotations.jsonl")
    ap.add_argument("--source", default="vinted")
    ap.add_argument("--errors", action="store_true", help="list the checkable errors")
    args = ap.parse_args(argv)
    conn = store.connect(args.db)
    rows = [json.loads(line) for line in args.sample.read_text().split("\n") if line.strip()]
    truths = load_truths(args.annotations or args.sample.with_suffix(".annotations.jsonl"))
    with_ocr, without, gold = run(rows, truths, lambda i: store.ocr_text(conn, args.source, i))

    print(f"{len(gold)} annotated listings not excluded\n")
    print(table(score(zip(with_ocr, gold)), score(zip(without, gold))))
    print("\nWhat the OCR adds (fields it changes):")
    changes = ocr_changes(with_ocr, without, gold)
    for name in FIELDS:
        detail = ", ".join(f"{k} {n}" for (f, k), n in sorted(changes.items()) if f == name)
        if detail:
            print(f"  {name:<16} {detail}")
    if args.errors:
        print("\nErreurs :")
        for c in errors(zip(with_ocr, gold)):
            pred, truth = (",".join(v) if isinstance(v, tuple) else v for v in (c.pred, c.truth))
            print(f"  {c.listing_id}  {c.field:<16} extrait={pred!s:<22} humain={truth!s:<22} ({c.source})")


def extract_sample(argv: list[str] | None = None) -> None:
    """Rule-based extraction of a jsonl sample, with coverage per field (no ground truth needed)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=Paths.default().db)
    ap.add_argument("--sample", type=Path, required=True)
    ap.add_argument("--source", default="vinted")
    ap.add_argument("--out", type=Path, default=None, help="default: <sample>.rules.jsonl")
    args = ap.parse_args(argv)
    conn = store.connect(args.db)
    rows = [json.loads(line) for line in args.sample.read_text().split("\n") if line.strip()]
    out = args.out or args.sample.with_suffix(".rules.jsonl")
    filled: Counter[tuple[str, str]] = Counter()
    with out.open("w") as f:
        for r in rows:
            e = extract(
                ListingText(
                    r["listing_id"],
                    r.get("brand"),
                    r["title"],
                    r.get("description") or "",
                    (r.get("attributes") or {}).get("material"),
                    store.ocr_text(conn, args.source, r["listing_id"]),
                )
            )
            f.write(e.model_dump_json() + "\n")
            filled.update((k, s.value) for k, s in e.sources.items())
    print(f"{len(rows)} listings → {out}")
    for name in JacketAttributes.model_fields:
        by_source = {s: n for (k, s), n in filled.items() if k == name}
        total = sum(by_source.values())
        detail = ", ".join(f"{s} {n}" for s, n in sorted(by_source.items()))
        print(f"  {name:<18} {total / len(rows):>4.0%}  {detail}")
