"""Stage 2: light heads on the SigLIP vectors, then fusion with the rules.

Protocol:
- training: weak labels (`flair.extract.labels`) of the whole population,
  outside the eval and dev sets;
- validation (choice of routes, of C, of the confidence threshold): the silver set;
- test: the human gold, looked at once, at the end.

Wear: score learned on reliable declared conditions (new / worn), see `train_wear`.

Fusion (chosen on the silver): the type implied by the model is kept; the
type read in the text is replaced by vision above a confidence
threshold; written material and hood take precedence, vision fills the gaps.

The evaluation protocol (silver, then gold once) lives in `eval_vision.py`.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression

from flair.extract import lexicon as lx
from flair.extract.rules import ListingText
from flair.features import embed
from flair.schema import JacketAttributes

MIN_CLASS = 15  # a class with fewer examples is not learned


@dataclass
class Head:
    field: str
    model: LogisticRegression
    classes: list[Any]

    def predict(self, X: np.ndarray) -> tuple[list[Any], np.ndarray]:
        proba = self.model.predict_proba(X)
        best = proba.argmax(1)
        return [self.classes[i] for i in best], proba[np.arange(len(best)), best]


HOOD_PROMPTS = (
    (
        "this is a photo of a hooded jacket",
        "this is a photo of a jacket with a hood",
        "this is a photo of a parka with a hood",
    ),
    ("this is a photo of a jacket with a collar and no hood", "this is a photo of a jacket without a hood"),
)


# Declared conditions that can be trusted (a worn item is worn, a new one has no defect);
# "Très bon état" is excluded: a third of those listings have a visible defect.
WORN = {"Neuf avec étiquette": 0, "Neuf sans étiquette": 0, "Bon état": 1, "Satisfaisant": 1}


def train_wear(X: np.ndarray, conditions: list[str | None], C: float = 1.0) -> LogisticRegression:
    """Visible wear score (0-1), learned on the reliable declared conditions, applied to all
    listings: it spots the wear of "Très bon état" listings that the seller does not declare."""
    keep = [(i, WORN[c]) for i, c in enumerate(conditions) if c is not None and c in WORN]
    model = LogisticRegression(C=C, max_iter=3000, class_weight="balanced")
    return model.fit(X[[i for i, _ in keep]], [y for _, y in keep])


@dataclass
class ZeroShot:
    """Binary field without training: is the listing closer to the positive descriptions
    than to the negative ones (SigLIP image-text similarity)? Natural threshold 0, not tuned."""

    field: str
    pos: np.ndarray
    neg: np.ndarray

    def predict(self, X: np.ndarray) -> tuple[list[Any], np.ndarray]:
        margin = (X @ self.pos.T).max(1) - (X @ self.neg.T).max(1)
        return [bool(m > 0) for m in margin], np.ones(len(margin))


# Type and material: swept on the silver set (0.3 to 0.9). Hood: fills every gap.
THRESHOLDS = {"garment_type": 0.4, "material": 0.0, "hooded": 0.0}

# Scope: sleeved jackets. Zero-shot on the cover photo
# (the mean of the photos is pulled by label close-ups), argmax without threshold. Checked
# on explicit titles: ~99% of jackets kept, ~92% of vests rejected.
SCOPE_PROMPTS = {
    "jacket": (
        "a jacket with long sleeves",
        "a coat",
        "a parka",
        "a leather jacket",
        "a bomber jacket",
        "a waxed cotton jacket",
        "a fleece jacket",
        "a quilted jacket",
        "a denim jacket",
        "a work jacket",
        "a puffer jacket",
        "a rain jacket",
    ),
    "gilet": (
        "a sleeveless vest",
        "a sleeveless gilet",
        "a sleeveless puffer vest",
        "a sleeveless quilted gilet",
        "a body warmer without sleeves",
        "a sleeveless fleece vest",
    ),
    # Unambiguous objects only: "chemise" or "pull" attract overshirts.
    "other": (
        "a pin badge",
        "an enamel pin",
        "a detachable hood",
        "a pair of trousers",
        "a bag",
        "a cap",
        "a pair of shoes",
        "a lot of several clothes",
    ),
}


def in_scope(cover: np.ndarray, encoder: embed.Encoder) -> np.ndarray:
    """True if the cover photo looks more like a sleeved jacket than like a vest or another object."""
    scores = [
        (cover @ encoder.encode_text(tuple(f"this is a photo of {p}" for p in prompts)).T).max(1)
        for prompts in SCOPE_PROMPTS.values()
    ]
    return np.stack(scores, 1).argmax(1) == 0


def fit_heads(
    X: np.ndarray, labels: list[dict], text_weight: float = 0.5, C: float = 1.0
) -> dict[str, Head | ZeroShot]:
    """Type and material heads on the weak labels, hood in zero-shot."""
    vias = {"garment_type": {"model": 1.0, "text": text_weight}, "material": {"vinted": 1.0, "text": 1.0}}
    heads: dict[str, Head | ZeroShot] = {}
    for field, w in vias.items():
        lab = [l.get(field, (None, "none")) for l in labels]
        mask = [i for i, (v, _) in enumerate(lab) if v is not None]
        head = train_head(field, X[mask], [lab[i] for i in mask], w, C)
        if head:
            heads[field] = head
            print(f"  head {field}: {len(mask)} labels, {len(head.classes)} classes")
    encoder = embed.HFEncoder("siglip2")
    heads["hooded"] = ZeroShot("hooded", *(encoder.encode_text(p) for p in HOOD_PROMPTS))
    return heads


def to_text(r: Any) -> ListingText:
    """Listing of the jsonl set (dict) or of the population (`Candidate`)."""
    d = r if isinstance(r, dict) else vars(r)
    return ListingText(
        d["listing_id"],
        d.get("brand"),
        d["title"],
        d.get("description") or "",
        (d.get("attributes") or {}).get("material"),
    )


def train_head(
    field: str, X: np.ndarray, labels: list[tuple[Any, str]], via_weight: dict[str, float], C: float = 1.0
) -> Head | None:
    """Logistic regression for one field, on the weak labels whose route has a weight in `via_weight`; classes
    with fewer than `MIN_CLASS` examples are left out. None when fewer than two classes remain."""
    keep = [i for i, (_, via) in enumerate(labels) if via_weight.get(via, 0) > 0]
    counts: dict[Any, int] = {}
    for i in keep:
        counts[labels[i][0]] = counts.get(labels[i][0], 0) + 1
    classes = sorted((c for c, n in counts.items() if n >= MIN_CLASS), key=str)
    keep = [i for i in keep if labels[i][0] in classes]
    if len(classes) < 2:
        return None
    y = np.array([classes.index(labels[i][0]) for i in keep])
    w = np.array([via_weight[labels[i][1]] for i in keep])
    model = LogisticRegression(C=C, max_iter=3000, class_weight="balanced")
    model.fit(X[keep], y, sample_weight=w)
    return Head(field, model, classes)


def fuse(field: str, rule: JacketAttributes, via: str | None, pred: Any, conf: float, threshold: float) -> Any:
    """One field of a listing, from what the rules read (`rule`, through route `via`) and what vision predicts
    (`pred`, with confidence `conf`). The order was chosen on the silver set."""
    written = getattr(rule, field)
    confident = conf >= threshold
    if field != "garment_type":
        # Material, hood: what the seller writes is a fact; vision only fills the gaps.
        return written if written is not None else (pred if confident else None)
    if via == "model":
        # Type implied by the model line ("Beaufort" → field jacket): right 94-100% of the time.
        return written
    if written is None or written in lx.GENERIC_GARMENTS:
        # Nothing, or only "jacket" / "coat": vision tells more, whatever its confidence.
        return pred
    # A precise type read in the text: vision replaces it only when confident.
    return pred if confident else written
