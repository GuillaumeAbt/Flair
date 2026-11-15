from collections import Counter

from flair.evaluation.eval_sample import allocate, allocate_equal, blocks, dedupe, draw
from flair.ingest.population import Candidate


def cand(i, niche, cond="Très bon état", brand=None, title=None, price=5000):
    return Candidate(
        i,
        niche,
        brand or niche.split(":")[-1],
        cond,
        "M",
        title or f"t{i}",
        price,
        "u",
        0,
        "d",
        {},
        ["p.avif"],
        "active",
    )


def test_allocate_proportional_with_minimum():
    a = allocate(10, {"tbe": 80, "be": 15, "neuf": 4, "rare": 1})
    assert sum(a.values()) == 10
    assert a["neuf"] >= 1 and a["be"] >= 1  # guaranteed (≥ 3 candidates)
    assert a["rare"] == 0  # a single candidate: not guaranteed
    assert a["tbe"] == max(a.values())


def test_allocate_caps_and_small_totals():
    assert allocate(10, {"a": 2, "b": 3}) == {"a": 2, "b": 3}
    a = allocate(2, {"a": 50, "b": 40, "c": 30})
    assert sum(a.values()) == 2 and a["c"] == 0


def test_dedupe_keeps_one_repost():
    cs = [
        cand(1, "carhartt", title="Veste  Detroit"),
        cand(2, "carhartt", title="veste detroit"),
        cand(3, "carhartt", title="veste detroit", price=6000),
    ]
    assert len(dedupe(cs, "s")) == 2


def test_blocks():
    cs = [cand(1, "heritage:avirex"), cand(2, "premium_eu", brand="Samsøe Samsøe"), cand(3, "carhartt")]
    assert set(blocks(cs)) == {"heritage:avirex", "premium_eu:samsoe samsoe", "carhartt"}


def test_draw_quotas_strata_and_disjoint_dev():
    pop = []
    i = 0
    for brand in ("avirex", "belstaff", "baracuta", "arcteryx", "alpha_industries"):
        for cond in ["Très bon état"] * 20 + ["Bon état"] * 5:
            i += 1
            pop.append(cand(i, f"heritage:{brand}", cond))
    for cond in ["Très bon état"] * 60 + ["Neuf avec étiquette"] * 30 + ["Satisfaisant"] * 10:
        i += 1
        pop.append(cand(i, "carhartt", cond))
    ev = draw(pop, {"heritage": 25, "carhartt": 30}, "s")
    assert len(ev) == 55
    per_niche = Counter(c.niche for c in ev)
    assert all(per_niche[f"heritage:{b}"] == 5 for b in ("avirex", "belstaff", "baracuta"))
    carhartt = Counter(c.condition for c in ev if c.niche == "carhartt")
    assert carhartt == {"Très bon état": 18, "Neuf avec étiquette": 9, "Satisfaisant": 3}
    dev = draw(pop, {"heritage": 4, "carhartt": 4}, "s-dev", exclude={c.listing_id for c in ev})
    assert len(dev) == 8 and not {c.listing_id for c in dev} & {c.listing_id for c in ev}
    assert draw(pop, {"heritage": 25, "carhartt": 30}, "s") == ev  # reproducible


def test_allocate_equal():
    assert allocate_equal(25, {"a": 700, "b": 500, "c": 90, "d": 87, "e": 3}) == {
        "a": 6,
        "b": 6,
        "c": 5,
        "d": 5,
        "e": 3,
    }
