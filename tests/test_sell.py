import pytest

from flair.agent import sell

CAT = [(i, float(i), "barbour", f"barbour bedale wax jacket {i}", 100.0 + i) for i in range(6)] + [
    (10 + i, 10.0 + i, "barbour", "barbour beaufort", 300.0) for i in range(3)
]
CURVE = {"all": {"n": 100, "a": -1.0, "b": -3.0}, "barbour": {"n": 50, "a": -0.8, "b": -2.5}}


def sheet(**kw):
    return sell.Sheet(
        **(
            {
                "brand": "Barbour",
                "model": "Bedale",
                "size": "M",
                "defects": [],
                "store_tag": False,
                "title": "t",
            }
            | kw
        )
    )


def test_brand_matches_both_ways():
    assert sell.same_brand("Carhartt WIP", "carhartt")
    assert sell.same_brand("carhartt", "Carhartt WIP")
    assert not sell.same_brand("", "carhartt")


def test_model_narrows_the_comparables_only_when_enough_match():
    p = sell.comparables(CAT, "Barbour", "Bedale")
    assert (p.basis, p.found) == ("model", 6)
    p = sell.comparables(CAT, "Barbour", "Beaufort")  # 3 listings: below MIN_FOUND, the brand is used
    assert (p.basis, p.found) == ("brand", 9)


def test_comparables_only_look_at_the_past_and_skip_the_listing_itself():
    p = sell.comparables(CAT, "Barbour", "", before=3.0, exclude=0)
    assert p.found == 2
    assert sell.comparables(CAT, "Sandro", "") is None


def test_the_curve_falls_with_the_price_and_crosses_one_half_at_even_odds():
    c = CURVE["barbour"]
    assert sell.sold_1d(c, -0.2) > sell.sold_1d(c, 0.0) > sell.sold_1d(c, 0.2)
    assert sell.sold_1d(c, sell.even_odds(c)) == pytest.approx(0.5)


def test_advise_uses_the_brand_curve_or_falls_back_to_all():
    a = sell.advise(sheet(), CAT, CURVE)
    assert a["curve"]["brand"] == "barbour" and len(a["offers"]) == len(sell.OFFERS)
    assert sell.advise(sheet(brand="Barbour", model=""), CAT, {"all": CURVE["all"]})["curve"]["brand"] == "all"
    assert sell.advise(sheet(brand="Sandro"), CAT, CURVE)["price"] is None


def test_brand_and_size_are_matched_as_vinted_writes_them():
    assert sell.same_brand("ARCTERYX", "Arc'teryx")
    assert sell.size_code("Medium") == "M" and sell.size_code("x-large") == "XL" and sell.size_code("38") == "38"


def test_the_condition_follows_from_the_defects_seen():
    def found(kind):
        return {"kind": kind, "where": "", "source": "photo", "evidence": "x"}

    assert sell.condition(sheet()) == "Très bon état"
    assert sell.condition(sheet(defects=[found("stain")])) == "Bon état"
    assert sell.condition(sheet(defects=[found("stain"), found("hole")])) == "Satisfaisant"
