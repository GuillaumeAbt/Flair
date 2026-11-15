import numpy as np
import pytest

from flair.agent.agent_price import check, chercher_annonces
from flair.features.table import CATEGORICAL, NUMERIC
from flair.pricing.by_model import by_model
from flair.pricing.model import VARIANTS, Encoder, Pricer, fit_quantiles
from flair.schema import Material

LISTING = {"listing_id": 1, "title": "Barbour Bedale wax jacket", "brand": "Barbour", "condition": "Très bon état",
           "size": "M", "price": 40.0, "description": "Veste en nylon, pas cirée. Modèle Ashby.",
           "neighbours": [{"listing_id": 7, "title": "Barbour Bedale", "condition": "Bon état", "price": 150.0, "sim": 0.9},
                          {"listing_id": 8, "title": "Veste cirée sans marque", "condition": "Bon état", "price": 30.0, "sim": 0.9}]}


def row(line: str, material: Material, knn: float) -> dict:
    return dict.fromkeys(CATEGORICAL + NUMERIC) | {"brand": "barbour", "group": "barbour", "model_line": line,
                                                   "material": material, "condition": 2, "size": 2.0,
                                                   "knn_price": knn, "knn_w": knn, "knn_sim": 0.9,
                                                   "text_price": knn, "image_price": knn}


@pytest.fixture(scope="module")
def pricer() -> Pricer:
    # Toy prices: the visual neighbours decide (price = their median); an Ashby sells for 35-40 €.
    rows = [row(line, Material.WAXED_COTTON, np.log(p)) for line in ("bedale", "ashby") for p in (35, 80, 150)
            for _ in range(40)]
    y = np.array([r["knn_price"] for r in rows]) + np.tile([0.1, -0.1], len(rows) // 2)
    enc = Encoder(rows, VARIANTS["complet"])
    models = fit_quantiles(enc(rows), y, len(enc.cat))
    catalogue = tuple(("barbour", f"Barbour Ashby veste {k}", 2, 35.0 + k) for k in range(6)) + (
        ("barbour", "Barbour Bedale", 2, 150.0), ("belstaff", "Belstaff Ashby?", 2, 400.0))
    return Pricer(enc, models, 0.3, {1: row("bedale", Material.WAXED_COTTON, np.log(150)),
                                        2: row("ashby", Material.WAXED_COTTON, np.log(150))}, catalogue)


def test_search_finds_the_same_model_of_the_same_brand(pricer):
    out = chercher_annonces("Barbour Ashby", LISTING, pricer)
    assert out.startswith("6 annonces") and "médiane 38 €" in out  # the Belstaff does not count


def test_search_by_model_sets_the_price_and_the_code_explains_it(pricer):
    v = check(LISTING | {"listing_id": 2}, pricer)
    assert v["corrections"] == {"recherche": "ashby"} and v["search"] == {"query": "ashby", "found": 6, "applied": True}
    assert v["before"]["deal_score"] >= 1 and not v["still_deal"]  # 40 € is no longer a deal for an Ashby
    text = v["explanation"]
    assert text.startswith("Demandée 40 € pour un prix attendu de") and "Prix que suggèrent le titre" in text
    assert "Les 6 annonces passées du modèle « ashby » sont à 38 € en médiane" in text
    assert "entre 30 € et 150 €" in text and text.endswith("ce n'est plus une affaire.")


def test_the_rule_alone_reprices(pricer):
    rule = by_model(LISTING | {"listing_id": 2}, pricer)
    assert rule["corrections"] == {"recherche": "ashby"} and rule["after"]["deal_score"] < rule["before"]["deal_score"]


def test_too_few_listings_of_the_model_leave_the_price_and_say_so(pricer):
    v = check(LISTING, pricer)  # a single past Bedale
    assert v["corrections"] == {} and v["search"]["found"] == 1 and v["after"] == v["before"]
    assert "Modèle « bedale » reconnu, mais 1 annonce passée seulement" in v["explanation"]
