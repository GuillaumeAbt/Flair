import numpy as np

from flair.features.table import Data
from flair.pricing.sale import CAT, NUM, SurvivalModel, brand_curve, person_period, samples, sold_by


def test_sold_by_counts_every_faster_sale():
    rows = [{"speed": s} for s in ("sold_7h", "sold_1d", "sold_2d", "unsold_2d")]
    assert sold_by(rows, "1d").tolist() == [1, 1, 0, 0]
    assert sold_by(rows, "2d").tolist() == [1, 1, 1, 0]


def test_samples_keep_tracked_listings_with_a_predicted_median():
    d = Data(np.array([1, 2, 3]), np.zeros(3), np.log([80.0, 100.0, 50.0]), [{}, {}, {}], np.zeros((3, 2)))
    out = samples(d, np.array([np.log(100.0), np.log(100.0), np.nan]), {1: "sold_7h", 3: "unsold_2d"})
    assert len(out) == 1 and abs(np.expm1(out[0]["rel_price"]) + 0.2) < 1e-9 and out[0]["speed"] == "sold_7h"


def test_brand_curve_recovers_the_half_chance_price():
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, 4000)
    y = (rng.random(4000) < 1 / (1 + np.exp(-(-1 - 3 * x)))).astype(int)  # 50% at x = -1/3
    c = brand_curve(x, y)
    lo, hi = c["price_50_ci"]
    assert abs(c["price_50"] - np.expm1(-1 / 3)) < 0.05 and lo < np.expm1(-1 / 3) < hi
    assert np.all(np.diff(c["proba"]) < 0)  # more expensive, fewer chances


def test_person_period_keeps_each_interval_the_jacket_was_still_for_sale():
    rows, y = person_period([{"speed": "sold_1d"}, {"speed": "unsold_2d"}, {"speed": "sold_30min"}])
    assert [r["interval"] for r in rows] == [0, 1, 2, 0, 1, 2, 3, 0] and y.tolist() == [0, 0, 1, 0, 0, 0, 0, 1]


def test_survival_probabilities_grow_with_the_horizon_and_with_the_discount():
    rng = np.random.default_rng(0)
    rows = []
    for _ in range(1500):
        rel = rng.uniform(-0.5, 0.5)
        speed = rng.choice(
            ["sold_30min", "sold_7h", "sold_1d", "sold_2d", "unsold_2d"],
            p=[0.15, 0.3, 0.2, 0.1, 0.25] if rel < 0 else [0.02, 0.08, 0.1, 0.1, 0.7],
        )
        rows.append(dict.fromkeys(CAT, "x") | dict.fromkeys(NUM, 0.0) | {"rel_price": rel, "speed": str(speed)})
    p = SurvivalModel(rows)([rows[0] | {"rel_price": -0.3}, rows[0] | {"rel_price": 0.3}])
    assert np.all(np.diff(p, axis=1) >= 0)  # sold before 7 h ⇒ sold before 1 d
    assert p[0, 1] > 0.3 > 0.15 > p[1, 1]  # P(< 7 h): ~45% cheap, ~10% expensive
