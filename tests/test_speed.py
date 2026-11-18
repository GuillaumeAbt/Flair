import json

import numpy as np

from flair.evaluation.speed import HORIZONS, matrix, table_text


def test_shares_are_cumulative_and_bucketed_by_relative_price():
    rel = np.log1p([-0.5, -0.5, -0.5, -0.5, 0.0, 0.0, 0.5])  # 50% below ×4, at the usual price ×2, 50% above ×1
    outcome = ["sold_30min", "sold_7h", "sold_2d", "unsold_2d", "sold_1d", "unsold_2d", "unsold_2d"]
    rows = {r["label"]: r for r in matrix(rel, outcome)}
    below = rows["30% or more below"]
    assert below["n"] == 4
    assert [below["sold"][h] for h in HORIZONS] == [0.25, 0.5, 0.5, 0.75]  # never decreases with time
    assert rows["within 10%"]["sold"]["1d"] == 0.5 and rows["within 10%"]["sold"]["7h"] == 0.0
    assert rows["30% or more above"]["sold"]["2d"] == 0.0
    assert rows["10 to 30% below"]["n"] == 0 and rows["10 to 30% below"]["sold"]["1d"] is None
    assert all(r["thin"] for r in rows.values())  # fewer than 30 listings everywhere


def test_intervals_contain_the_share_and_the_output_is_json():
    rows = matrix(np.zeros(100), ["sold_1d"] * 40 + ["unsold_2d"] * 60)
    within = next(r for r in rows if r["label"] == "within 10%")
    lo, hi = within["ci90"]["1d"]
    assert lo < 0.4 < hi and not within["thin"]
    json.dumps(rows, allow_nan=False)  # valid JSON: open-ended buckets have no bound, not an infinity
    assert "within 10%" in table_text(rows)
