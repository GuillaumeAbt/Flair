from flair.evaluation.agent_eval import metrics, trap_gold


def test_trap_gold_depends_on_the_declared_brand():
    assert trap_gold("Giacca cerata stile Barbour", "Barbour") is True
    assert trap_gold("Giacca cerata Belstaff (tipo Barbour)", "Belstaff") is False  # real Belstaff
    assert trap_gold("Cazadora estilo Barbour", "Belstaff") is None  # unknown
    assert trap_gold("Barbour Bedale", "Barbour") is None


def test_metrics_per_question_skip_unlabelled_and_errors():
    ok = {"jacket_with_sleeves": True, "off_brand": False, "defects": [], "reworked": False, "condition_matches": True}
    rows = [
        {"gold": {"sleeves": True, "off_brand": True, "defects": None}, "agent": ok | {"off_brand": True}},
        {"gold": {"sleeves": False, "off_brand": False, "defects": True}, "agent": ok},
        {
            "gold": {"sleeves": True, "off_brand": False, "defects": False},
            "agent": ok | {"defects": [{"kind": "stain", "where": "", "source": "photo", "evidence": "…"}]},
        },
        {"gold": {"sleeves": True, "off_brand": True, "defects": True}, "agent": {"error": "timeout"}},
    ]
    m = metrics(rows)
    assert m["off_brand"] == {"n": 3, "positives": 1, "alerts": 1, "recall": 1.0, "precision": 1.0}
    assert m["sleeves"]["positives"] == 1 and m["sleeves"]["recall"] == 0.0
    assert m["defects"]["n"] == 2 and m["defects"]["precision"] == 0.0
