import json
import sqlite3
from pathlib import Path

import numpy as np

from flair.agent import find
from flair.agent.find import MAX_INSPECTIONS, MAX_STEPS, Action, Catalogue, Choice, Seen, load_catalogue, run
from test_search import WEEK, collector


def catalogue(tmp_path):
    conn = collector(
        tmp_path,
        [
            (1, "Carhartt Detroit marron", "Carhartt", "L", 1, 80, ""),
            (2, "Carhartt Detroit noire", "Carhartt", "L", 2, 60, ""),
            (3, "Veste de travail toile marron", "Dickies", "L", 3, 40, ""),
            (4, "Barbour Bedale", "Barbour", "M", 4, 90, ""),
        ],
    )
    cat = Catalogue(conn, WEEK, Path("img"))
    cat.vectors = {
        1: np.array([1.0, 0.0]),
        2: np.array([0.0, 1.0]),
        3: np.array([0.9, 0.1]),
        4: np.array([0.5, 0.5]),
    }
    cat.prices = {1: (120.0, 1.8), 2: (100.0, 0.6)}
    return cat


def seen(answer, thing="veste ou manteau", brand=""):
    """What the inspector sees: "oui : marron" → a jacket, no label read, answer "oui"."""
    reponse, _, detail = answer.partition(" : ")
    return Seen(objet=thing, marque=brand, reponse=reponse or "incertain", detail=detail)


def pick(listing, reason="ok"):
    return Choice(annonce=listing, raison=reason)


def scripted(*actions):
    """A planner that plays the given actions in order, then answers with nothing."""
    queue = list(actions)
    seen = []

    def plan(k, text):
        seen.append(text)
        return queue.pop(0) if queue else Action(pensee="fin", outil="repondre", choix=[])

    return plan, seen


def test_search_describe_inspect_then_answer(tmp_path):
    cat = catalogue(tmp_path)
    cat.describe = lambda text: np.array([1.0, 0.0])  # "brown canvas" looks like listings 1 and 3
    asked = []
    plan, transcripts = scripted(
        Action(pensee="p", outil="chercher", marque="carhartt", mots="detroit", tailles=["L"]),
        Action(pensee="p", outil="decrire", description="brown canvas work jacket", tailles=["L"]),
        Action(pensee="p", outil="inspecter", annonce=3, question="Est-elle marron ?"),
        Action(
            pensee="p", outil="repondre", choix=[pick(3, "toile marron"), pick(1, "Detroit marron"), pick(99), pick(3)]
        ),
    )
    answer = run("Detroit marron en L", cat, plan, lambda lid, q: asked.append((lid, q)) or seen("oui : marron"))
    assert answer.listings[:2] == [3, 1] and answer.chosen == 2  # an unseen listing is dropped, duplicates too
    assert answer.reasons[:2] == ["toile marron", "Detroit marron"]
    assert answer.listings[2:] == [2] and answer.reasons[2:] == [""]  # completed with what the searches found
    obs = [s.observation for s in answer.steps]
    assert "[2]" in obs[0] and "[1]" in obs[0] and "[3]" not in obs[0]
    assert "indice 1.8" in obs[0]  # expected price and deal score come with every listing
    assert obs[1].index("[1]") < obs[1].index("[3]") < obs[1].index("[2]")  # the closest look first
    assert asked == [(3, "Est-elle marron ?")] and obs[2] == "oui : marron"
    assert transcripts[0].startswith("Demande : Detroit marron en L")
    assert "Étape 1 :" in transcripts[1] and "→ 2 annonces" in transcripts[1]


def test_deal_sort_puts_the_best_score_first_and_unknown_last(tmp_path):
    cat = catalogue(tmp_path)
    plan, _ = scripted(Action(pensee="p", outil="chercher", marque="carhartt", tri="affaire"))
    obs = run("La meilleure affaire sur une Carhartt", cat, plan, lambda lid, q: seen("")).steps[0].observation
    assert obs.index("[1]") < obs.index("[2]")  # 1.8 before 0.6
    cat.prices = {2: (100.0, 0.6)}
    plan, _ = scripted(Action(pensee="p", outil="chercher", marque="carhartt", tri="affaire"))
    obs = run("La meilleure affaire sur une Carhartt", cat, plan, lambda lid, q: seen("")).steps[0].observation
    assert obs.index("[2]") < obs.index("[1]")  # no score: last


def test_the_first_search_limits_are_enforced_on_the_answer(tmp_path):
    cat = catalogue(tmp_path)
    plan, _ = scripted(
        Action(pensee="p", outil="chercher", marque="carhartt", tailles=["L"], prix_max=70),
        Action(pensee="p", outil="chercher", mots="marron"),  # a wider search later does not lift the limits
        Action(pensee="p", outil="repondre", choix=[pick(1, "trop chère"), pick(2, "ok"), pick(3, "ok aussi")]),
    )
    answer = run("Carhartt en L, moins de 70 €", cat, plan, lambda lid, q: seen(""))
    assert answer.listings == [2, 3] and answer.reasons == ["ok", "ok aussi"]  # 1 is never added back either


def test_unseen_listings_cannot_be_used_and_inspections_are_capped(tmp_path):
    cat = catalogue(tmp_path)
    plan, _ = scripted(
        Action(pensee="p", outil="inspecter", annonce=4, question="?"),  # never shown
        Action(pensee="p", outil="chercher"),  # shows all four
        *[Action(pensee="p", outil="inspecter", annonce=lid, question="?") for lid in (1, 2, 3, 4, 1)],
    )
    answer = run("Barbour", cat, plan, lambda lid, q: seen("oui : ok"))
    obs = [s.observation for s in answer.steps]
    assert obs[0].startswith("annonce inconnue")
    assert len(answer.steps) == MAX_STEPS  # the budget runs out before the scripted actions
    assert obs.count("oui : ok") == MAX_INSPECTIONS


def test_each_tool_has_its_own_parameters_all_required():
    first, middle, last = find._schema(("chercher", "decrire")), find._schema(), find._schema(("repondre",))
    assert [v["properties"]["outil"]["enum"] for v in first["anyOf"]] == [["chercher"], ["decrire"]]
    assert "$defs" in last  # the choices are objects (listing, reason)
    assert last["properties"]["outil"]["enum"] == ["repondre"] and "anyOf" not in last
    assert {v["properties"]["outil"]["enum"][0] for v in middle["anyOf"]} == set(find.TOOLS)
    for v in middle["anyOf"]:
        assert set(v["required"]) == set(v["properties"]) and v["additionalProperties"] is False
    search = next(v for v in middle["anyOf"] if v["properties"]["outil"]["enum"] == ["chercher"])
    assert "description" not in search["properties"] and "annonce" not in search["properties"]


def test_limits_the_request_does_not_state_are_not_enforced(tmp_path):
    cat = catalogue(tmp_path)
    plan, _ = scripted(
        Action(pensee="p", outil="chercher", marque="carhartt", tailles=["M"], prix_max=50),  # invented by the model
        Action(pensee="p", outil="chercher", marque="carhartt"),
        Action(pensee="p", outil="repondre", choix=[pick(1), pick(2)]),
    )
    assert run("Une Carhartt Detroit", cat, plan, lambda lid, q: seen("")).listings == [1, 2]


def test_a_listing_the_inspection_rejected_is_never_returned_and_no_photo_is_not_counted(tmp_path):
    cat = catalogue(tmp_path)
    cat.vectors.pop(2)  # listing 2 has no photo
    plan, _ = scripted(
        Action(pensee="p", outil="chercher", marque="carhartt"),
        Action(pensee="p", outil="inspecter", annonce=2, question="Est-elle marron ?"),
        Action(pensee="p", outil="inspecter", annonce=1, question="Est-elle marron ?"),
        Action(pensee="p", outil="repondre", choix=[pick(1), pick(2)]),
    )
    answer = run("Carhartt marron", cat, plan, lambda lid, q: seen("non : noire"))
    assert answer.steps[1].observation.startswith("pas de photo")
    assert answer.listings == [2]  # 1 was judged "non", even the completion leaves it out; 2 was never inspected


def test_an_answer_shorter_than_five_is_completed_with_the_searches_results(tmp_path):
    cat = catalogue(tmp_path)
    plan, _ = scripted(
        Action(pensee="p", outil="chercher", marque="carhartt", tri="prix"),  # 2 (60 €) then 1 (80 €)
        Action(pensee="p", outil="decrire", description="brown canvas jacket"),
        Action(pensee="p", outil="repondre", choix=[]),  # "nothing fits": the searches still answer
    )
    cat.describe = lambda text: np.array([1.0, 0.0])
    answer = run("Une Carhartt", cat, plan, lambda lid, q: seen(""))
    assert answer.listings == [2, 1, 3, 4] and answer.chosen == 0  # first search first, then the look search
    plan, _ = scripted(Action(pensee="p", outil="chercher", marque="carhartt"))  # then an empty answer
    assert run("Une Carhartt", cat, plan, lambda lid, q: seen("")).listings == [2, 1]


def test_window_prices_replace_the_passes_prices(tmp_path):
    collector(
        tmp_path, [(1, "Barbour Bedale", "Barbour", "M", 1, 50, ""), (2, "Barbour Beaufort", "Barbour", "M", 2, 60, "")]
    )
    db = sqlite3.connect(tmp_path / "v.sqlite")
    prices = tmp_path / "prices.json"
    prices.write_text(json.dumps({"1": [100.0, 1.5], "2": [80.0, 0.4], "99": [10.0, 9.0]}))
    cat = load_catalogue(db, WEEK, tmp_path / "img", None, None, prices)
    assert cat.prices == {1: (100.0, 1.5), 2: (80.0, 0.4)}  # listings outside the window are left out
    assert load_catalogue(db, WEEK, tmp_path / "img", None, None, tmp_path / "absent.json").prices == {}


def test_every_inspection_checks_for_a_whole_jacket_and_the_searched_brand(tmp_path):
    cat = catalogue(tmp_path)
    looks = {
        1: seen("oui : étiquette", thing="étiquette seule"),
        2: seen("oui : ok", brand="BLUSTAFF"),
        3: seen("oui : ok", brand="C"),
    }
    plan, _ = scripted(
        Action(pensee="p", outil="chercher", marque="carhartt"),  # shows 1 and 2, searched as Carhartt
        Action(pensee="p", outil="decrire", description="brown jacket"),  # shows 3, no brand searched
        Action(pensee="p", outil="inspecter", annonce=1, question="?"),
        Action(pensee="p", outil="inspecter", annonce=2, question="?"),
        Action(pensee="p", outil="inspecter", annonce=3, question="?"),
        Action(pensee="p", outil="inspecter", annonce=3, question="?"),
    )
    cat.describe = lambda text: np.array([1.0, 0.0])
    answer = run("Une Carhartt", cat, plan, lambda lid, q: looks[lid])
    obs = [s.observation for s in answer.steps]
    assert obs[2] == "non : étiquette seule, pas une veste" and obs[3].startswith("non : l'étiquette indique")
    assert obs[4] == "oui : ok" and obs[5] == "déjà inspectée : oui : ok"  # looked at once, the second is free
    assert 1 not in answer.listings and 2 not in answer.listings and 3 in answer.listings
