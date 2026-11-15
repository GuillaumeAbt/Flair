"""The verdict in code: rules applied to the model's facts, without any LLM call."""

from flair.agent.checks import Checks, Found
from flair.agent.decide import decide, other_brand, same_brand, without_photos

CHECKS = Checks(
    brand_seen="",
    jacket_with_sleeves=True,
    off_brand=True,
    womens=False,
    defects=[],
    reworked=False,
    condition_matches=True,
    explanation="« Style Barbour » : pas la marque.",
)


def test_verdict_is_decided_in_code_from_the_checks():
    clean = CHECKS.model_copy(update={"off_brand": False})
    assert decide(CHECKS) == "a_ecarter"
    assert decide(clean.model_copy(update={"jacket_with_sleeves": False})) == "a_ecarter"

    def found(kind: str, where: str = "") -> list[Found]:
        return [Found(kind=kind, where=where, source="texte", evidence="…")]

    assert decide(clean.model_copy(update={"defects": found("hole")})) == "douteuse"  # precise damage, no location
    assert (
        decide(clean.model_copy(update={"defects": found("wear")})) == "affaire"
    )  # wear without location: does not count
    assert decide(clean.model_copy(update={"defects": found("wear", "poignets")})) == "douteuse"
    assert decide(clean.model_copy(update={"reworked": True})) == "douteuse"
    assert decide(clean.model_copy(update={"condition_matches": False})) == "douteuse"
    assert decide(clean.model_copy(update={"womens": True})) == "affaire"  # the cut does not reject
    assert decide(clean, imitation=True) == "a_ecarter"  # "style Barbour" in the title, even if the model misses it


def test_brand_read_on_the_label_is_compared_in_code():
    assert other_brand("Pull & Bear", "barbour") and other_brand("Benchmark", "alpha industries")
    assert not other_brand("ARC TERYK", "arc'teryx") and not other_brand("sandio PARIS", "sandro")  # labels misread
    assert not other_brand("Carhartt", "Carhartt WIP") and not other_brand("Barbour International", "barbour")
    assert (
        not other_brand("", "barbour")
        and not other_brand("vide", "arc'teryx")
        and not other_brand("Alpha Industries", None)
    )
    assert not other_brand("D1802 CORDUROY LIDDESDALE", "barbour")  # a Barbour model on the label
    assert not other_brand("MA | R. ESTAN", "alpha industries")  # copied OCR fragments, not another brand
    clean = CHECKS.model_copy(update={"off_brand": False})
    assert decide(clean, mismatch=True) == "a_ecarter"


def test_avowed_defect_or_imitation_skip_the_photos():
    hole = [Found(kind="hole", where="manche", source="texte", evidence="trou")]
    v = without_photos({"title": "Barbour Bedale", "brand": "Barbour"}, hole)
    assert v["verdict"] == "douteuse" and not v["photos_seen"]
    assert without_photos({"title": "Giacca stile Barbour", "brand": "Barbour"}, [])["verdict"] == "a_ecarter"
    assert (
        without_photos({"title": "Barbour Bedale", "brand": "Barbour"}, []) is None
    )  # nothing to say: the photos decide
    worn = [Found(kind="wear", where="", source="texte", evidence="usée")]  # wear without location: does not count
    assert without_photos({"title": "Barbour Bedale", "brand": "Barbour"}, worn) is None


def test_component_labels_and_self_contradiction_do_not_rule_out_the_brand():
    assert not other_brand("Luxury Fabric MOON Since 1897 ENGLAND", "barbour") and not other_brand(
        "Thermore", "barracuta"
    )
    assert (
        same_brand("ARC TERYK", "arc'teryx")
        and same_brand("ARTAN Barbour", "barbour")
        and same_brand("Thermore", "barracuta")
    )
    assert not same_brand("Pull & Bear", "barbour") and not same_brand("", "barbour")
    contradicted = CHECKS.model_copy(update={"off_brand": True})  # declared brand read, but "off brand" ticked
    assert decide(contradicted, same=True) == "affaire" and decide(contradicted) == "a_ecarter"
