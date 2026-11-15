from flair.evaluation.evaluate import errors, ocr_changes, run, score
from flair.schema import Defect, Extraction, GarmentType, JacketAttributes, MadeIn, Source


def ext(listing_id: int = 1, **values) -> Extraction:
    sources = {k: values.pop(f"{k}_source", Source.TEXT) for k in list(values) if not k.endswith("_source")}
    return Extraction(listing_id=listing_id, attributes=JacketAttributes(**values), sources=sources)


def test_unverifiable_is_out_of_precision():
    s = score(
        [
            (ext(made_in=MadeIn.UK), JacketAttributes()),
            (ext(made_in=MadeIn.UK), JacketAttributes(made_in=MadeIn.UK)),
            (ext(), JacketAttributes(made_in=MadeIn.ITALY)),
        ]
    )["made_in"]
    assert (s.n, s.predicted, s.unverifiable, s.correct, s.labelled) == (3, 2, 1, 1, 2)
    assert s.precision == 1.0 and s.recall == 0.5


def test_generic_garment_counted_apart():
    s = score([(ext(garment_type=GarmentType.JACKET), JacketAttributes(garment_type=GarmentType.FIELD_JACKET))])
    assert s["garment_type"].precision == 0.0 and s["garment_type"].too_generic == 1


def test_pit_tolerance_and_defect_sets():
    s = score(
        [
            (
                ext(pit_to_pit_cm=57.0, defects=(Defect.STAIN,)),
                JacketAttributes(pit_to_pit_cm=58.5, defects=(Defect.HOLE, Defect.STAIN)),
            )
        ]
    )
    assert s["pit_to_pit_cm"].correct == 1 and s["defects"].correct == 0


def test_precision_by_source():
    s = score([(ext(made_in=MadeIn.UK, made_in_source=Source.OCR), JacketAttributes(made_in=MadeIn.ITALY))])
    assert s["made_in"].by_source == {("ocr", False): 1}
    assert [
        c.source
        for c in errors([(ext(made_in=MadeIn.UK, made_in_source=Source.OCR), JacketAttributes(made_in=MadeIn.ITALY))])
    ] == ["ocr"]


def test_ocr_ablation():
    rows = [
        {"listing_id": 1, "brand": "Barbour", "title": "Barbour Bedale"},
        {"listing_id": 2, "brand": "Barbour", "title": "Barbour Bedale"},
    ]
    truths = {1: JacketAttributes(made_in=MadeIn.UK), 2: JacketAttributes()}
    with_ocr, without, gold = run(rows, truths, lambda i: "MADE IN ENGLAND")
    assert with_ocr[0].sources["made_in"] == Source.OCR and without[0].attributes.made_in is None
    assert ocr_changes(with_ocr, without, gold) == {("made_in", "juste"): 1, ("made_in", "invérifiable"): 1}
