import pytest

from flair.extract.rules import ListingText, extract, imitates, sleeveless
from flair.schema import Defect, Era, GarmentType, JacketAttributes, Lining, MadeIn, Material, Motivation, Source


def attrs(
    title: str, description: str = "", brand: str | None = "Barbour", material: str | None = None, ocr: str = ""
) -> JacketAttributes:
    return extract(ListingText(1, brand, title, description, material, ocr)).attributes


def test_most_specific_model_wins():
    assert attrs("Barbour International Duke wax").model_line == "duke"
    assert attrs("Carhartt Michigan chore coat", brand="Carhartt").model_line == "michigan"


def test_model_needs_brand_dictionary():
    assert attrs("Veste Bedale", brand="Sandro").model_line is None
    assert attrs("Veste Bedale", brand=None).model_line is None


def test_avirex_ambiguous_codes_need_hyphen_or_type():
    assert attrs("Avirex cuir A-2", brand="Avirex").model_line == "a2"
    assert attrs("Avirex type G 1 navy", brand="Avirex").model_line == "g1"
    assert attrs("Avirex taille a2 bon état", brand="Avirex").model_line is None


@pytest.mark.parametrize(
    "title, expected",
    [
        ("Barbour Steppjacke Herren", GarmentType.QUILTED),
        ("Alpha Industries Bomberjacke schwarz", GarmentType.BOMBER),
        ("Giacca trapuntata Barbour uomo", GarmentType.QUILTED),
        ("Arc'teryx Atom hoody", GarmentType.JACKET),  # implied by the model
        ("Belstaff giacca", GarmentType.JACKET),  # generic as a last resort
    ],
)
def test_garment_type_multilingual(title, expected):
    assert attrs(title, brand=title.split()[0]).garment_type == expected


def test_specific_text_beats_model_default():
    # Liddesdale is quilted by default, but the title says vest.
    assert attrs("Barbour Liddesdale gilet").garment_type == GarmentType.GILET


def test_collar_and_lining_do_not_set_material_or_type():
    a = attrs("Barbour Bedale col velours côtelé", "doublure polaire amovible")
    assert a.material is None
    assert a.garment_type == GarmentType.FIELD_JACKET  # by the model, not by the collar


def test_vinted_material_refined_only_by_subtype():
    assert attrs("Barbour Bedale wax", material="Coton").material == Material.WAXED_COTTON
    assert attrs("Veste en laine", material="Polyester").material == Material.SYNTHETIC
    assert attrs("Doudoune", material="Polyester, Duvet").material == Material.DOWN


def test_material_source_is_recorded():
    e = extract(ListingText(1, "Barbour", "Barbour Bedale wax", "", "Coton"))
    assert e.sources["material"] == Source.TEXT
    e = extract(ListingText(1, "Barbour", "Barbour Bedale", "", "Coton"))
    assert e.sources["material"] == Source.VINTED


def test_defects_with_negation():
    a = attrs("Barbour", "Petite tache sur la manche, pas de trou ni déchirure")
    assert a.defects == (Defect.STAIN,)


def test_explicit_no_defect_is_empty_not_none():
    assert attrs("Barbour", "Très bon état, aucun défaut").defects == ()
    assert attrs("Barbour", "Très bon état").defects is None


def test_generic_defect_dropped_when_specific():
    assert attrs("Barbour", "Petit défaut : à recirer").defects == (Defect.NEEDS_REWAX,)


@pytest.mark.parametrize(
    "description, expected",
    [
        ("Giacca da far ricerare, ottime condizioni", (Defect.NEEDS_REWAX,)),
        ("Die Jacke muss neu gewachst werden", (Defect.NEEDS_REWAX,)),
        ("Cremallera rota, se puede cambiar", (Defect.BROKEN_ZIP,)),
        ("Leider ist der Reißverschluss kaputt", (Defect.BROKEN_ZIP,)),
        ("Kraag lichtjes verkleurd", (Defect.FADING,)),
        ("Leichte Abnutzung an den Ärmelkanten", (Defect.WEAR,)),
        ("Tiene un desperfecto en la manga", (Defect.OTHER,)),
    ],
)
def test_defects_beyond_french(description, expected):
    assert attrs("Jacke", description).defects == expected


def test_negation_stays_in_its_clause():
    assert attrs("Barbour", "Keine Gebrauchsspuren, Flecken oder Risse").defects is None
    assert attrs("Barbour", "Aucune tache, mais un petit trou").defects == (Defect.HOLE,)
    assert attrs("Barbour", "Difetti da segnalare: nessuno").defects is None


def test_hedged_and_tagged_defects_ignored():
    assert attrs("Barbour", "Articoli vintage, potrebbero presentare lievi segni di usura").defects is None
    assert attrs("Carhartt", "Detroit #fadedvintage #scuffers", brand="Carhartt").defects is None
    assert attrs("Barbour", "Recently rewaxed, ready to wear").defects is None


def test_needs_rewax_multilingual_and_trousers_not_hole():
    assert attrs("Barbour", "needs rewax, no holes").defects == (Defect.NEEDS_REWAX,)
    assert attrs("Barbour", "assortie à mes trousers").defects is None


@pytest.mark.parametrize(
    "description, expected",
    [
        ("Aisselle à aisselle : 58 cm", 58.0),
        ("58 cm d'aisselle à aisselle", 58.0),
        ("ptp 61,5cm", 61.5),
        ("Borstomtrek 132, lengte 77", 66.0),  # chest circumference / 2
        ("Aisselle 25 cm à plat", None),  # out of bounds: ignored
        ("Épaules 48 cm", None),
    ],
)
def test_pit_to_pit(description, expected):
    assert attrs("Barbour", description).pit_to_pit_cm == expected


def test_hooded():
    assert attrs("Carhartt Active jacket hooded", brand="Carhartt").hooded is True
    assert attrs("Veste sans capuche").hooded is False
    assert attrs("Veste").hooded is None


def test_collab():
    assert attrs("Barbour x Noah collectie jas").collab == "noah"
    assert attrs("Barbour International x Engineered Garments").collab == "engineered"
    assert attrs("Barbour x L").collab is None


def test_reworked_from_brand_field():
    assert attrs("Veste Detroit", brand="carhartt rework").reworked is True


def test_era_implies_vintage():
    a = attrs("Barbour Beaufort 90s")
    assert (a.era, a.vintage) == (Era.S1990, True)
    assert attrs("Carhartt Detroit y2k", brand="Carhartt").vintage is None  # 2000s: not vintage by default


def test_made_in_from_ocr():
    e = extract(ListingText(1, "Barbour", "Barbour Bedale", "", None, "A. BARBOUR & SONS MADE IN ENGLAND"))
    assert e.attributes.made_in == MadeIn.UK and e.sources["made_in"] == Source.OCR


def test_lining_and_motivation():
    a = attrs("Carhartt Detroit blanket lined", "Prix ferme, pas de négo", brand="Carhartt")
    assert a.lining == Lining.BLANKET and a.seller_motivation == Motivation.FIRM
    assert attrs("Barbour", "Faire une offre !").seller_motivation == Motivation.NEGOTIABLE


def test_extraction_always_valid_on_empty():
    e = extract(ListingText(1, None, ""))
    assert e.attributes.filled() == set() and e.sources == {}


def test_label_mentions_are_not_models_or_eras():
    a = attrs("Doudoune Barbour", ocr="BY APPOINTMENT TO HRH THE DUKE OF EDINBURGH | SINCE 1894")
    assert a.model_line is None and a.era is None


def test_ocr_never_sets_garment_type():
    assert (
        attrs("Carhartt Active", brand="Carhartt", ocr="three-piece quilted lined hood").garment_type
        == GarmentType.CHORE
    )


def test_explicit_year_gives_era_but_not_founding_year():
    assert attrs("Blouson Avirex", "Type B-15 - 1978, cuir", brand="Avirex").era == Era.S1970
    assert attrs("Veste", "Maison fondée, since 1936").era is None


def test_hashtags_do_not_make_vintage():
    assert attrs("Doudoune Barbour", "Belle pièce #BarbourVintage #Vintage #OldMoney").vintage is None


def test_down_beats_declared_cotton_shell():
    assert attrs("Doudoune Barbour 100 % duvet", material="Coton").material == Material.DOWN


def test_worn_alone_is_not_a_defect():
    assert attrs("Sandro jacket", "Only worn a few times.", brand="Sandro").defects is None


@pytest.mark.parametrize(
    ("description", "expected"),
    [
        ("Quelques traces d'usure normales", None),  # general wear: the declared condition covers it
        ("Sie hat ganz normale Gebrauchsspuren", None),
        ("Vintage faded black", None),
        ("Légère usure aux coudes", (Defect.WEAR,)),
        ("Col un peu élimé", (Defect.WEAR,)),
        ("Col décoloré", (Defect.FADING,)),
        ("Petite tache", (Defect.STAIN,)),  # precise damage: counts without a place
        ("Quelques traces d'usure, taille M, poches pratiques", None),  # the place must be in the same clause
        ("Les boutons en cuir intérieur sont très légèrement frottés", (Defect.WEAR,)),
    ],
)
def test_diffuse_defects_need_a_place(description, expected):
    assert attrs("Veste", description).defects == expected


def test_alteration_is_reworked_not_a_defect():
    a = attrs("Barbour Bedale", "My father modified the cuffs. Manches raccourcies.")
    assert a.reworked is True and a.defects is None


def test_annotation_conventions_for_garment_type():
    assert attrs("Barbour Beaufort").garment_type == GarmentType.FIELD_JACKET
    assert attrs("Wachsjacke Barbour").garment_type == GarmentType.FIELD_JACKET
    assert attrs("Barbour Steppjacke wax").garment_type == GarmentType.QUILTED
    assert attrs("Carhartt Detroit jacket", brand="Carhartt").garment_type == GarmentType.CHORE


def test_needs_rewax_implies_waxed_cotton():
    a = attrs("Veste cirée Barbour Beaufort", "à recirer", material="Velours côtelé")
    assert a.material == Material.WAXED_COTTON and Defect.NEEDS_REWAX in a.defects


@pytest.mark.parametrize(
    "title, expected",
    [
        ("Barbour Liddesdale gilet", True),
        ("Veste sans manche Carhartt", True),
        ("Carhartt body warmer", True),
        ("Belstaff smanicato tg M", True),
        ("Carhartt Gillet", True),
        ("Barbour Bedale wax jacket", False),
        ("Gilet interno Barbour", False),  # lining: left to vision
    ],
)
def test_sleeveless_title(title, expected):
    assert sleeveless(title) is expected


@pytest.mark.parametrize(
    "title, brand, expected",
    [
        ("Giacca cerata stile Barbour Beaufort", "Barbour", True),
        ("Wachsjacke McOrvis wie Barbour", "Barbour", True),
        ("Giacca Cerata Stile Barbour taglia XL", "Barbour International", True),
        ("Veste type Alpha Industries", "Alpha Industries", True),
        ("Giacca cerata Belstaff (tipo Barbour)", "Belstaff", False),  # real Belstaff, which looks like a Barbour
        ("Barbour lifestyle jacket", "Barbour", False),
        ("Barbour Bedale", "Barbour", False),
        ("Veste style Barbour", None, False),
    ],
)
def test_imitation_title(title, brand, expected):
    assert imitates(title, brand) is expected
