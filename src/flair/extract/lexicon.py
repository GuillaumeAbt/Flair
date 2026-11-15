"""Stage 1 dictionaries (rules on text and OCR).

Built from real frequencies in ~36k listings (titles +
descriptions): a model appears only if it occurs at least
~10 times. Listings are multilingual (FR, IT, DE, ES, NL, EN), hence the
variants. Patterns are regexes applied to lowercase text,
without accents; `_` means space, hyphen or nothing ("beta lt", "beta-lt", "betalt").
A pattern matches at the start of a word and may extend ("bomber" finds
"bomberjacke", "dechir" finds "dechiree"); a final `\b` when the
prefix alone would be ambiguous ("trou" ≠ "trousers", "cord" ≠ "cordon").

Order matters: in each dictionary, the first pattern that matches
wins, so the most specific comes first ("michigan" before "chore").
"""

from __future__ import annotations

from flair.schema import Defect, Era, GarmentType, Lining, MadeIn, Material, Motivation

# --- Models per brand (key = normalized brand of the sheet) ------------------

MODEL_LINES: dict[str, dict[str, tuple[str, ...]]] = {
    "barbour": {
        "duke": ("duke",),  # International Duke, before "international"
        "bedale": ("bedale",),
        "beaufort": ("beaufort",),
        "international": ("international", "mc_?queen"),  # Steve McQueen = International
        "ashby": ("ashby",),
        "liddesdale": ("liddesdale",),
        "border": ("border",),
        "ogston": ("ogston",),
        "chelsea": ("chelsea",),  # Chelsea Sportsquilt
        "transport": (r"transport\b",),
        "gamefair": ("gamefair", "game_fair"),
        "powell": ("powell",),
        "eskdale": ("eskdale",),
        "spey": ("spey",),
        "northumbria": ("northumbria",),
        "corbridge": ("corbridge",),
        "moorland": ("moorland",),
        "durham": ("durham",),
        "lowerdale": ("lowerdale",),
        "sapper": ("sapper",),
        "solway": ("solway",),
        "annandale": ("annandale",),
    },
    "carhartt": {
        "michigan": ("michigan",),  # Michigan Chore Coat, before "chore"
        "detroit": ("detroit",),
        "active": ("active",),
        "nimbus": ("nimbus",),
        "prentis": ("prentis",),
        "santa_fe": ("santa_fe",),
        "chore": ("chore",),
        "arctic": ("arctic",),
        "traditional": ("traditional",),
        "hooded_sail": ("hooded_sail",),
        "full_swing": ("full_swing",),
        "sierra": ("sierra",),
    },
    "alpha industries": {
        "ma1": ("ma_1",),
        "cwu": ("cwu",),
        "m65": ("m_65",),
        "n3b": ("n_3b",),
        "injector": ("injector",),
        "b15": ("b_15",),
    },
    "arc'teryx": {
        "beta_lt": ("beta_lt",),
        "beta_sl": ("beta_sl",),
        "beta_ar": ("beta_ar",),
        "beta_sv": ("beta_sv",),
        "beta": (r"beta\b",),
        "alpha_sv": ("alpha_sv",),
        "atom_lt": ("atom_lt",),
        "atom_sl": ("atom_sl",),
        "atom_ar": ("atom_ar",),
        "atom": ("atom",),  # unspecified variant, after the specific ones
        "gamma_mx": ("gamma_mx",),
        "cerium": ("cerium",),
        "squamish": ("squamish",),
        "macai": ("macai",),
        "covert": ("covert",),
        "sabre": ("sabre",),
        "proton": ("proton",),
        "solano": ("solano",),
        "kyanite": ("kyanite",),
    },
    # US military designations: isolated "a2" or "g1" are ambiguous, so
    # a hyphen or "type" is required before them.
    "avirex": {
        "g1": ("type_g_1", r"g-1"),
        "a2": ("type_a_2", r"a-2"),
        "b3": ("type_b_3", r"b-3"),
        "ma2": ("type_ma_2", r"ma-2"),
        "ma1": ("type_ma_1", r"ma-1"),
        "b15": ("type_b_15", r"b-15"),
        "top_gun": ("top_gun",),
    },
    "baracuta": {
        "g9": ("g_9",),
        "g4": ("g_4",),
    },
    "belstaff": {
        "trialmaster": ("trialmaster",),
        "tourmaster": ("tourmaster",),
        "gangster": ("gangster",),
        "racemaster": ("racemaster",),
        "panther": ("panther",),
        "roadmaster": ("roadmaster",),
    },
}

# --- Garment type (all brands) ------------------------------------------------

GARMENT_TYPES: dict[GarmentType, tuple[str, ...]] = {
    GarmentType.GILET: (
        "gill?et",
        "body_?warmer",
        r"vest\b",
        "weste",
        "smanicato",
        "sans_manches?",
        "chaleco",
        "sleeveless",
        "senza_maniche",
        "sin_mangas",
        "armellos",
        "mouwloos",
    ),
    GarmentType.HARRINGTON: ("harrington",),
    GarmentType.VARSITY: ("varsity", "teddy", "college_jacke", "letterman"),
    GarmentType.BIKER: ("perfecto", "biker", "moto", "motorcycle", "trialmaster", "racemaster"),
    GarmentType.DENIM_JACKET: ("veste_en_jean", "denim_jacket", "jeansjacke", "trucker", "giacca_di_jeans"),
    GarmentType.OVERSHIRT: ("surchemise", "sur_chemise", "overshirt", "shirt_jacket", "chemise"),
    GarmentType.CHORE: ("chore", "veste_de_travail", "work_jacket"),
    GarmentType.TRENCH: ("trench",),
    GarmentType.PEACOAT: ("caban", "peacoat", "pea_coat"),
    GarmentType.PUFFER: ("doudoune", "puffer", "daunenjacke", "piumino", "plumas", "down_jacket"),
    GarmentType.QUILTED: ("matelassee", "quilted", "quilt", "steppjacke", "trapuntata", "acolchada", "sportsquilt"),
    GarmentType.FLEECE: ("polaire", "fleece", r"pile\b", "nimbus"),
    GarmentType.HARDSHELL: ("hardshell", "hard_shell"),
    GarmentType.SOFTSHELL: ("softshell", "soft_shell"),
    GarmentType.WINDBREAKER: ("coupe_vent", "windbreaker", "anorak", "giacca_a_vento", "windjacke"),
    GarmentType.PARKA: ("parka",),
    GarmentType.FIELD_JACKET: ("field_jacket", "m_65", "veste_de_terrain"),
    GarmentType.BOMBER: ("bomber", "ma_1", "cwu", "aviateur", "flight_jacket", "pilot"),
    # Generics: only if nothing more specific (neither type nor known model).
    GarmentType.COAT: ("manteau", r"coat\b", "mantel", "cappotto", "abrigo"),
    GarmentType.JACKET: (
        "veste",
        "jacket",
        "jacke",
        "giacca",
        "chaqueta",
        "blouson",
        "giubbotto",
        "cazadora",
        r"jas\b",
    ),
}
GENERIC_GARMENTS = frozenset({GarmentType.COAT, GarmentType.JACKET})

# Implied type of a model, used when the text says nothing better.
MODEL_GARMENT: dict[str, dict[str, GarmentType]] = {
    "barbour": {
        **dict.fromkeys(("liddesdale", "chelsea", "powell", "eskdale", "annandale"), GarmentType.QUILTED),
        **dict.fromkeys(
            (
                "bedale",
                "beaufort",
                "border",
                "ashby",
                "transport",
                "spey",
                "durham",
                "northumbria",
                "moorland",
                "gamefair",
                "sapper",
                "solway",
                "corbridge",
                "lowerdale",
                "ogston",
                "international",
                "duke",
            ),
            GarmentType.FIELD_JACKET,
        ),
    },
    "carhartt": {
        "michigan": GarmentType.CHORE,
        "chore": GarmentType.CHORE,
        "nimbus": GarmentType.WINDBREAKER,
        "hooded_sail": GarmentType.WINDBREAKER,
        "arctic": GarmentType.COAT,
        "traditional": GarmentType.COAT,
        **dict.fromkeys(("detroit", "active"), GarmentType.CHORE),  # "veste de travail" (work jacket)
        **dict.fromkeys(("santa_fe", "prentis", "sierra", "full_swing"), GarmentType.JACKET),
    },
    "alpha industries": {
        **dict.fromkeys(("ma1", "cwu", "b15", "injector"), GarmentType.BOMBER),
        "n3b": GarmentType.PARKA,
        "m65": GarmentType.FIELD_JACKET,
    },
    "arc'teryx": {
        **dict.fromkeys(
            ("beta_lt", "beta_sl", "beta_ar", "beta_sv", "beta", "alpha_sv", "sabre"), GarmentType.HARDSHELL
        ),
        **dict.fromkeys(("gamma_mx", "solano"), GarmentType.SOFTSHELL),
        **dict.fromkeys(("cerium", "macai"), GarmentType.PUFFER),
        **dict.fromkeys(("covert", "kyanite"), GarmentType.FLEECE),
        "squamish": GarmentType.WINDBREAKER,
        **dict.fromkeys(("atom_lt", "atom_sl", "atom_ar", "atom", "proton"), GarmentType.JACKET),
    },
    "avirex": dict.fromkeys(("g1", "a2", "b3", "ma1", "ma2", "top_gun"), GarmentType.BOMBER),
    "baracuta": dict.fromkeys(("g9", "g4"), GarmentType.HARRINGTON),
    "belstaff": dict.fromkeys(
        ("trialmaster", "tourmaster", "gangster", "racemaster", "panther", "roadmaster"), GarmentType.BIKER
    ),
}

# --- Material (text) and mapping to the Vinted attribute ----------------------

MATERIALS: dict[Material, tuple[str, ...]] = {
    Material.WAXED_COTTON: ("wax", "waxed", "cire", "ciree", "cerata", "cerato", "wachs", "gewachst", "encerad"),
    Material.SUEDE: ("daim", "suede", "wildleder", "scamosciat", r"ante\b"),
    Material.LEATHER: ("cuir", "leather", r"pelle\b", "leder", r"piel\b"),
    Material.DOWN: ("duvet", r"down\b", "piumino", "daunen", "plumas"),
    Material.TECHNICAL_SHELL: ("gore_tex", "goretex", "gtx"),
    Material.WOOL: ("laine", r"wool(en)?\b", r"lana\b", "wolle", "cachemire", "cashmere"),
    Material.CORDUROY: ("velours_cotele", "corduroy", "velluto_a_coste", r"cord\b"),
    Material.DENIM: ("denim", "jean"),
    Material.COTTON_CANVAS: ("canvas", "toile", "duck"),
    Material.FLEECE: ("polaire", "fleece", r"pile\b"),
}

# Vinted materials ("Coton, Polyester"): the highest-priority one in the list wins.
VINTED_MATERIAL_PRIORITY: tuple[tuple[str, Material], ...] = (
    ("Cuir", Material.LEATHER),
    ("Daim", Material.SUEDE),
    ("Duvet", Material.DOWN),
    ("Laine", Material.WOOL),
    ("Cachemire", Material.WOOL),
    ("Denim", Material.DENIM),
    ("Velours côtelé", Material.CORDUROY),
    ("Toile", Material.COTTON_CANVAS),
    ("Polaire", Material.FLEECE),
    ("Coton", Material.COTTON),
    ("Polyester", Material.SYNTHETIC),
    ("Nylon", Material.SYNTHETIC),
    ("Acrylique", Material.SYNTHETIC),
)

# The text may refine the source's attribute (Vinted has no "waxed cotton").
MATERIAL_REFINES: dict[Material, frozenset[Material]] = {
    Material.COTTON: frozenset(
        {Material.WAXED_COTTON, Material.COTTON_CANVAS, Material.DENIM, Material.CORDUROY, Material.DOWN}
    ),
    Material.SYNTHETIC: frozenset({Material.TECHNICAL_SHELL, Material.DOWN, Material.FLEECE}),
    Material.LEATHER: frozenset({Material.SUEDE}),
}

# --- Era, vintage, country ----------------------------------------------------

# Explicit year ("1978"): decade, except a founding year ("since 1936").
YEAR = r"(?<!since )(?<!est )(?<!est\. )(?<!depuis )(?<!seit )\b(19[6-9]\d)\b"
VINTAGE = ("vintage", "retro_original", "old_school_original")
ERAS: dict[Era, tuple[str, ...]] = {
    Era.S1960: ("60s", "60's", "1960s?", "annees_60", "anni_60", "60er"),
    Era.S1970: ("70s", "70's", "1970s?", "annees_70", "anni_70", "70er"),
    Era.S1980: ("80s", "80's", "1980s?", "annees_80", "anni_80", "80er"),
    Era.S1990: ("90s", "90's", "1990s?", "annees_90", "anni_90", "90er"),
    Era.S2000: ("y2k", "2000s", "annees_2000", "anni_2000"),
}
MADE_IN: dict[MadeIn, tuple[str, ...]] = {
    MadeIn.UK: ("made_in_(england|uk|great_britain|scotland|britain)", "fabrique_en_angleterre"),
    MadeIn.USA: ("made_in_(usa|u.s.a|the_usa|america)", "fabrique_aux_usa"),
    MadeIn.ITALY: ("made_in_italy", "fabrique_en_italie"),
    MadeIn.OTHER_EUROPE: ("made_in_(portugal|romania|bulgaria|poland|france|spain|lithuania|estonia|hungary)",),
    MadeIn.ASIA: ("made_in_(china|bangladesh|vietnam|india|indonesia|myanmar|cambodia|sri_lanka|pakistan|thailand)",),
    MadeIn.OTHER: ("made_in_(turkey|tunisia|morocco|mexico|canada)",),
}

# The title says "in the manner of" the brand: imitation ("style Barbour", "tipo Barbour", "wie Barbour").
IMITATION = (
    "style",
    "type",
    "facon",
    "look",
    "inspired",
    "inspiree?",
    "imitation",
    "replica",
    "replique",
    "stile",
    "tipo",
    "estilo",
    "stil",
    "like",
    "ahnlich",
    "wie",
    "genre",
    "esprit",
)

REWORKED = (
    "rework",
    "reworked",
    "custom",
    "customise",
    "upcycl",
    "retouche",
    "(manches|poignets)_raccourci",
    "(cuffs|sleeves)_(were_)?(modified|shortened|altered)",
    "accorciat",
    "gekurzt",
)

# --- Lining, hood, collaboration ----------------------------------------------

LININGS: dict[Lining, tuple[str, ...]] = {
    Lining.UNLINED: ("non_doublee?", "unlined", "sans_doublure", "ungefuttert", "senza_fodera"),
    Lining.SHEARLING: ("shearling", "peau_lainee", "doublure_mouton", "lammfell"),
    Lining.BLANKET: ("blanket_lined", "blanket_lining", "doublure_couverture"),
    Lining.PILE: (
        "sherpa",
        "doublure_moumoute",
        "teddy_lined",
        "warm_pile",
        "pile_lin",
        "fleece_lined",
        "fleece_lining",
        "doublure_polaire",
        "doublee_polaire",
    ),
    Lining.QUILTED: (
        "quilted_lin",
        "thermal_lined",
        "doublure_matelassee",
        "doublee_matelassee",
        "doublure_thermique",
        "thermal_lining",
    ),
}
HOODED = ("capuche", "hooded", "hoody", "hoodie", "cappuccio", "kapuze", "capucha", "capuchon")
NOT_HOODED = ("sans_capuche", "without_hood", "no_hood", "ohne_kapuze", "senza_cappuccio", "sin_capucha")
# "<brand> x <partner>"; partners are rejected if they are sizes or common words.
COLLAB_STOP = ("l", "m", "s", "xl", "xxl", "xs", "veste", "jacket", "jacke", "giacca", "taille", "size", "homme", "the")

# Expressions that contain a material or type keyword without being one:
# masked before detection ("col velours" of a waxed Barbour, linings).
MASKS = (
    "col_(en_)?velours(_cotele)?",
    "corduroy_collar",
    "colletto_in_velluto",
    "col_(en_)?mouton",
    "doublure_[a-z]+",
    "[a-z]+_lin(ed|ing)",
    "gilet_interno",
    "zip_in_(gilet|liner)",
    # Label mentions read by OCR: Barbour royal warrant, founding years.
    "by_appointment",
    "royal_warrant",
    "duke_of_[a-z]+",
    "prince_of_wales",
    r"(since|est\.?|depuis|seit)_\d{4}",
)

# --- Defects (with negation) --------------------------------------------------

DEFECTS: dict[Defect, tuple[str, ...]] = {
    Defect.NEEDS_REWAX: (
        "a_recirer",
        "recirer",
        "re_cirer",
        r"rewax(?!ed)",
        "needs_wax",
        "reimpermeabiliser",
        "da_(far_)?ricerare",
        "necessita_(di_)?riceratura",
        "neu_gewachst_werden",
        "volver_a_encerar",
        "could_use_a_(fresh_)?wax",
    ),
    Defect.BROKEN_ZIP: (
        "fermeture_(eclair_)?(cassee|defectueuse)",
        "zip_casse",
        "zip_a_(changer|remplacer)",
        "tirette_cassee",
        r"broken_zip",
        r"zip(per)?_(is_)?broken",
        "cerniera_rotta",
        "(zip|cerniera)_(rotta|difettosa|non_funzion|da_(cambiare|riparare|sostituire))",
        "reissverschluss_(ist_)?(defekt|kaputt|klemmt)",
        "cremallera_(rota|no_funciona|estropeada)",
        "rits_(is_)?kapot",
    ),
    Defect.MISSING_BUTTON: ("bouton_manquant", "manque_un_bouton", "missing_button", "bottone_mancante"),
    Defect.HOLE: (r"trous?\b", "hole", r"buco\b", r"loch\b", r"locher\b", "agujero", r"gat(en)?\b", "gaatje"),
    Defect.TEAR: (
        "dechir",
        "accroc",
        r"(?<!and\s)(?<!n\s)tear",
        "ripped",
        "strappo",
        "riss",
        "eingerissen",
        "scheur",
        "rasgad",
        r"rasgos?\b",
        "rasgao",
        "desgarr",
    ),
    Defect.STAIN: (r"taches?\b", "stain", "macchi", "fleck", "mancha", "vlek"),
    Defect.FADING: (
        "decolor",
        "faded",
        "sbiadit",
        "verblasst",
        "scoloritur",
        "scolorimen",
        "ausgeblichen",
        "verblichen",
        "descolorid",
        "desbotad",
        "verkleurd",
        "discolo",
    ),
    Defect.WEAR: (
        "usure",
        "use_aux",
        "traces_d_usure",
        "worn_out",
        "signs_of_wear",
        "wear_and_tear",
        "heavily_worn",
        "usura",
        "abgenutzt",
        "gebrauchsspuren",
        "abnutzung",
        "abgewetzt",
        r"desgastes?\b",
        "slijtage",
        "gebruikssporen",
        "signos_de_uso",
        "sinais_de_uso",
        "frottement",
        r"frott(e|ee)s?\b",
        "abrieb",
        "elime",
        "effiloch",
        "fray(ed|ing)",
        "sfilacciat",
        "ausgefranst",
        "deshilachad",
        "desfiad",
    ),
    Defect.OTHER: (
        "petit_defaut",
        "leger_defaut",
        "defaut",
        "small_flaw",
        "difetto",
        "mangel",
        r"flaws?\b",
        "defe(c|k)t",
        "defeito",
        "difett",
        r"makel\b",
        "beschadig",
        "desperfect",
        "imperfe",
        r"abrasion[ei]\b",
        r"scuff(?!ers)",
        "scucit",
        "decousu",
        "descosid",
    ),
}
# Wear and fading (schema.DIFFUSE_DEFECTS) count only when attached to a place in the same
# clause, or in a form that implies one ("usé aux", "élimé", "effiloché").
DEFECT_PLACES = (
    r"cols?\b",
    "collar",
    "colletto",
    r"collo\b",
    "kragen",
    "cuello",
    "gola",
    "poignets?",
    "cuffs?",
    "polsini",
    "bundchen",
    "punos",
    "punhos",
    "coudes?",
    "elbows?",
    "gomit",
    "ellbogen",
    "codos?",
    "cotovelo",
    "manches?",
    "sleeves?",
    "manich",
    "armel",
    "mangas?",
    "epaules?",
    "shoulders?",
    "spall",
    "schulter",
    "hombros?",
    "poches?",
    "pockets?",
    "tasch",
    "tasca",
    "tasche",
    "bolsillos?",
    "capuche",
    r"hood\b",
    "cappuccio",
    "kapuze",
    "capucha",
    r"dos\b",
    "back",
    "schiena",
    "rucken",
    "espalda",
    "ourlet",
    r"hem\b",
    "orlo",
    "saum",
    "bajo",
    "doublure",
    "lining",
    "fodera",
    "futter",
    "forro",
    "logo",
    "patch",
    "imprim",
    "print",
    "aufdruck",
    "stampa",
    "scritta",
    "lettres",
    "letters",
    "lettere",
    "letras",
    "buchstaben",
    "boutons?",
    "buttons?",
    "bottoni",
    "knopf",
    "botones",
    "fermeture",
    r"zip",
    "bords?",
    "edges?",
    "kraag",
    "mouw",
    "elleboog",
    "zak",
)
DEFECT_IMPLY_PLACE = (
    "use_aux",
    "elime",
    "effiloch",
    "fray(ed|ing)",
    "sfilacciat",
    "ausgefranst",
    "deshilachad",
    "desfiad",
    "worn_out",
    "heavily_worn",
)
# A defect preceded by a negation in the same clause (short window, cut by
# punctuation and "mais") is not counted; a general negation formula
# gives `defects = ()`. A hypothetical clause ("potrebbero presentare") does not count either.
DEFECT_NEGATIONS = (
    "aucun",
    "aucune",
    "rien",
    "sans",
    "pas",
    "pas_de",
    "pas_d",
    "ni",
    "no",
    "non_(ha|presenta|ci_sono)",
    "nessun",
    "nessuno",
    "nessuna",
    "niente",
    "senza",
    "privo_di",
    "keine",
    "kein",
    "keinen",
    "keinerlei",
    "kaum",
    "ohne",
    "sin",
    "ningun",
    "ninguna",
    "geen",
    "zonder",
    "sem",
    "nem",
    "nao",
    "without",
    "nor",
    "zero",
)
DEFECT_HEDGES = (
    "potrebbe",
    "potrebbero",
    "possono",
    "eventuali",
    "may_have",
    "might_have",
    "if",
    "pourrait",
    "pourraient",
    "peuvent",
    "si_(l|il|des|vous)",
    "eventuels?",
    "puede_tener",
    "pueden",
    "falls",
)
# "Défauts : aucun", "difetti da segnalare: nessuno".
DEFECT_NONE_AFTER = r"^[a-z ]{0,15}\W{1,3}(aucun|nessuno|ninguno|nenhum|none|keine|geen|nada|non)\b"
CLAUSE_BREAK = r"[.!?;:\n•|]|\b(mais|but|ma|aber|pero|mas|maar|sauf|except|tranne|ausser|excepto)\b"
NO_DEFECT = (
    "aucun_defaut",
    "sans_defaut",
    "no_flaws",
    "no_defects",
    "nessun_difetto",
    "keine_mangel",
    "sin_defectos",
    "senza_difetti",
    "privo_di_difetti",
    "ohne_mangel",
    "sem_defeitos",
    "zonder_gebreken",
    "makellos",
)

# --- Seller motivation --------------------------------------------------------

MOTIVATION: dict[Motivation, tuple[str, ...]] = {
    Motivation.FIRM: ("prix_ferme", "pas_de_nego", "prezzo_fisso", "festpreis", "precio_fijo"),
    Motivation.URGENT: ("urgent", "dringend", "urgente"),
    Motivation.NEGOTIABLE: (
        "negociable",
        "faire_(une_)?offre",
        "offres?_bienvenues?",
        "ouvert_aux_propositions",
        "trattabile",
        "verhandelbar",
        "negociable",
    ),
}

# --- Pit-to-pit measurement ---------------------------------------------------

# Keyword then number (or the reverse) within ≤ 30 characters; "shoulders" excluded.
# Chest circumference: halved.
CHEST_KEYWORDS = ("tour_de_poitrine", "borstomtrek", "chest_circumference", "brustumfang", "circonferenza_petto")
PIT_KEYWORDS = (
    "aisselle",
    "dessous_de_bras",
    "pit_to_pit",
    "ptp",
    "ascella",
    "achsel",
    "axila",
    "poitrine",
    "largeur_torse",
)
