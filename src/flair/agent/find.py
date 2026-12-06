"""`flair find`: an agent that answers a request in plain words ("a brown Detroit in L") with listings.

The model (Qwen3-VL 8B under MLX) chooses one tool per step and the code runs it. Each step's answer is guided by a
JSON schema, so it is always a valid action. The first step must be a search, by text or by look, whose filters the
model sets from the request; after that it can search again, search by look (a description matched against the photos by SigLIP), ask a
yes/no question about a listing's photos, then answer. Each listing shown carries its expected price and deal score.
It has `MAX_STEPS` steps, `MAX_INSPECTIONS` of them on photos; when they run out it has to answer. Listings it never
saw cannot be inspected or returned.

The answer starts with the model's own choices; when it gives fewer than `ANSWER`, the code completes it with the
listings its searches found, in the order they appeared, leaving out those the inspection rejected or that break the
request's limits. The model's choices add to its searches, they never shrink them.

The tools work on a `Catalogue`: the collected listings of a time window. Searching the site itself is a later
source behind the same tool.
"""

import argparse
import json
import os
import re
import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from flair.agent.search import Filters, Hit, candidates, matches
from flair.config import Paths
from flair.text import normalize

MAX_STEPS = 6
MAX_INSPECTIONS = 4
ANSWER = 5  # listings in an answer
SHOWN = 12  # listings listed in one observation
INSPECT_PHOTOS = 4
TOOLS = ("chercher", "decrire", "inspecter", "repondre")

SYSTEM = """Tu aides un acheteur à trouver une veste d'occasion parmi des annonces. Tu disposes d'outils ; à chaque \
étape tu en choisis un seul, et tu réponds avec ses paramètres.

Outils :
- chercher : filtre les annonces par leur texte. Paramètres : marque (une marque seulement, pas un modèle), mots (un ou \
deux, écrits comme dans les titres, souvent en français : « bomber », « cirée » ; ils doivent tous figurer dans le \
titre ou la description, donc jamais traduits en anglais), tailles (ex. ["M"]), prix_max (en €), tri \
("recent", "prix" pour les moins chères d'abord, "affaire" pour les meilleures affaires d'abord). Mets null pour tout \
ce que la demande ne précise pas : n'invente jamais une taille, un prix ou une marque. Si trop peu de résultats, \
relance avec moins de mots.
- decrire : trouve les annonces dont les photos ressemblent le plus à une description de l'apparence de la veste, \
écrite en anglais (« khaki military bomber jacket », « brown canvas work jacket »). Utile quand la demande porte sur un \
style, une couleur ou une matière que les titres ne disent pas. Paramètres : description, et tailles, prix_max s'ils \
sont demandés.
- inspecter : pose une question fermée, à laquelle on répond par oui ou non, sur les photos d'une annonce \
(« Est-elle bleu marine ? », « L'étiquette indique-t-elle Barbour ? », « A-t-elle un défaut visible ? »). \
Paramètres : annonce, question. Coûteux : réserve-le aux meilleures candidates, avec photos.
- repondre : termine avec au plus 5 choix, du plus pertinent au moins pertinent ; chaque choix est une annonce et \
la raison courte pour laquelle elle convient. Paramètre : choix. Mets en premier ce que tu as trouvé ou vérifié \
au-delà d'une simple recherche (par l'apparence, l'indice d'affaire ou l'inspection) ; la réponse est complétée \
ensuite par les résultats de tes recherches.

Chaque annonce affichée donne son prix, son prix habituel estimé et un indice d'affaire quand il est connu (au-dessus \
de 1 : moins chère que 90 % des vestes comparables).

Pour choisir le premier outil : si la demande nomme un modèle ou une marque précise, commence par chercher ; si elle \
décrit surtout un style, une couleur ou une matière (« n'importe quelle marque », « style… », « façon… »), commence \
par decrire.

Exemples de démarche :
- « Une Barbour Beaufort verte en L » : chercher (marque Barbour, mots "beaufort", tailles ["L"]), puis inspecter les \
meilleures avec « Est-elle verte ? », puis repondre avec celles jugées « oui ».
- « Une veste de travail en toile marron, n'importe quelle marque » : decrire (« brown canvas work jacket »), puis \
inspecter les meilleures, puis repondre.
- « La meilleure affaire sur une Arc'teryx Beta » : chercher (marque Arc'teryx, mots "beta", tri "affaire"), puis \
inspecter les premières pour vérifier que c'est bien une Beta en bon état, puis repondre.

Règles : ne cite que des numéros d'annonces apparus dans les observations. Une annonce que l'inspection a jugée \
« non » ne sera pas retenue. Une annonce qui ne respecte pas la demande (marque, modèle, taille, prix, couleur, état) \
ne doit pas être proposée : si l'inspection montre qu'elle ne convient pas, elle est écartée."""

INSPECT = """Tu regardes les photos d'une annonce de veste d'occasion pour la demande d'un acheteur. Dis d'abord ce \
que montrent les photos, quel que soit le titre de l'annonce : une veste ou un manteau, une étiquette seule (sans \
le vêtement), un accessoire, ou un autre vêtement (pull, sweat, gilet sans manches). Recopie ensuite la marque \
écrite sur l'étiquette ou le logo telle que tu la lis, ou rien si aucune n'est lisible. Réponds enfin à la \
question : « oui », « non », ou « incertain » si les photos ne permettent pas de trancher, avec un détail court sur \
ce que tu vois."""


class Choice(BaseModel):
    annonce: int
    raison: str = Field(max_length=160)


class Action(BaseModel):
    pensee: str = Field(description="une phrase courte : pourquoi cet outil", max_length=160)
    outil: Literal["chercher", "decrire", "inspecter", "repondre"]
    marque: str | None = None
    mots: str | None = None
    tailles: list[str] | None = Field(default=None, max_length=4)
    prix_max: float | None = None
    tri: Literal["recent", "prix", "affaire"] | None = None
    description: str | None = Field(default=None, max_length=120)
    annonce: int | None = None
    question: str | None = None
    choix: list[Choice] | None = Field(default=None, max_length=5)


class Seen(BaseModel):
    objet: Literal["veste ou manteau", "étiquette seule", "accessoire", "autre vêtement"]
    marque: str = Field(max_length=40)  # as written on the label or logo, empty if none is readable
    reponse: Literal["oui", "non", "incertain"]
    detail: str = Field(max_length=200)


def same_brand(searched: str, label: str) -> bool:
    """A label read as "Carhartt WIP" or "ALPHA" fits a search for Carhartt or Alpha Industries; "BLUSTAFF" does not
    fit Belstaff. A label too short to tell ("C") fits anything."""
    a, b = (re.sub(r"[^a-z0-9]", "", normalize(x)) for x in (searched, label))
    return len(b) < 4 or a in b or b in a


def verdict(seen: Seen, searched_brand: str | None) -> tuple[bool, str]:
    """(rejected, observation) for one inspection: the two fixed checks first, then the model's own question."""
    if seen.objet != "veste ou manteau":
        return True, f"non : {seen.objet}, pas une veste"
    if searched_brand and seen.marque.strip() and not same_brand(searched_brand, seen.marque):
        return True, f"non : l'étiquette indique « {seen.marque} », pas {searched_brand}"
    return seen.reponse == "non", f"{seen.reponse} : {seen.detail}"


PARAMS = {
    "chercher": ["marque", "mots", "tailles", "prix_max", "tri"],
    "decrire": ["description", "tailles", "prix_max"],
    "inspecter": ["annonce", "question"],
    "repondre": ["choix"],
}


def _schema(tools: tuple[str, ...] = TOOLS) -> dict[str, Any]:
    """One object per tool, with that tool's parameters only, all of them written (null when unused): with a single
    object holding every parameter, the model filled them all and put a description into a search."""
    full = Action.model_json_schema()
    variants = []
    for tool in tools:
        keys = ["pensee", "outil", *PARAMS[tool]]
        props = {k: full["properties"][k] for k in keys} | {"outil": {"type": "string", "enum": [tool]}}
        variants.append({"type": "object", "properties": props, "required": keys, "additionalProperties": False})
    schema = variants[0] if len(variants) == 1 else {"anyOf": variants}
    return schema | ({"$defs": full["$defs"]} if "$defs" in full else {})


@dataclass
class Catalogue:
    """The collected listings of a window, with what the tools need: photos, SigLIP vectors, expected prices."""

    db: sqlite3.Connection
    window: tuple[str, str] | list[str] | None
    images: Path
    vectors: dict[int, np.ndarray] = field(default_factory=dict)
    prices: dict[int, tuple[float, float]] = field(default_factory=dict)  # listing → (expected price, deal score)
    describe: Callable[[str], np.ndarray] | None = None  # SigLIP text vector of a description
    _all: list[Hit] | None = None

    def listings(self) -> list[Hit]:
        if self._all is None:
            self._all = candidates(self.db, Filters(), self.window)
        return self._all

    def by_id(self) -> dict[int, Hit]:
        return {h.listing_id: h for h in self.listings()}

    def search(self, f: Filters, limit: int) -> list[Hit]:
        hits = [h for h in self.listings() if (not f.sizes or h.size in f.sizes)]
        hits = [h for h in hits if (f.max_price is None or h.price <= f.max_price) and matches(h, f)]
        if f.sort == "price":
            hits.sort(key=lambda h: (h.price, -h.first_seen_at))
        elif f.sort == "deal":  # best deal score first, listings without one last
            hits.sort(key=lambda h: (-self.prices.get(h.listing_id, (0.0, -1e9))[1], -h.first_seen_at))
        else:
            hits.sort(key=lambda h: -h.first_seen_at)
        return hits[:limit]

    def by_look(self, description: str, f: Filters, limit: int) -> list[tuple[Hit, float]]:
        """Listings whose photos match a description best (SigLIP text against the photos), within size and price."""
        if self.describe is None or not self.vectors:
            return []
        known = self.by_id()
        ids = [
            i
            for i in self.vectors
            if i in known
            and (not f.sizes or known[i].size in f.sizes)
            and (f.max_price is None or known[i].price <= f.max_price)
        ]
        if not ids:
            return []
        sims = np.stack([self.vectors[i] for i in ids]) @ self.describe(description)
        return [(known[ids[j]], float(sims[j])) for j in np.argsort(-sims)[:limit]]

    def similar(self, listing_id: int, limit: int) -> list[tuple[Hit, float]]:
        if listing_id not in self.vectors:
            return []
        known = self.by_id()
        ids = [i for i in self.vectors if i != listing_id and i in known]
        if not ids:
            return []
        sims = np.stack([self.vectors[i] for i in ids]) @ self.vectors[listing_id]
        return [(known[ids[j]], float(sims[j])) for j in np.argsort(-sims)[:limit]]

    def photos(self, listing_id: int) -> list[Path]:
        return [
            self.images / p
            for (p,) in self.db.execute(
                "SELECT path FROM item_photos WHERE source = 'vinted' AND listing_id = ? AND path IS NOT NULL "
                "ORDER BY position",
                (listing_id,),
            )
        ]


def load_catalogue(
    db: sqlite3.Connection,
    window,
    images: Path,
    emb: Path | None,
    agent_db: Path | None,
    window_prices: Path | None = None,
) -> Catalogue:
    """Expected prices come from `window_prices` (`flair score --window`: every listing of the window, priced by a
    model fitted before it) when that file exists, else from the passes' candidates (the listings they scored)."""
    cat = Catalogue(db, window, images)
    ids = [h.listing_id for h in cat.listings()]
    if emb is not None and emb.exists():
        from flair.features.embed import listing_vectors

        vids, mat = listing_vectors(sqlite3.connect(f"file:{emb}?mode=ro", uri=True), "vinted", "siglip2", ids)
        cat.vectors = dict(zip(vids, mat))
    if window_prices is not None and window_prices.exists():
        wanted = set(ids)
        cat.prices = {
            int(lid): (p50, score)
            for lid, (p50, score) in json.loads(window_prices.read_text()).items()
            if int(lid) in wanted
        }
    elif agent_db is not None and agent_db.exists():
        conn = sqlite3.connect(f"file:{agent_db}?mode=ro", uri=True)
        wanted = set(ids)
        cat.prices = {
            lid: (p50, score)
            for lid, p50, score in conn.execute("SELECT listing_id, p50, deal_score FROM candidates")
            if lid in wanted
        }
    return cat


SIZES = re.compile(r"\b(XXXL|XXL|XL|XS|XXS|S|M|L)\b")
EUROS = re.compile(r"(\d+)\s*€")


def stated_limits(request: str, f: Filters) -> tuple[tuple[str, ...], float | None]:
    """The first search's size and price limits, kept only if the request states them: the model is asked to leave
    unset what the request does not say, and sometimes fills it anyway."""
    sizes = tuple(sz for sz in f.sizes if sz in SIZES.findall(request))
    euros = {float(x) for x in EUROS.findall(request)}
    return sizes, f.max_price if f.max_price in euros else None


def line(h: Hit, cat: Catalogue, extra: str = "") -> str:
    price = f"{h.price:.0f} €"
    if h.listing_id in cat.prices:
        p50, score = cat.prices[h.listing_id]
        price += f" (habituel ~{p50:.0f} €, indice {score:.1f})"
    photos = "" if h.listing_id in cat.vectors else " · sans photo"
    return f"[{h.listing_id}] {h.title[:80]} · taille {h.size or '?'} · {price}{photos}{extra}"


@dataclass
class Step:
    action: dict[str, Any]
    observation: str
    seconds: float


@dataclass
class Answer:
    listings: list[int]
    reasons: list[str]  # empty for the listings the code added
    steps: list[Step]
    seconds: float
    chosen: int = 0  # how many of the listings the model chose itself; the rest complete the answer


class Session:
    """One request: runs the actions the model chooses and keeps track of what it has seen."""

    def __init__(self, cat: Catalogue, inspect: Callable[[int, str], Seen], request: str = ""):
        self.cat, self.inspect, self.request = cat, inspect, request
        self.known = cat.by_id()
        self.shown: set[int] = set()
        self.inspections = 0
        self.sizes: tuple[str, ...] = ()  # the request's hard limits, set by the first search, enforced in code
        self.max_price: float | None = None
        self.rejected: set[int] = set()  # listings the inspection answered "non" for: never returned
        self.found: list[int] = []  # every listing the searches returned, in order of appearance
        self.via_brand: dict[int, str] = {}  # the brand of the search that first showed a listing
        self.looked: dict[int, str] = {}  # each inspection's observation, so a listing is looked at once

    def _listed(self, hits: list[Hit], brand: str | None = None, extra: list[str] | None = None) -> str:
        self.shown |= {h.listing_id for h in hits}
        if brand:
            for h in hits:
                self.via_brand.setdefault(h.listing_id, brand)
        self.found += [h.listing_id for h in hits if h.listing_id not in self.found]
        extra = extra or [""] * len(hits)
        return "".join(f"\n{line(h, self.cat, e)}" for h, e in zip(hits, extra))

    def allowed(self, listing_id: int) -> bool:
        h = self.known.get(listing_id)
        if listing_id not in self.shown or h is None or listing_id in self.rejected:
            return False
        return (not self.sizes or h.size in self.sizes) and (self.max_price is None or h.price <= self.max_price)

    def answer(self, choices: list[Choice], steps: list[Step], t0: float) -> Answer:
        """The model's allowed choices first, then the searches' allowed results until the answer is full."""
        reasons = {c.annonce: c.raison for c in reversed(choices)}  # first reason wins
        picked = [lid for lid in dict.fromkeys(c.annonce for c in choices) if self.allowed(lid)][:ANSWER]
        filled = [lid for lid in self.found if lid not in picked and self.allowed(lid)][: ANSWER - len(picked)]
        return Answer(
            picked + filled,
            [reasons.get(lid, "") for lid in picked] + [""] * len(filled),
            steps,
            round(time.monotonic() - t0, 1),
            chosen=len(picked),
        )

    def act(self, a: Action) -> str:
        """Runs one tool call and returns what the model reads next: the listings found, an inspection answer, or
        why the call cannot be done. The first search sets the size and price limits the request states; a listing is
        inspected once, and inspections are capped."""
        if a.outil == "chercher":
            sort = {"prix": "price", "affaire": "deal"}.get(a.tri or "", "recent")
            f = Filters(a.marque or None, a.mots or "", tuple(a.tailles or ()), a.prix_max, sort)
            if not self.shown and not self.sizes and self.max_price is None:
                self.sizes, self.max_price = stated_limits(self.request, f)
            hits = self.cat.search(f, SHOWN)
            if not hits:
                return "aucune annonce : relance avec moins de mots, ou sans marque si ce n'en est pas une"
            return f"{len(hits)} annonces{self._listed(hits, f.brand)}"
        if a.outil == "decrire":
            f = Filters(sizes=tuple(a.tailles or ()), max_price=a.prix_max)
            if not self.shown and not self.sizes and self.max_price is None:
                self.sizes, self.max_price = stated_limits(self.request, f)
            found = self.cat.by_look(a.description or "", f, SHOWN) if a.description else []
            if not found:
                return "aucune annonce : donne une description de l'apparence, en anglais"
            return f"{len(found)} annonces{self._listed([h for h, _ in found])}"
        if a.outil == "inspecter" and a.annonce not in self.shown:
            return "annonce inconnue : choisis un numéro déjà vu"
        if a.outil == "inspecter":
            if a.annonce in self.looked:  # already looked at: the same answer, not counted
                return f"déjà inspectée : {self.looked[a.annonce]}"
            if self.inspections >= MAX_INSPECTIONS:
                return "plus d'inspection possible : réponds"
            if a.annonce not in self.cat.vectors:  # no photo: nothing to look at, not counted
                return "pas de photo pour cette annonce : choisis-en une autre"
            self.inspections += 1
            try:
                seen = self.inspect(a.annonce, a.question or "La veste correspond-elle à la demande ?")
            except ValueError:  # unreadable answer (cut off): the inspection is spent, nothing is learnt
                return "inspection illisible : inspecte une autre annonce, ou réponds"
            rejected, obs = verdict(seen, self.via_brand.get(a.annonce))
            if rejected:
                self.rejected.add(a.annonce)
            self.looked[a.annonce] = obs
            return obs
        raise ValueError(a.outil)


def transcript(request: str, steps: list[Step], k: int, inspections: int) -> str:
    done = [
        f"Étape {i + 1} : {json.dumps(s.action, ensure_ascii=False)}\n→ {s.observation}" for i, s in enumerate(steps)
    ]
    tail = f"Étape {k + 1} sur {MAX_STEPS}. Inspections restantes : {MAX_INSPECTIONS - inspections}."
    return "\n".join([f"Demande : {request}", "", *done, "", tail])


def run(
    request: str, cat: Catalogue, plan: Callable[[int, str], Action], inspect: Callable[[int, str], Seen]
) -> Answer:
    """`plan(step, transcript)` returns the next action (step 0 must search or describe, the last must answer)."""
    t0 = time.monotonic()
    session = Session(cat, inspect, request)
    steps: list[Step] = []
    for k in range(MAX_STEPS):
        t = time.monotonic()
        try:
            a = plan(k, transcript(request, steps, k, session.inspections))
        except ValueError:  # unreadable answer (cut off): the step is lost, not the request
            steps.append(Step({"outil": "?"}, "réponse illisible", round(time.monotonic() - t, 1)))
            continue
        if a.outil == "repondre":
            steps.append(Step(a.model_dump(exclude_none=True), "fin", round(time.monotonic() - t, 1)))
            return session.answer(a.choix or [], steps, t0)
        obs = session.act(a)
        steps.append(Step(a.model_dump(exclude_none=True), obs, round(time.monotonic() - t, 1)))
    return session.answer([], steps, t0)


class Agent:
    """Qwen3-VL under MLX: the planner and the photo inspector share one loaded model; each set of instructions is
    read once."""

    def __init__(self) -> None:
        from flair.agent.mlx_vision import Inspector

        self.planners = {
            "first": Inspector(SYSTEM, _schema(("decrire", "chercher"))),
            "next": Inspector(SYSTEM, _schema()),
            "last": Inspector(SYSTEM, _schema(("repondre",))),
        }
        self.looker = Inspector(INSPECT, Seen.model_json_schema())
        from flair.features.embed import HFEncoder  # SigLIP's text tower, for `decrire` (torch beside MLX)

        self.text = HFEncoder("siglip2")

    def plan(self, k: int, text: str) -> Action:
        which = "first" if k == 0 else "last" if k == MAX_STEPS - 1 else "next"
        raw, _ = self.planners[which](text, [])
        return Action.model_validate_json(raw)

    def look(self, cat: Catalogue, listing_id: int, question: str, request: str = "") -> Seen:
        from PIL import Image

        from flair.agent.mlx_vision import PHOTO_SIDE, sized

        paths = cat.photos(listing_id)[:INSPECT_PHOTOS]
        images = []
        for path in paths:
            with Image.open(path) as im:
                images.append(sized(im, PHOTO_SIDE))
        text = f"Demande de l'acheteur : {request}\nAnnonce : {cat.by_id()[listing_id].title}\nQuestion : {question}"
        raw, _ = self.looker(text, images)
        return Seen.model_validate_json(raw)

    def __call__(self, request: str, cat: Catalogue) -> Answer:
        if cat.describe is None:
            cat.describe = lambda text: self.text.encode_text([text])[0]
        return run(request, cat, self.plan, lambda lid, q: self.look(cat, lid, q, request))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="flair find", description="Answer a request in plain words with the listings collected these last days."
    )
    ap.add_argument("request", help='for instance "une parka N-3B kaki avec capuche fourrure, moins de 80 €"')
    ap.add_argument("--db", type=Path, default=Paths.default().db)
    ap.add_argument("--days", type=int, default=7, help="search the listings first seen in the last DAYS days")
    ap.add_argument("--steps", action="store_true", help="also print what the agent did")
    args = ap.parse_args(argv)
    lock = Path.home() / ".local/state/flair/passage.lock"  # pid of the pass `ops/passage.sh` is running
    try:
        os.kill(int(lock.read_text()), 0)
    except OSError, ValueError:  # no lock, or a crashed pass: nothing is running
        pass
    else:
        raise SystemExit("an automatic pass is running: wait until it ends (two vision models do not fit in memory)")
    p = Paths(args.db)
    today = date.today()
    window = ((today - timedelta(days=args.days)).isoformat(), (today + timedelta(days=1)).isoformat())
    conn = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    cat = load_catalogue(conn, window, p.images, p.embeddings, p.agent_db)
    print(f"{len(cat.listings())} listings first seen since {window[0]}", flush=True)
    answer = Agent()(args.request, cat)
    if args.steps:
        for s in answer.steps:
            what = {k: v for k, v in s.action.items() if k != "pensee" and v not in (None, [], "")}
            print(f"  {what}\n    → {s.observation.splitlines()[0][:110]}")
    known = cat.by_id()
    marks = ",".join("?" * len(answer.listings))
    urls = dict(conn.execute(f"SELECT id, url FROM listings WHERE id IN ({marks})", answer.listings))
    for n, (lid, why) in enumerate(zip(answer.listings, answer.reasons), 1):
        h = known[lid]
        print(f"\n{n}. {h.title}  ·  {h.size or '?'}  ·  {h.price:.0f} €")
        if why:
            print(f"   {why}")
        print(f"   {urls.get(lid, '')}")
    print(f"\n{answer.seconds:.0f} s; {answer.chosen} chosen by the agent, the rest found by its searches")
