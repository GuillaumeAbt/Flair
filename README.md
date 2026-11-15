# Flair

Détecteur de bonnes affaires sur des vestes d'occasion (Barbour, Carhartt, Arc'teryx, Alpha Industries…) : il repère
chaque jour, parmi des milliers d'annonces fraîches, celles dont le prix demandé est nettement sous le prix attendu,
puis les fait inspecter par un modèle de vision local avant une validation humaine.

Tout tourne en local sur un Mac Apple Silicon : aucun LLM payant, aucune photo ne quitte la machine.

## Comment ça marche

```
annonces ──► extraction ──► photos ──► prix attendu ──► score ──► agent ──► revue humaine
            (règles + OCR)  (SigLIP)   (LightGBM)      (shortlist  (Qwen3-VL    (page web)
                                                         de 50)      via MLX)
```

1. **Extraction** (`rules.py`, `ocr.py`) : marque, modèle, matière, capuche, défauts avoués, lus par des règles
   multilingues sur le titre, la description et le texte des étiquettes (OCR Apple Vision).
2. **Photos** (`embed.py`, `vision.py`) : un encodeur d'images gelé (SigLIP 2) donne un vecteur par annonce. Des
   têtes légères en tirent le type de vêtement, la capuche et un score d'usure visible.
3. **Prix attendu** (`pricing/model.py`) : LightGBM en quantiles, avec trois prix tirés d'autres annonces (voisins visuels,
   titre, image) calculés sur le seul passé. Les intervalles sont calibrés (CQR) ; le suivi passe par MLflow.
4. **Vitesse de vente** (`sale.py`) : probabilité qu'une veste parte en un ou deux jours, selon son prix relatif.
5. **Score et shortlist** (`score.py`) : écart au prix attendu rapporté à l'incertitude, croisé avec la vitesse de
   vente ; 50 annonces par passage.
6. **Agent** (`agent/graph.py`, `agent/decide.py`, `agent/price_check.py`) : un graphe LangGraph fait inspecter
   photos et description par Qwen3-VL 8B (MLX). Le modèle répond à des questions de faits (marque lue sur l'étiquette, manches, défauts) ; le
   verdict et l'explication du prix sont calculés en code, pour rester vérifiables.
7. **Revue humaine** (`review.py`) : page de validation avec photos, voisins et avis de l'agent. Chaque décision
   est conservée pour mesurer l'agent sur ce que je juge réellement bon.

## Quelques résultats

- **Prix demandé attendu** : erreur médiane de 25 % sur le test (49 % avec la médiane globale), 42 % des annonces à
  ±20 %. Un prix demandé se prédit mal à l'unité (même veste, vendeurs différents), d'où des quantiles plutôt qu'un
  prix ponctuel.
- **Le marché valide le score** : parmi les annonces que le score désigne, 52 à 59 % partent en moins d'un jour,
  contre 16 % pour les simples « moins chères que la normale ».
- **Agent, sur 100 annonces revues par moi** : « affaire » juste à 81 %, « à écarter » juste à 100 %, aucune vraie
  affaire écartée à tort.
- **Vitesse** : le passage de Ollama à MLX ramène une shortlist de 100 annonces d'environ 1 h 35 à 11,5 min, à
  qualité comparable.

Les mesures se font sur des annonces qui n'ont pas servi au réglage, avec un découpage temporel et mes revues comme
vérité terrain.

## Limites assumées

- Ce sont des **prix demandés**, pas des prix de vente.
- La vitesse de vente vient de revisites échantillonnées, avec un signal de vente indirect.
- La revue humaine reste dans la boucle : l'outil propose, il n'achète rien.

## Respect des données et des sources

- Aucun identifiant ni profil de vendeur n'est collecté ni stocké.
- La collecte est séquentielle, à fréquence raisonnable et délais aléatoires, sans compte connecté ; si la source
  bloque, on ralentit puis on s'arrête, on ne contourne jamais.
- Le cœur du projet ne dépend que de l'interface `Source` (`source.py`). **Le collecteur n'est pas dans ce dépôt.**
  Sans lui, le code se lit et les tests passent, mais la chaîne complète demande une base d'annonces.

## Installation

Prérequis : macOS sur Apple Silicon (MLX et Apple Vision), [uv](https://docs.astral.sh/uv/), Python 3.14 (épinglé
dans `.python-version`) et `libomp` pour LightGBM (`brew install libomp`).

```bash
uv sync --all-extras   # tout : torch (SigLIP), MLX et OCR Apple, MLflow
uv run pytest
```

Les dépendances lourdes sont des extras (`embed`, `mlx`, `tracking`) : un simple `uv sync` suffit pour lire le code
et lancer les tests, comme le fait la CI (GitHub Actions, Linux : `ruff check`, `ruff format --check`, tests).

Un passage, en processus séparés (torch et LightGBM ne cohabitent pas dans un même processus) :

```bash
uv run flair embed     # nouvelles photos → vecteurs SigLIP
uv run flair features  # variables du modèle de prix
uv run flair score     # notation, shortlist
uv run flair agent     # avis de l'agent (Qwen3-VL 8B via MLX)
uv run flair review    # revue : http://127.0.0.1:8766
```

`uv run flair run` enchaîne les quatre premières étapes (`--from`, `--to`, `--dry-run`), chacune dans son
processus ; `uv run flair --help` liste toutes les commandes et `--db` (ou `FLAIR_DATA`) change le dossier de données.

Les modèles (SigLIP, Qwen3-VL) sont téléchargés au premier lancement.

## Organisation

```
src/flair/
  ingest/      source, base SQLite, collecteur, population d'annonces
  extract/     règles, lexique, OCR, étiquettes faibles (étage 1)
  features/    encodeur d'images (torch), têtes de vision, table des variables (étage 2)
  pricing/     modèle de prix (LightGBM), cibles de vente, entraînement, score, shortlist (étages 3 et 4)
  agent/       agent d'inspection (LangGraph, VLM local), vérification du prix
  app/         pages de revue et d'annotation
  evaluation/  jeux d'évaluation et métriques
  cli.py       la commande `flair` ; config.py : chemins des données (FLAIR_DATA, FLAIR_DB)
tests/         tests unitaires, sans modèle ni réseau
```
