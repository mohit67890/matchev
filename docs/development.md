# Development

Internal notes for working on Matchev: setup, evaluation commands and the module map. The public overview is the
[README](../README.md); every published result is in [results.md](results.md).

## Setup and evaluation

```sh
uv venv -p 3.13 .venv && uv pip install -p .venv -e '.[test,baselines,embed]'
.venv/bin/python -m pytest -q
.venv/bin/python -m matchev.evaluate --kind settlement --split test --cases 300 --baseline rules
.venv/bin/python -m matchev.evaluate --kind identity   --split test --cases 300 --baseline rules
.venv/bin/python -m matchev.evaluate --kind identity --cases 3 --size 300 --baseline splink --real-names   # real renames
.venv/bin/python -m matchev.public download leipzig-abt-buy      # real public data; `public.REGISTRY` says which sets train and which test
.venv/bin/python -m matchev.evaluate --dataset leipzig-abt-buy --baseline splink
.venv/bin/python -m matchev.evaluate --dataset deepmatcher-dirty-itunes-amazon --embed   # adds an embedding channel to blocking
```

| Module | What it does |
|---|---|
| `src/matchev/contract.py` | Validates requests and checks every guarantee in docs/api.md. No model. |
| `src/matchev/generate.py` | Synthetic record sets with known answers; families of mess; held-out families. |
| `src/matchev/block.py` | Field-agnostic candidate generation (TF-IDF, ids, amounts, optional embeddings) and blocking recall. |
| `src/matchev/solve.py` | Picks one consistent set of groups (integer program). |
| `src/matchev/baselines.py` | `rules` (exact amounts, ids and names) and `splink` (unsupervised Fellegi-Sunter on the same candidates). |
| `src/matchev/metrics.py` | Group P/R/F1, auto-accept at 99% precision, explanation accuracy (exact and type-level), ECE, per-family accuracy. |
| `src/matchev/public.py` | Real datasets as requests with ground truth, pinned by hash: which train and which test is `training_admitted`. |
| `src/matchev/gleif.py`, `chlink.py`, `usaspending.py` | Builders for GLEIF duplicates, GLEIF to Companies House, USAspending actions to contracts, and real renames. |
| `src/matchev/evaluate.py` | One deterministic run; writes `reports/phase0/*.json` with seed, generator version and commit. |
| `src/matchev/fast.py` | Record and group questions, the option-logit readout (MLX and torch), calibration, eval sets. |
| `src/matchev/train.py` | LoRA trainer (torchrun) for the judgment layer. |
| `src/matchev/api.py` | `match()` and `POST /v1/match`: all five layers, per-layer timings, code settling the easy bulk. |
| `src/matchev/scenarios.py` | The business scenarios and the `demo/` page. |
| `src/matchev/scale.py` | Speed at volume, per layer. |
| `src/matchev/external.py` | Jev and Claude measured in the judgment layer's place (measurement only, never training). |
| `cloud/` | Pod bundle, bootstrap and staged training run. |

## README visuals and the demo page

Every image is a screenshot of stored output; nothing is drawn by hand.

```sh
python -m matchev.scenarios page                       # demo/index.html: the business-scenarios page (GitHub Pages)
python demo/build_visuals.py                           # demo/visuals.html from reports/ (numbers computed, not typed)
PUPPETEER=<puppeteer-core ESM entry> node demo/shots.mjs   # docs/assets/readme/*-{light,dark}.png, needs Chrome
python demo/build_logo.py <IBMPlexMono-Medium.ttf>     # docs/assets/brand/logo-{light,dark}.svg, needs fonttools
```

Fonts in `demo/fonts/` are IBM Plex and Source Serif, under the SIL Open Font Licence (licence files alongside).
