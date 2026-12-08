# AGENTS.md — notes for an AI coding agent

This file is a handoff for an AI agent (or developer) cloning this repo to work
on it. Read it before changing the demo or the models.

## What this project is

EVSEL Phase 1: a CPU-only screening pipeline that maps a SMILES string to
measured public toxicity endpoints and combines them into a documented,
**unvalidated composite screening index**.

There is a working local web demo (`teratogen-screen demo`) that runs the saved
models offline. The most likely task is **upgrading the UI without changing the
prediction semantics**.

## Read these first

- `README.md` — overview, scope, setup, exact reproduction commands.
- `reports/demo_guide.md` — live-presentation walkthrough and likely questions.
- `reports/benchmarks.md` — all 9 endpoints / 27 model-endpoint pairs, splits,
  verification, sensitivity, SHAP, caveats.
- `reports/results.md` and `reports/screening_results.md` — measured results and
  limitations.
- `baseline/results/benchmarks_all.csv` — flat 27-row benchmark table consumed
  by the demo.

## Setup and run

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r baseline\requirements.txt
Set-Location baseline
..\.venv\Scripts\python.exe -m pip install -e .
Set-Location ..
.\run_demo.bat
```

The browser opens at `http://127.0.0.1:8000`. Useful flags:
`--port 8010`, `--no-browser`, `--host`, `--regulatory <path>`.

Saved models, processed data and results are committed, so **do not retrain**
just to run or restyle the demo.

## Where the UI lives

The whole page is the `HTML` string in
`baseline/src/teratogen_screen/demo.py`. It contains inline CSS and vanilla JS
(no framework, no CDN, no build step).

### Section navigation

The page is split into four tab-switched sections. The tablist sits directly
under the header; tabs are real `<button role="tab">` with `aria-selected` and
arrow/Home/End key navigation.

| Tab | Panel id | Holds |
|-----|----------|-------|
| Screen | `#panel-screen` | hero + input panel (`#score-form`) |
| Result | `#panel-result` | at-a-glance, result panel (`#result`), structure panel |
| Evidence | `#panel-evidence` | benchmark evidence card + held-out table |
| Why this exists | `#panel-why` | SDG 5 section |

`setSection(name)` toggles `.is-active`, keeps `aria-selected` and `tabIndex` in
step, and starts/stops the molecule loop. `runScore({navigate: true})` switches
to Result, so submitting the form never needs a second click; the auto-score on
first load deliberately passes no flag and leaves you on Screen.

**One transition only.** `@keyframes sectionIn` — 220ms, opacity 0→1 plus
`translateY(6px)`→0, ease-out, applied to the incoming section. Do not add a
second animation style; there is exactly one `@keyframes` in the file and it
should stay that way. Under `prefers-reduced-motion: reduce` sections switch
instantly and the molecule does not auto-rotate.

Design language (reuse verbatim, do not replace with a dark theme): `--paper`
`#f4f0e6`, `--card` `#fffdf8`, `--ink` `#14232b`, `--teal` `#0d766e`, `--coral`
`#bc5424`, `--amber` `#a96d16`, `--radius` 18px, Georgia for headings and
compound names, Segoe UI body, Consolas for SMILES. Card hover shifts
`border-color` to the teal and deepens the shadow — no transform or scale. The
composite index renders at its final value immediately and is never animated.

Options for an upgrade:

1. Edit the `HTML` string in place (smallest change).
2. Move HTML/CSS/JS into `baseline/src/teratogen_screen/static/` and serve those
   files from `make_handler` / `DemoHandler` (keep it stdlib-only and offline).
3. Replace the frontend entirely, but keep calling the JSON API unchanged.

If you split files, remember the demo must still run offline via
`teratogen-screen demo` with no npm/Vite/Flask dependency.

## API contract (keep this stable)

The server is `http.server.ThreadingHTTPServer`; no Flask/FastAPI.

- `GET /` — the single-page UI.
- `GET /api/health` — `{ok, endpoints, models_loaded, examples, disclaimer}`.
- `GET /api/examples` — `{examples: [{name, smiles}]}` from
  `baseline/examples/example_input.csv`.
- `GET /api/benchmarks` — `{benchmarks: [...]}` selected model per endpoint,
  read from `baseline/results/benchmarks_all.csv`.
- `POST /api/predict` with `{"smiles": "...", "name": "..."}`.
- `POST /api/structure` with `{"smiles": "..."}` — display-only 3D geometry.

Prediction response (abridged):

```json
{
  "ok": true,
  "valid": true,
  "input": {"name": "genistein", "smiles": "...", "standardized": "..."},
  "score": {
    "index": 0.764,
    "band": "high",
    "driver": "endocrine",
    "available_components": 4,
    "total_components": 4
  },
  "components": [
    {"key": "endocrine", "label": "Endocrine", "weight": 0.35,
     "value": 0.984, "detail": "...", "in_index": true}
  ],
  "endpoints": [
    {"key": "NR-ER", "label": "Estrogen receptor (NR-ER)",
     "group": "Core endocrine", "task": "binary", "value": 0.984,
     "threshold": 0.5, "call": "active", "model": "xgboost",
     "note": "...", "evidence": {"test_ap": 0.47, "test_roc_auc": 0.75,
     "test_n": 720, "prevalence": 0.158}}
  ],
  "regulatory": {"matched": true, "rfd": 0.05, "authority": "US EPA IRIS", "...": "..."},
  "missing_modules": [],
  "disclaimer": "..."
}
```

For an invalid SMILES the server returns HTTP 200 with `valid: false`, `score`
values `null`, `band: "unknown"`, and every endpoint `call: "unknown"`. It must
never return a numeric prediction for an unparseable structure.

Note that `threshold`, `model` and `evidence` are model metadata and are still
populated on an invalid row. The UI deliberately blanks them too, so a rejected
structure shows no digits anywhere — thresholds beside a rejected input invite
the misreading the guardrails exist to prevent.

### `POST /api/structure` — display geometry only

```json
{
  "ok": true,
  "valid": true,
  "atoms": [{"element": "C", "x": 0.0, "y": 0.0, "z": 0.0}],
  "bonds": [{"a": 0, "b": 1, "order": 1}],
  "fallback_svg": null
}
```

`_structure_payload` builds it: `MolFromSmiles` → `AddHs` → `EmbedMolecule`
(ETKDGv3, `randomSeed = STRUCTURE_SEED`, one retry with `useRandomCoords`) →
`MMFFOptimizeMolecule` → kekulise → conformer coordinates centred on the
centroid. If embedding fails it returns a 2D `rdMolDraw2D` depiction in
`fallback_svg` with `atoms` and `bonds` empty. Coordinates are never
fabricated. An invalid SMILES returns `valid: false` and renders nothing.

**This geometry is presentation only.** It is not an input to any model, it
carries no prediction, and the helper cannot reach `fusion.score_frame` —
`score_frame` is called in exactly one place, `DemoScorer.score`. Keep it that
way. All seven bundled examples currently embed in 3D; none hit the fallback.

**Do not add atom-level attribution.** Hovering an atom labels that atom's
element and nothing more. Hovering an endpoint row must not touch the molecule:
there is no defensible atom-level attribution anywhere in this pipeline and
implying one would be a false scientific claim.

### Canvas renderer pitfalls (learned the hard way)

The viewer is hand-written canvas 2D — perspective projection, painter's
algorithm depth sort, a per-atom radial gradient, and depth lightening toward
the paper background. Two bugs bit here; both are fixed, do not reintroduce
them:

- **`mix()` returns `rgb(...)`, and its output is fed back into itself.**
  `hexToRgb` must parse `rgb()` as well as hex. An earlier version parsed hex
  only, so every sphere highlight, every sphere shadow and every bond stroke
  became `rgb(NaN,...)`. A real canvas throws `SyntaxError` from
  `addColorStop` on that, so the molecule did not render at all.
- **A mock 2D context will happily accept an invalid colour.** If you test the
  renderer with a stub, validate colour strings in the stub, or it will pass
  while the real page throws every frame.
- **`molFit` must be rotation-independent.** The camera pullback accounts for
  the molecule's own radius (`CAMERA = 9 + span`) and the span excludes hidden
  hydrogens, so the model does not rescale as it spins. Call `molFit()` when
  the hydrogen toggle changes.

## Prediction path — do not fork it

`DemoScorer.score` calls `fusion.score_frame(...)`, which is the **same function**
used by the batch `screen` command. If you need new fields, add them in
`score_frame` and both paths stay consistent.

- Core models: `baseline/models/<assay>/selected.joblib` via
  `modeling.predict_dataframe`.
- Extended models: `baseline/models/modules/<endpoint>/selected.joblib` via
  `extended.predict_bundle`.
- Fusion, bands, driver, components: `fusion.add_fusion` / `fusion.score_frame`.
- RfD context: `reports/regulatory_context.csv` via
  `fusion.merge_regulatory_context` (context only).

If you change any prediction code, verify consistency:

```powershell
Set-Location baseline
..\.venv\Scripts\teratogen-screen.exe screen --input examples\example_input.csv `
  --output results\screening.csv --regulatory ..\reports\regulatory_context.csv
..\.venv\Scripts\teratogen-screen.exe verify
```

Genistein should still score index `0.764`, band `high`, driver `endocrine`.

## Guardrails (frozen — do not weaken in a redesign)

- **Composite index is not a risk score.** It is unitless, not a probability,
  and not a validated female-specific or pregnancy-risk score.
- A low index is **not evidence of safety**.
- **TERATOSCORE is a zebrafish 144 hpf proxy**, not human teratogenicity.
- **BCF is fish log10 bioconcentration** (L/kg), not human body burden/PBPK.
- **CYP inhibition and CYP3A4 substrate stay separate**; never merge or
  relabel substrate as inhibition.
- RfD/NOAEL values are **external context only**; never compare the unitless
  index numerically with an RfD or present it as a safe dose.
- Invalid SMILES are rejected before scoring — never silently impute or score.
- Keep the disclaimer visible on any prediction view.

Keep the wording in `fusion.DISCLAIMER`, the per-endpoint `note` fields, and the
`reports/` caveats intact unless the project owner asks for a change.

## Known honest limitations (surface them, don't hide them)

- Thalidomide scores low (`0.119`, band `low`) despite being a known human
  teratogen — the zebrafish proxy cannot represent all human mechanisms. This is
  a deliberate, visible failure case.
- PR is weak: 39 test compounds, 10 positive, test AP ~0.30.
- CYP3A4 substrate is moderate: test AP ~0.58.
- No validated human/mammalian DART dataset and no sex-specific/pregnancy
  outcome dataset were available in this workspace.

## Conventions

- Windows/PowerShell is the primary environment; Python 3.10+ (tested on 3.12).
- CPU-only, offline, stdlib-only for the demo server; no CDN or external assets.
- Model/data paths are relative to `baseline/` when running the CLI.
- `teratogen-screen` is the console entry point; equivalent module path is
  `python -m teratogen_screen` if installed editable.
- Do not commit `.venv/` or `upstream/` (already in `.gitignore`).

## Quick UI checklist before you push

1. `teratogen-screen demo --no-browser --port 8766` starts.
2. Page auto-loads genistein with index `0.764`, band `high`, driver
   `endocrine`, and leaves you on the Screen tab.
3. All four tabs switch, exactly one panel active at a time; arrow keys move
   between tabs.
4. Submitting the form switches to Result on its own.
5. Try `not_a_smiles` → rejected, no numeric score, calls `unknown`, and no
   digits anywhere in the result panel.
6. The nine endpoint rows, the separate substrate card, and the held-out test
   evidence all still render.
7. Disclaimer is visible in the result view.
8. The structure renders as shaded spheres (a radial gradient per atom, not
   flat circles), distant atoms lighter than near ones, and hovering an atom
   labels its element. Check the browser console is clean — a colour bug here
   throws on every frame.
9. Thalidomide scores `0.119` / `low` and raises its failure callout.
10. `reports/benchmarks.md` numbers still match `results/benchmarks_all.csv`.
