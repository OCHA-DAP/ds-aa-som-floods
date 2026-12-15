# Trigger-page additions (2026-09-07)

Generators for the sections added to `pages/trigger-single-model/index.html` on 7 September 2026.
Run from this directory with the repo venv (`../../.venv/Scripts/python.exe`), in this order:

1. `metrics_build.py` -> `metrics.json`, `metrics_tables.html`, `figs/l_roc.png` (skill scores, ROC, AUC)
2. `station_metrics.py` -> `station_metrics.json`, `station_metrics_table.html`
3. `model_timeline_all.py` -> `model_timeline_all.json`, `figs/l_years_<season>_<river>.png`
4. `obs_trigger.py` -> `obs_fallback.json`, `obs_fallback_table.html`, `figs/l_obs_fallback.png`
5. `page_assemble.py` (inserts or replaces the four sections between HTML comment markers; moves the
   station-level studies once) then `toc_inject.py` (ids on every h2 and the contents list).

`swalim_station_parse.py` extracts the per-gauge readings from the bulletin texts
(`swalim_station_records.csv`, not in git) and `swalim_station_timeline.py` draws the
station-level charts; when the csv is absent it reads `swalim_station_steps.json`, the saved
per-station record of SWALIM's steps. `swalim_timeline.py` and `swalim_window.py` draw the
river-level SWALIM charts (SWALIM bulletin dates hand-read; model, forecast and gauge dates
computed from `somlib`). `trigger_detail.py` writes `trigger_detail.json` (activation dates and
points over, per SWALIM-matched season) and `gu2024_issue.json` holds the Gu 2024 operational
replay; `swalim_section.py` writes the SWALIM section of the trigger page from these and checks
the gauge dates in its narrative cells against `somlib.gauge_crossings`. Run `toc_inject.py`
after it. `lead_band_design.py` scores the design rule by lead band on the two processed GloFAS
v4 tables (leads 1-7 and 8-12, 2003-2023) for the summary page.
`ensemble_agreement_figs.py`, with `scripts/prob_sweep.py`, makes the figures and the years table for
`pages/ensemble-agreement/`. `swalim_seasons.json` is the per-season SWALIM flood-risk level record
(2006-2023) that `summary_page.py` reads for the SWALIM readiness route (alerts counted in
two-gauge flood seasons only).
`somlib.py` holds the shared conventions: local parquet under `data/processed/`, the two-gauge
benchmark as `scripts/envelope_search.py` computes it (levels fitted 2000-2023), activation dates
by flow day and by forecast issue date. Intermediate JSON/HTML land next to the scripts.

The data under `data/processed/` is not in git. When running from a worktree without it, set
`SOM_DATA_REPO` to a checkout that has the data (the scripts read only; they write figures and
JSON next to themselves and into `pages/trigger-single-model/`).

`explain_pass.py` fills the explanation gaps the flow audit found (acronyms expanded at
first use, the envelope defined, issue date against valid day). `deai_pass.py`,
`deai_pass2.py` and `deai_pass3.py` are one-off prose passes (em dashes to
colons or commas, figurative phrasing removed). They are asserted and idempotent: rerunning
reports every pair as already applied.

## Rebuild on Google's November 2026 model (2026-12-04)

The Gu windows read `google_grrr_2026_11` (processed tables written locally by
`scripts/google_model_update.py fetch`; set `SOM_DATA_REPO` when running from a worktree). Return
periods count season activations: a year reached in both Gu and Deyr counts as two. After the
generators above, run, in this order:

1. `gu2024_issue.py` (Gu 2024 on the archived operational GloFAS v4 forecasts, at the configured rule;
   it reads `data/glofas/raw/forecast_gu2024/*.nc`, fetched from EWDS by `scripts/download_gu2024_forecast.py`)
   and `trigger_detail.py` (also writes `gu2024_trigger.json`, Gu 2024 on Google's record).
2. `search_ties.py` -> `search_ties.json`: the window search (`scripts/model_selection.py`, season
   activations, thresholds 1-in-3 to 1-in-10) for the adopted, all-provider and no-Google sets.
3. `model_compare_dump.py` -> `model_compare.json`: tail ratios and per-gauge event matching, taken from
   `scripts/build_multisource_variant.py` run up to its figures. For the figures, `trigger.json` and
   `selection_detail.json`, run that builder with `SOM_TRIGGER_OUT` set to a scratch folder and copy
   them into `pages/trigger-single-model/` (the builder must not write the hand-edited page).
4. `activation_impact_update.py`, `index_config_update.py`, `index_search_update.py`, `wording_pass.py` (no "caught", no first person, no dashes), `toc_inject.py`,
   then `summary_page.py`.

The order matters: `index_config_update.py` must run before `index_search_update.py`. The other inputs
(GloFAS tables, gauge levels) load from the dev blob; the monitoring replay reads `data/processed` only
(`scripts/restore_from_blob.py`). `scripts/build_summary_page.py` rebuilds `pages/summary/`; its exposure
map needs the database and is kept as drawn when the database cannot be reached.

`index_config_update.py` leaves a dated note on the parts not recomputed: the backtest and
tuning-surface figures (no generator in the repo), the crossing-spacing text and the two carried-over
studies.

Google's forecast archive is read as its live feed serves it (`scripts/google_archive.py`): the archive's
lead k of issue I describes day I + k - 1, and the replays read days 1 to 5 after the day of issue.
