# ds-aa-som-floods

Somalia riverine flood anticipatory-action trigger: analysis (notebooks, `scripts/`, Pages
site under `pages/`) and, since September 2026, the daily **monitoring pipeline**
(`src/monitoring/`, `pipelines/`, `.github/workflows/monitoring.yml`).

## The trigger (do not restate; read `src/constants.py`)

`TRIGGER_CONFIG` is the adopted mechanism: four river-season windows, one source and one rule
each. Gu (Mar–May) on Google Flood Hub, Deyr (Oct–Dec) on GloFAS; Juba needs 3 of 4 points over
their own return-period level on the same forecast day, Shabelle 2 of 3. Any window reaching its trigger
releases the allocation. Action reads leads 1–7 d on GloFAS and 1–5 d on Google (the days its live feed serves); readiness reads GloFAS
at leads 8–12 d for every window (`src/monitoring/config.py: READINESS_RULES`). Design pages:
`pages/trigger-single-model/summary.html` (summary) and `pages/trigger-single-model/` (analysis).

## Monitoring pipeline (runbook)

Daily GHA `monitoring.yml` at 10:00 UTC (13:00 EAT); step 1 waits for the day's own GloFAS issue on EWDS and a Google issue dated today, retrying every 15 min until 15:45 UTC (`WAIT_FOR_ISSUE_UNTIL_UTC`) before taking what exists. Four steps, all from repo root:

1. `pipelines/check_forecasts.py` — GloFAS operational ensemble at the 7 frozen cells
   (`src/monitoring/glofas_cells.json`) from EWDS, Google Flood Hub for the 7 gauges, written to
   blob `monitoring/forecasts/<date>.parquet` (dev), the store every later step reads. No database.
   Ends with `os._exit(0)` (cfgrib teardown segfault on Linux).
2. `pipelines/save_plots.py` — `evaluate.evaluate` + chart → blob
   `projects/ds-aa-som-floods/monitoring/{date}.png` (dev).
3. `pipelines/send_emails.py` — Listmonk via ocha-relay. Lists in `config.LISTMONK_LISTS`:
   Monday informational → id 103 (Pauline only); readiness/activation → id 127, the live
   consolidated list (HC, heads of agencies, clusters, task team) — **never send a test or
   simulated campaign to 127** (`config.LIVE_LIST_IDS`, enforced in `send_emails.py`);
   `TEST_EMAIL` → id 103 as well (Pauline only). List 126 (task team) is for dry runs on
   request. The old tagged lists 122/123/124 (`som:info`/`som:trigger`/`som:test`) are unused.
   Cadence: while a window is open, Monday informational + immediate on readiness/action.
   Activation is announced once per river and season (record on blob
   `monitoring/notified/{season}_{year}.json`, per river since 2026-12-14): a second river reaching
   its activation trigger gets its own email. Readiness is announced once per season, and not at all
   once an activation has been announced for either river; on the day itself an activation email for
   one river and the readiness email for the other can both go out.
   **When no window is open nothing is sent** (the pipeline still runs and the page still updates).
   Windows are open by calendar month (`config.MONITORING_OPEN_MONTHS`): Deyr September to
   January, Gu February to June, so Deyr monitoring starts in September. Only forecast days in the
   fitted season months count towards the rule (`src.constants.SEASONS`: Deyr October to December,
   Gu March to May); the buffer months are shown but cannot reach the trigger (since 2026-12-14).
4. `pipelines/export_monitoring_status.py` — `status.json` + `latest.png` to the orphan
   `monitoring-status` branch under `pages/monitoring/`; `deploy-pages.yml` (runs on `workflow_run` when the monitoring workflow completes)
   overlays them so <https://ocha-dap.github.io/ds-aa-som-floods/monitoring/> reads them.

Blob (container `projects`, dev, prefix `ds-aa-som-floods/`): raw GloFAS GRIB `raw/glofas/monitoring/`, raw Google
answer `raw/google/monitoring/`, processed rows `monitoring/forecasts/<date>.parquet`, evaluation
`monitoring/status/<date>.json`, chart `monitoring/<date>.png`. There is no database table.

Run modes (KB `infrastructure/email-testing.md`): `TEST_EMAIL`, `DRY_RUN` default **true**;
production needs repo vars `TEST_EMAIL=false`, `DRY_RUN=false`. `SIMULATE_TRIGGER=true` forces an
action activation (tags `[SIM]`; a real-list simulation additionally needs
`ALLOW_REAL_SIMULATION=true`). `MONITORING_DATE=YYYY-MM-DD` re-runs a day (Google always returns
its current forecast).

Secrets: org-level `DSCI_AZ_BLOB_DEV_SAS(_WRITE)`, `DSCI_AZ_DB_DEV_*`, `DSCI_LISTMONK_API_URL`
(mapped to `DSCI_LISTMONK_BASE_URL`), `DSCI_LISTMONK_API_USERNAME/KEY`; repo-level
`GOOGLE_API_KEY`, `CDSAPI_KEY`, `CDSAPI_URL` (= `https://ewds.climate.copernicus.eu/api`).

Local: `.env` (gitignored) with `GOOGLE_API_KEY`; DSCI_* and CDSAPI_* from the shell.
Dependencies for the runner are pinned in `requirements-monitoring.txt` (the analysis extras
in `pyproject.toml`, geoglows → hydrostats, do not build on a clean 3.12 runner).

### The GloFAS version guard — read before touching thresholds

The analysis fitted the Deyr levels on the **GloFAS v5** reanalysis. Until 2026-12-09 the
operational forecast on EWDS was **v4** and the pipeline read v4 forecasts against v4 levels.
On 2026-12-10 EWDS made v5 the operational forecast (first issue 2026-12-09) and moved v4 to
"Legacy versions"; the pipeline reads **v5 forecasts against v5 levels** since.
`GLOFAS_OPERATIONAL` (repo variable; default in `src/monitoring/config.py`, `glofas_v5`) selects
both the system version requested from EWDS and the climatology; v4 and v5 levels (plus the v4
readiness-band levels) are frozen in `src/monitoring/thresholds.json` by
`scripts/build_monitoring_thresholds.py`. `check_forecasts.py` fails (no email) when EWDS lists
the configured version under Legacy versions or the GRIB process ids
(`GLOFAS_EXPECTED_PROCESS_BY_VERSION`; v5: 42 / 147) change.
v4 runs ~2–2.5× v5 here; on v4 the adopted Deyr rules over-activate (envelope 1-in-1.9 vs 1-in-3.2)
and never register Deyr 2006/2023 on the Shabelle — see `pages/glofas-version/`.

### Switching GloFAS version

1. **Signal.** The daily run fails with "EWDS now lists version_X under Legacy versions" (or
   "GRIB process identifiers differ") the day ECMWF promotes a new version. Check the
   [CEMS versioning page](https://confluence.ecmwf.int/display/CEMS/GloFAS+versioning+system)
   and the EWDS form: a release can change the request keys (2026-12-10: `system_version` named
   instead of `operational`, `forcing` and `timespan` required, `hydrological_model` removed,
   variable renamed, leads cut to 15 days), so `etl.glofas_request` may need editing.
2. **Switch.** The new version needs its own levels in `thresholds.json`, its entry in
   `GLOFAS_REANALYSIS_VERSION`, and the repo variable (or the default) `GLOFAS_OPERATIONAL`.
   Levels, readiness, chart, page and emails all follow it.
3. **Pin.** Put the GRIB process ids of the first issue under the new version in
   `GLOFAS_EXPECTED_PROCESS_BY_VERSION` (while `None` the run prints the ids it sees instead of
   checking them).
4. **State after the v4 to v5 switch of 2026-12-10.** `pages/glofas-version/` describes the v4
   period. The stored days up to 2026-12-09 are v4 rows read against v4 levels (`model_version`
   in each day's parquet). The replay build (`scripts/build_monitoring_replay_page.py`) reads the
   v4 archive and refuses to run on v5 until its guard is updated. EWDS serves a v5 reforecast
   since 2026-12-10 (hindcast years 2005 to 2025, leads 1 to 46 days); the lead-time bias on v5
   has not been measured. EWDS had no v4 forecast after the issue of 2026-12-08 on 2026-12-10.

### Live-feed caveats

- **Google's model change of 2026-11-30.** The Flood Forecasting API moved to a new model: the `hybas_`
  ids return 404, the same basins are served as `subhybas_<number>` (`etl.live_gauge_id`; `src/constants.py`
  keeps the `hybas_` ids for the earlier stores). The pipeline reads Google against the
  `google_grrr_2026_11` rows of `thresholds.json`: the new model's own reanalysis at those ids, seasonal
  maxima 1999 to 2023 (Gu March to May, Deyr October to December), refit with
  `scripts/build_monitoring_thresholds.py --source google_grrr_2026_11` after
  `scripts/google_model_update.py fetch`. Gu runs at Juba 1-in-5 and Shabelle 1-in-6 (Juba moved from 1-in-7 on 2026-12-07; 1-in-5 to 1-in-8 reach the same Gu seasons): reached in 2016,
  2018, 2020 and 2023 in 1999 to 2023 (4 of 25, return period 6.5 years, as the earlier model gave with
  2013, 2016, 2018, 2020), and on the Juba in Gu 2024, after the fit years. The summary, trigger, data-source review and monitoring-replay pages were rebuilt on the new
  model on 2026-12-04 (`scripts/page_additions/README.md` has the order). Return periods count season
  activations: a year reached in both Gu and Deyr counts as two (8 in 25 years, 1-in-3.2). Severe coverage is counted the same way, in seasons and not years (decided 2026-12-08): all 8 severe seasons of 1999 to 2023. Deyr 2020 on the Shabelle is not counted as severe (decided 2026-12-09, `NOT_SEVERE` in `src/constants.py`; it stays a flood season); the searches take the pairs from `envelope_search.benchmark_seasons_from_gauges`. `GOOGLE_PAUSED` in
  `src/monitoring/config.py` stops the Google fetch; the run then stops with an error on a day a window
  that reads Google is open.
- Dollow's Google point is the Juba main-stem gauge `hybas_1121039440` (since 2026-09-15). The
  design's gauge `hybas_1121038740` is the Dawa branch and is **not in the Flood Hub API** (404).
  The Gu levels for Dollow in `src/monitoring/thresholds.json` are fitted on the main-stem gauge's
  retrospective, and the processed Google tables on blob carry that gauge since 2026-09-15. The trigger
  pages (feat/multisource-trigger) still show the old gauge's Dollow numbers until they are rebuilt.
- **Google points (2026-12-09).** Each trigger station reads the main-river Google point closest to its
  SWALIM gauge among those the API serves (`grrr_gauge_id` in `src/constants.py`; distances in the
  `Station` docstring). Luuq, Bardheere, Bualle, Bulo Burti and Jowhar moved that day from the basin
  containing the GloFAS cell centre; Dollow and Belet Weyne were already the closest. After changing a
  point: `scripts/google_model_update.py fetch`, copy the two `*_google_grrr_2026_11.parquet` tables into
  the checkout's own `data/processed/`, refit with `scripts/build_monitoring_thresholds.py --source
  google_grrr_2026_11`, and rebuild the pages. The earlier model's tables (`*_google_grrr.parquet`) and
  `src/monitoring/google_hindsight_seed.json` (22 November to 2 December 2026) are at the earlier points.
- Google's live horizon is issue−2 … issue+5 days, so the action leg reads Google at leads 1–5. (One issue,
  9 December 2026 09:29 UTC, ran issue−1 … issue+6.)
- SWALIM moderate flood risk alerts (readiness) are **not automated**; emails and the page point
  readers to FAO SWALIM.

## Conventions

- Feature branches → PR to `main`; `feat/multisource-trigger` is Pauline's shared branch (fast
  forward only). Schedules only fire from `main`.
- `data/` is gitignored; `scripts/restore_from_blob.py` restores the processed layer needed by
  the threshold and page builders.
- Pages: one site, landing page `pages/index.html` with a card per product; nested pages link
  back via the hero crumb. Palette in `src/constants.py`; site CSS `pages/assets/site.css`.
- `pages/monitoring-replay/` (the monitoring page re-run on the eight seasons the trigger reaches on its
  record) is generated from `pages/monitoring/index.html` and the pipeline's own evaluate/plot code by
  `scripts/build_monitoring_replay_page.py build`, from the GloFAS v4 reforecast and, in Gu, Google's archived
  forecasts. It goes stale when the monitoring page, the trigger config or `thresholds.json` change: re-run
  `build`, which stops if the monitoring page's wording has moved or `GLOFAS_OPERATIONAL` is no longer v4.
