"""Step 1 of the daily run: fetch today's forecasts and store them.

- GloFAS operational ensemble at the seven trigger points (EWDS), with the
  system-version guard: the run fails if EWDS lists the version the pipeline
  reads (config.GLOFAS_OPERATIONAL) under Legacy versions or the GRIB process
  identifiers changed, unless ALLOW_VERSION_MISMATCH=true. Applying one
  version's thresholds to another version's forecast would be wrong, so
  failing loudly is the safe default.
- Google Flood Hub at the seven trigger points (Dollow reads the Juba
  main-stem gauge hybas_1121039440 since 2026-09-15; the design's Dawa-branch
  gauge is not in the operational feed). Since Google's model change of
  2026-11-30 the gauges are read as subhybas_<number> (etl.live_gauge_id)
  against levels fitted on the new model. config.GOOGLE_PAUSED stops the
  fetch; the run then stops with an error on a day a window that reads Google
  is open.

Rows are written to blob as monitoring/forecasts/<date>.parquet (dev), the store the later steps read.
MONITORING_DATE (YYYY-MM-DD) overrides today for re-runs; Google always
returns its current forecast, so a re-run for a past date carries today's
Google issue and is labelled as such by issued_time.
"""

import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
load_dotenv(Path(__file__).resolve().parents[1] / ".env")

import pandas as pd  # noqa: E402

from src.monitoring import config as cfg  # noqa: E402
from src.monitoring import etl  # noqa: E402
from src.monitoring.flags import env_flag  # noqa: E402


def _deadline(monitoring_date):
    """WAIT_FOR_ISSUE_UNTIL_UTC as HH:MM (or HH) on the monitoring day, default 15:45 UTC."""
    raw = os.getenv("WAIT_FOR_ISSUE_UNTIL_UTC", "15:45").strip()
    hh, _, mm = raw.partition(":")
    return datetime(monitoring_date.year, monitoring_date.month, monitoring_date.day,
                    int(hh), int(mm or 0), tzinfo=timezone.utc)


def fetch_todays_forecasts(monitoring_date):
    """Fetch both sources, waiting for the day's own issues.

    GloFAS: ask EWDS for the monitoring day's issue; Google: accept the latest issue only
    once it is dated the monitoring day. While either is missing, retry every 15 minutes
    until the deadline, then take what exists (previous GloFAS issue, latest Google issue).
    Runs for a past date do not wait."""
    deadline = _deadline(monitoring_date)
    glofas = google = None
    if cfg.GOOGLE_PAUSED:
        print("  Google Flood Hub is paused (config.GOOGLE_PAUSED): not fetched")
        google = (pd.DataFrame(), {"n_gauges": 0, "missing": list(etl.ALL_TRIGGER_STATIONS), "not_served": []})
    attempt = 0   # each retry asks EWDS with a slightly different area, so a cached partial product is not served again
    while True:
        now = datetime.now(timezone.utc)
        waiting = monitoring_date == now.date() and now < deadline
        if glofas is None:
            try:
                glofas = etl.fetch_glofas(monitoring_date, max_days_back=0, attempt=attempt)
            except RuntimeError as exc:
                if not waiting:
                    # past the deadline (or a re-run for the day): one fresh request first, so a
                    # cached partial product is not what decides the fallback
                    try:
                        glofas = etl.fetch_glofas(monitoring_date, max_days_back=0, attempt=attempt + 1)
                    except RuntimeError:
                        print(f"  {monitoring_date} GloFAS issue not on EWDS ({str(exc)[:80]}); taking the previous issue")
                        glofas = etl.fetch_glofas(monitoring_date, max_days_back=1, attempt=attempt + 1)
            attempt += 1
        if google is None:
            try:
                df_g, gmeta = etl.fetch_google(monitoring_date)
            except Exception as exc:  # a Google outage must not stop the GloFAS reading
                # the request URL carries the API key, so a connection error is named by type only
                detail = f": {str(exc)[:80]}" if type(exc).__name__ in ("HTTPError", "RuntimeError") else ""
                print(f"  Google Flood Hub request failed ({type(exc).__name__}{detail}); "
                      + ("checked again at the next wait" if waiting else "taking no Google data"))
                df_g = pd.DataFrame()
                gmeta = {"n_gauges": 0, "missing": list(etl.ALL_TRIGGER_STATIONS), "not_served": [],
                         "error": type(exc).__name__}
            latest = pd.to_datetime(df_g.issued_time).max().date() if len(df_g) else None
            if latest is not None and latest >= monitoring_date or not waiting:
                if latest is not None and latest < monitoring_date:
                    print(f"  Google's latest issue is {latest}; taking it")
                google = (df_g, gmeta)
        if glofas is not None and google is not None:
            return glofas, google
        missing = " and ".join(n for n, v in (("GloFAS", glofas), ("Google", google)) if v is None)
        # the last wait ends at the deadline: a full 15 minutes from 15:44 UTC would run into the job limit
        pause = min(900, max(1, (deadline - datetime.now(timezone.utc)).total_seconds() + 1))
        print(f"  {now:%H:%M} UTC: today's {missing} issue not out yet; retrying in {pause / 60:.0f} min, until {deadline:%H:%M} UTC")
        time.sleep(pause)


def main():
    monitoring_date = etl.monitoring_date_from_env()
    dry_run = env_flag("DRY_RUN", True)
    print(f"monitoring date {monitoring_date}; operational GloFAS assumed {cfg.GLOFAS_OPERATIONAL}")

    if cfg.GOOGLE_PAUSED:
        blind = [cfg.WINDOW_TITLE[w] for w in cfg.WINDOWS
                 if cfg.ACTION_RULES[w]["source"] == "google"
                 and monitoring_date.month in cfg.MONITORING_OPEN_MONTHS[w[1]]]
        if blind:
            raise SystemExit("ERROR: Google Flood Hub is paused (config.GOOGLE_PAUSED) and the open window(s) "
                             f"{', '.join(blind)} read Google. Set GOOGLE_PAUSED to False to monitor them.")

    version = etl.check_glofas_version()
    print(f"EWDS operational versions: {version['operational_versions']}; legacy versions: {version['legacy_versions']}")
    if version["retired"]:
        msg = (f"EWDS now lists {version['configured']} under Legacy versions: the operational "
               f"forecast has moved on from {cfg.GLOFAS_OPERATIONAL} "
               "(runbook: CLAUDE.md, 'Switching GloFAS version').")
        if not env_flag("ALLOW_VERSION_MISMATCH", False):
            raise SystemExit("ERROR: " + msg)
        print("WARNING: " + msg)

    print("fetching GloFAS and Google Flood Hub ...")
    (df_glofas, meta), (df_google, gmeta) = fetch_todays_forecasts(monitoring_date)
    print(f"  issue {meta['issue_date']} ({meta['days_back']} d back), {len(df_glofas)} rows, "
          f"process ids {meta['process_ids']}, expected {cfg.GLOFAS_EXPECTED_PROCESS}")
    if cfg.GLOFAS_EXPECTED_PROCESS is None:
        print(f"  NOTE: process ids are not pinned for {cfg.GLOFAS_OPERATIONAL}; pin "
              f"{meta['process_ids']} in config.GLOFAS_EXPECTED_PROCESS_BY_VERSION once confirmed")
    if not meta["version_ok"]:
        msg = ("GRIB process identifiers differ from the expected operational system; "
               "the GloFAS version may have changed.")
        if not env_flag("ALLOW_VERSION_MISMATCH", False):
            raise SystemExit("ERROR: " + msg)
        print("WARNING: " + msg)

    print(f"  {gmeta['n_gauges']} gauges, {len(df_google)} rows; missing: {gmeta['missing']}")

    df = pd.concat([df_glofas, df_google], ignore_index=True)
    if dry_run:
        print(f"DRY_RUN: not writing {len(df)} rows")
    else:
        n = etl.save_rows(df, monitoring_date)
        print(f"wrote {n} rows to blob {etl.forecasts_blob(monitoring_date)}")


if __name__ == "__main__":
    main()
    # cfgrib/eccodes can segfault during interpreter teardown on Linux; all
    # work is done and flushed by here.
    sys.stdout.flush()
    os._exit(0)
