"""Fetch the operational forecasts at the seven trigger points and keep them.

Two products, one long table per day on blob (monitoring/forecasts/<date>.parquet):

- GloFAS operational ensemble (EWDS cems-glofas-forecast, the system version
  of config.GLOFAS_OPERATIONAL, perturbed members, days 1-12) at the frozen river cells
  in glofas_cells.json. Stored per (station, valid day) as the ensemble
  median plus spread; the median is what the trigger reads.
- Google Flood Hub (Flood Forecasting API, gauges:queryGaugeForecasts) at the
  seven HYBAS gauges (subhybas_ ids since 2026-11-30); deterministic daily values, latest issue per gauge.

Lead labelling follows each product's own convention, exactly as the
backtest did: GloFAS "day n" (leadtime_days = n) describes calendar day
issue+(n-1); Google leadtime_days = valid day - issue day (the API returns
two days of hindsight, leads -2 and -1, which are kept for the chart).

ocha_stratus reads the blob credentials at import time, so load_dotenv() runs
first in every entry point that imports this module.
"""

import io
import json
import os
import re
import tempfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import xarray as xr

import ocha_stratus as stratus
from src.constants import ALL_TRIGGER_STATIONS, STATIONS
from src.datasources.glofas import EWDS_URL, _client
from src.monitoring import config as cfg

HERE = Path(__file__).resolve().parent
CELLS = json.loads((HERE / "glofas_cells.json").read_text())["cells"]
GOOGLE_API = "https://floodforecasting.googleapis.com/v1"
# Since Google's model upgrade of 2026-11-30 the API serves the same HydroBASINS basins under
# "subhybas_<number>"; the "hybas_<number>" ids return 404. src/constants.py keeps the hybas_ ids,
# which the analysis code uses to read the earlier reanalysis and reforecast stores.
GOOGLE_MODEL_LABEL = "google 2026-11 model (Flood Hub API)"
GOOGLE_TIMEOUT = 90

# One box covering the seven cells (N, W, S, E); EWDS cost depends on the
# time dimensions, not the area, so one request serves every station.
FORECAST_AREA = [4.9, 41.9, 1.1, 45.7]


def glofas_raw_blob(monitoring_date):
    return f"{cfg.PROJECT_PREFIX}/raw/glofas/monitoring/glofas_forecast_{monitoring_date}.grib"


def google_raw_blob(monitoring_date):
    return f"{cfg.PROJECT_PREFIX}/raw/google/monitoring/google_forecast_{monitoring_date}.json"


def season_year(monitoring_date, season):
    """The year a season belongs to. Deyr runs September to January, so a January day
    belongs to the Deyr of the previous calendar year."""
    return monitoring_date.year - 1 if (season == "deyr" and monitoring_date.month == 1) else monitoring_date.year


def notified_blob(season, year):
    """What has already been emailed this season: activation once per river, readiness once.

    {"action": "2026-10-15", "rivers": {"juba": {"action": "2026-10-15"}}, "readiness": "..."}:
    the top-level date of a leg is the first day it was announced in the season (the page banner
    reads it; for readiness it is the whole record); "rivers" holds the day each river's
    activation was announced (since 2026-12-14). A record written before that has only the date:
    announced_rivers reads the rivers from the stored evaluation of the day."""
    return f"{cfg.PROJECT_PREFIX}/monitoring/notified/{season}_{year}.json"


def load_notified(season, year):
    from azure.core.exceptions import ResourceNotFoundError

    try:
        raw = _container().get_blob_client(notified_blob(season, year)).download_blob().readall()
    except ResourceNotFoundError:
        return {}
    return json.loads(raw)


NOTIFIED_LEGS = ("action", "readiness")


def announced_rivers(state, leg, status_loader=None, fallback=True):
    """{river: day} of the rivers whose `leg` (activation; readiness is not kept by river) has been announced this season.

    A record written before the per-river record has only the season's date for the leg: the
    rivers are then those whose leg was reached in the stored evaluation of that day. If that
    evaluation is missing or names no river, every river counts as announced (fallback=True, the
    email step: an email is never sent twice) or none is named (fallback=False: the page, and
    what is written back to the record). An error reading the evaluation is raised."""
    from src.constants import TRIGGER_STATIONS

    rivers = {r: v[leg] for r, v in state.get("rivers", {}).items() if v.get(leg)}
    if rivers or not state.get(leg):
        return rivers
    day = state[leg]
    st = (status_loader or load_status)(day)
    hit = [st["windows"][k]["river"] for k in st.get(f"{leg}_windows", [])] if st else []
    if not hit:
        print(f"  warning: the stored evaluation of {day} names no river for the {leg} announced that day")
    return {r: day for r in (hit or (TRIGGER_STATIONS if fallback else []))}


def with_rivers(state, status_loader=None):
    """The record in its per-river form (a copy). An older record gets the rivers its stored
    evaluation names; a leg whose rivers cannot be read stays as it is, with its date only."""
    out = {k: v for k, v in state.items() if k != "rivers"}
    out["rivers"] = {r: dict(v) for r, v in state.get("rivers", {}).items()}
    for river, day in announced_rivers(state, "action", status_loader, fallback=False).items():
        out["rivers"].setdefault(river, {})["action"] = day
    return out


def record_notified(season, year, leg, monitoring_date, rivers=()):
    """Record that `leg` was announced on the monitoring day; for activation, for `rivers`."""
    state = with_rivers(load_notified(season, year))
    state.setdefault(leg, str(monitoring_date))
    for river in rivers:
        state["rivers"].setdefault(river, {}).setdefault(leg, str(monitoring_date))
    _container(write=True).upload_blob(notified_blob(season, year),
                                       json.dumps(state, indent=1).encode(), overwrite=True)
    return state


def forecasts_blob(monitoring_date):
    """Processed rows of both sources for one monitoring day (same columns as the DB table)."""
    return f"{cfg.PROJECT_PREFIX}/monitoring/forecasts/{monitoring_date}.parquet"


def status_blob(monitoring_date):
    """The evaluation result (status.json content) for one monitoring day."""
    return f"{cfg.PROJECT_PREFIX}/monitoring/status/{monitoring_date}.json"


def _container(write=False):
    return stratus.get_container_client("projects", cfg.BLOB_STAGE, write=write)


# ----------------------------------------------------------------- GloFAS
def glofas_request(issue_date, attempt=0):
    """The EWDS request for one issue. `attempt` nudges the east edge of the area by a
    thousandth of a degree per retry: EWDS caches the product it built for a request, and
    an issue fetched while EWDS was still publishing it (12 of 51 members, 2026-10-12) is
    served back unchanged to every identical request for hours. A different area means a
    fresh product; the nudge is far smaller than a cell, so the same cells are returned.

    The keys are those of the EWDS form since 2026-12-10 (GloFAS v5 release): the system
    version is named (version_5_0 is the operational one, version_4_0 a legacy version),
    `forcing` and `timespan` are required, `hydrological_model` is gone and the variable
    is the 24-hour mean discharge under its new name."""
    area = list(FORECAST_AREA)
    area[3] = round(area[3] + 0.001 * attempt, 3)
    return {
        "system_version": [cfg.GLOFAS_SYSTEM_VERSION[cfg.GLOFAS_OPERATIONAL]],
        "forcing": "ecmwf_ifs",
        "product_type": ["ensemble_perturbed_forecasts"],
        "timespan": ["time_mean"],
        "variable": ["average_river_discharge_in_the_last_24_hours"],
        "year": [f"{issue_date:%Y}"],
        "month": [f"{issue_date:%m}"],
        "day": [f"{issue_date:%d}"],
        "leadtime_hour": [str(24 * d) for d in cfg.GLOFAS_LEADS],
        "area": area,
        "data_format": "grib2",
        "download_format": "unarchived",
    }


def _raw_in_blob(issue_date, out_path):
    """Download today's raw GRIB from blob if an earlier run already fetched it."""
    from azure.core.exceptions import ResourceNotFoundError

    try:
        data = _container().get_blob_client(glofas_raw_blob(issue_date)).download_blob().readall()
    except ResourceNotFoundError:
        return False
    Path(out_path).write_bytes(data)
    Path(out_path).with_suffix(".fromblob").touch()
    return True


def download_glofas(issue_date, out_path, attempt=0):
    """Download one day's operational ensemble to out_path (GRIB2)."""
    client = _client(wait_until_complete=True)
    client.retrieve("cems-glofas-forecast", glofas_request(issue_date, attempt), str(out_path))
    return Path(out_path)


def grib_process_ids(path):
    """Process identifiers stamped in the first GRIB message (version fingerprint)."""
    import eccodes

    with open(path, "rb") as f:
        gid = eccodes.codes_grib_new_from_file(f)
        try:
            return {k: int(eccodes.codes_get(gid, k)) for k in cfg.GLOFAS_PROCESS_KEYS}
        finally:
            eccodes.codes_release(gid)


def process_glofas(path, monitoring_date):
    """GRIB -> long frame: one row per (station, valid day), ensemble stats."""
    ds = xr.open_dataset(path, engine="cfgrib")
    var = next(v for v in ds.data_vars if "dis" in v.lower())
    da = ds[var]
    if "number" not in da.dims:
        da = da.expand_dims("number")
    keys = list(CELLS)
    lats = xr.DataArray([CELLS[k]["lat"] for k in keys], dims="station", coords={"station": keys})
    lons = xr.DataArray([CELLS[k]["lon"] for k in keys], dims="station", coords={"station": keys})
    pts = da.sel(latitude=lats, longitude=lons, method="nearest")
    # guard: the nearest cell must be the frozen cell, not a box-edge snap
    for k in keys:
        got = (float(pts.sel(station=k).latitude), float(pts.sel(station=k).longitude))
        if abs(got[0] - CELLS[k]["lat"]) > 0.03 or abs(got[1] - CELLS[k]["lon"]) > 0.03:
            raise ValueError(f"{k}: nearest GloFAS cell {got} is not the frozen cell {CELLS[k]}")
    df = pts.to_dataframe(name="value").reset_index()
    issued = pd.Timestamp(df["time"].iloc[0])
    df["lead_hours"] = (df["step"] / pd.Timedelta(hours=1)).astype(int)
    df["leadtime_days"] = df["lead_hours"] // 24
    # end-of-period stamping: day n describes calendar day issue + (n - 1)
    df["valid_date"] = (issued + pd.to_timedelta(df["lead_hours"], unit="h")
                        - pd.Timedelta(days=1)).dt.date
    g = df.groupby(["station", "valid_date", "leadtime_days"])["value"]
    out = g.agg(value="median", value_min="min", value_max="max", n_members="count",
                value_p25=lambda x: x.quantile(0.25), value_p75=lambda x: x.quantile(0.75)).reset_index()
    if (out["n_members"] < cfg.GLOFAS_ENSEMBLE_MEMBERS_MIN).any():
        raise ValueError(f"truncated ensemble: min members {out['n_members'].min()}")
    out["source"] = "glofas"
    out["river"] = out["station"].map(lambda s: STATIONS[s].river)
    out["issued_time"] = issued.tz_localize("UTC") if issued.tzinfo is None else issued
    out["monitoring_date"] = monitoring_date
    ds.close()
    return out


def check_glofas_version():
    """Is the system version the pipeline reads still the operational one on EWDS?

    The forecast dataset's form lists its system versions in groups: "Operational"
    and "Legacy versions". The version of config.GLOFAS_OPERATIONAL sitting in the
    legacy group means the operational forecast has moved to a newer version (v4
    moved there on 2026-12-10, when v5 became operational). Returns both lists and
    `retired` so the caller can decide.
    """
    client = _client(wait_until_complete=False)
    form = client.client.get_collection("cems-glofas-forecast").form
    legacy, operational = [], []
    for w in form:
        if w.get("name") == "system_version":
            for grp in w.get("details", {}).get("groups", []):
                label = grp.get("label", "").lower()
                if label.startswith("legacy"):
                    legacy = list(grp.get("values", []))
                elif label.startswith("operational"):
                    operational = list(grp.get("values", []))
    configured = cfg.GLOFAS_SYSTEM_VERSION[cfg.GLOFAS_OPERATIONAL]
    return {"legacy_versions": legacy, "operational_versions": operational,
            "configured": configured, "retired": configured in legacy}


def fetch_glofas(monitoring_date, max_days_back=1, keep_raw=True, attempt=0):
    """Download today's operational ensemble (falling back to yesterday's issue).

    Returns (frame, meta). meta records which issue was used, the GRIB
    process ids and whether they match the expected operational system.
    A truncated ensemble (EWDS still publishing the issue, or serving a cached
    partial product) counts as "not available", so the caller can retry with a
    higher `attempt` (see glofas_request) or fall back to the previous issue.
    """
    tmp = Path(tempfile.mkdtemp())
    last_err = None
    for back in range(0, max_days_back + 1):
        issue = monitoring_date - timedelta(days=back)
        path = tmp / f"glofas_{issue}.grib"
        try:
            if _raw_in_blob(issue, path):
                print(f"  GloFAS issue {issue}: reusing the raw GRIB already in blob")
            else:
                download_glofas(issue, path, attempt)
        except Exception as exc:  # EWDS raises generic exceptions on "no data"
            last_err = exc
            print(f"  GloFAS issue {issue} not available: {type(exc).__name__}: {str(exc)[:160]}")
            continue
        ids = grib_process_ids(path)
        try:
            df = process_glofas(path, monitoring_date)
        except ValueError as exc:  # truncated ensemble: treat like a missing issue
            last_err = exc
            print(f"  GloFAS issue {issue} incomplete: {exc}")
            continue
        # an unpinned version (expected None) is accepted; check_forecasts prints the ids to pin
        version_ok = cfg.GLOFAS_EXPECTED_PROCESS is None or ids == cfg.GLOFAS_EXPECTED_PROCESS
        label = f"{cfg.GLOFAS_OPERATIONAL} (gpi{ids['generatingProcessIdentifier']}/bp{ids['backgroundProcess']})"
        df["model_version"] = label
        if keep_raw and not path.with_suffix(".fromblob").exists():
            _container(write=True).upload_blob(glofas_raw_blob(issue), path.read_bytes(), overwrite=True)
        return df, {"issue_date": str(issue), "days_back": back, "process_ids": ids,
                    "version_label": label, "version_ok": version_ok}
    raise RuntimeError(f"no GloFAS operational forecast within {max_days_back} days: {last_err}")


# ----------------------------------------------------------------- Google
def _google_key():
    key = os.getenv("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError("GOOGLE_API_KEY is not set")
    return key


def live_gauge_id(gauge_id):
    """The id the live API serves for a station's gauge: hybas_<n> -> subhybas_<n>."""
    return "sub" + gauge_id if gauge_id.startswith("hybas_") else gauge_id


def _google_query(gauge_ids, extra=()):
    """One queryGaugeForecasts call; errors never echo the key (it sits in the URL)."""
    params = [("gaugeIds", g) for g in gauge_ids] + list(extra) + [("key", _google_key())]
    r = requests.get(f"{GOOGLE_API}/gauges:queryGaugeForecasts", params=params, timeout=GOOGLE_TIMEOUT)
    if not r.ok:
        raise requests.HTTPError(f"Google Flood Forecasting API {r.status_code} for {gauge_ids}: "
                                 f"{r.text[:200]}")
    return r.json().get("forecasts", {})


def fetch_google_issues(issued_start, stations=ALL_TRIGGER_STATIONS):
    """Every issue the API still serves from `issued_start` (it keeps about ten), per station:
    {station: [(issue day, day, value), ...]} with days as YYYY-MM-DD. A gauge the API does not
    answer for is left out. Used by pipelines/fetch_google_hindsight.py."""
    by_gauge = {live_gauge_id(STATIONS[s].grrr_gauge_id): s for s in stations}
    extra = [("issuedTimeStart", str(issued_start))]
    try:
        forecasts = _google_query(list(by_gauge), extra)
    except requests.HTTPError:
        forecasts = {}
        for g in by_gauge:
            try:
                forecasts.update(_google_query([g], extra))
            except requests.HTTPError as exc:
                if " 404 " not in str(exc):
                    raise
    out = {}
    for gid, block in forecasts.items():
        rows = [(f["issuedTime"][:10], r["forecastStartTime"][:10], float(r["value"]))
                for f in block.get("forecasts", []) for r in f["forecastRanges"]]
        if rows and gid in by_gauge:
            out[by_gauge[gid]] = rows
    return out


def fetch_google(monitoring_date, stations=ALL_TRIGGER_STATIONS, keep_raw=True):
    """Latest Google Flood Hub forecast per trigger gauge.

    One batched call; if the API rejects the batch (it answers 404 for the
    whole request when any id is unknown, as for Dollow), fall back to one
    call per gauge and skip the ids it does not serve.
    """
    by_gauge = {live_gauge_id(STATIONS[s].grrr_gauge_id): s for s in stations}
    # gauges known to be absent from the live API are probed one by one so the
    # batch does not fail on them, and so they are picked up if they appear
    known_absent = [live_gauge_id(STATIONS[s].grrr_gauge_id) for s in stations if s in cfg.GOOGLE_NOT_SERVED]
    gauge_ids = [g for g in by_gauge if g not in known_absent]
    not_served = []
    for g in known_absent:
        try:
            forecasts_extra = _google_query([g])
        except requests.HTTPError as exc1:
            if " 404 " in str(exc1):
                not_served.append(by_gauge[g]); forecasts_extra = {}
            else:
                raise
    try:
        forecasts = _google_query(gauge_ids)
        for g in known_absent:
            if by_gauge[g] not in not_served:
                forecasts.update(_google_query([g]))
    except requests.HTTPError as exc:
        print(f"  batched Google query failed ({str(exc)[:80]}); querying gauges one by one")
        forecasts, not_served = {}, []
        for g in gauge_ids:
            try:
                forecasts.update(_google_query([g]))
            except requests.HTTPError as exc1:
                if " 404 " in str(exc1):
                    not_served.append(by_gauge[g])
                else:
                    raise
    if keep_raw and forecasts:
        _container(write=True).upload_blob(google_raw_blob(monitoring_date),
                                           json.dumps(forecasts).encode(), overwrite=True)
    rows = []
    for gid, block in forecasts.items():
        issues = block.get("forecasts", [])
        if not issues:
            continue
        latest = max(issues, key=lambda x: x["issuedTime"])
        issued = pd.Timestamp(latest["issuedTime"])
        for rg in latest["forecastRanges"]:
            valid = pd.Timestamp(rg["forecastStartTime"]).date()
            rows.append({
                "station": by_gauge[gid], "river": STATIONS[by_gauge[gid]].river,
                "source": "google", "monitoring_date": monitoring_date,
                "issued_time": issued, "valid_date": valid,
                "leadtime_days": (valid - issued.date()).days,
                "value": float(rg["value"]), "value_min": None, "value_p25": None,
                "value_p75": None, "value_max": None, "n_members": 1,
                "model_version": GOOGLE_MODEL_LABEL,
            })
    df = pd.DataFrame(rows)
    missing = sorted(set(stations) - set(df.station)) if len(df) else list(stations)
    return df, {"n_gauges": int(df.station.nunique()) if len(df) else 0, "missing": missing,
                "not_served": not_served}


# ----------------------------------------------------------------- storage
COLUMNS = ["monitoring_date", "source", "station", "valid_date", "river", "issued_time",
           "leadtime_days", "value", "value_min", "value_p25", "value_p75", "value_max",
           "n_members", "model_version"]


def save_rows(df, monitoring_date):
    """The day's processed rows of both sources -> monitoring/forecasts/<date>.parquet.
    This parquet is the pipeline's store: the later steps read it back with load_day."""
    out = df[COLUMNS].copy()
    out["monitoring_date"] = pd.to_datetime(out["monitoring_date"])
    out["valid_date"] = pd.to_datetime(out["valid_date"])
    out["issued_time"] = pd.to_datetime(out["issued_time"], utc=True)
    buf = io.BytesIO()
    out.to_parquet(buf, index=False)
    _container(write=True).upload_blob(forecasts_blob(monitoring_date), buf.getvalue(), overwrite=True)
    return len(out)


def save_status(result, monitoring_date):
    """The evaluation (status.json content) -> monitoring/status/<date>.json."""
    _container(write=True).upload_blob(status_blob(monitoring_date),
                                       json.dumps(result, indent=1, default=str).encode(), overwrite=True)
    return status_blob(monitoring_date)


def load_status(monitoring_date):
    """The stored evaluation of one monitoring day (save_status), or None if there is none."""
    from azure.core.exceptions import ResourceNotFoundError

    try:
        return json.loads(_container().get_blob_client(status_blob(monitoring_date)).download_blob().readall())
    except ResourceNotFoundError:
        return None


def load_day(monitoring_date):
    from azure.core.exceptions import ResourceNotFoundError

    try:
        data = _container().get_blob_client(forecasts_blob(monitoring_date)).download_blob().readall()
    except ResourceNotFoundError:
        raise LookupError(f"no monitoring rows for {monitoring_date} on blob "
                          f"({forecasts_blob(monitoring_date)}); run check_forecasts.py first")
    df = pd.read_parquet(io.BytesIO(data))
    df["valid_date"] = pd.to_datetime(df["valid_date"])
    df["monitoring_date"] = pd.to_datetime(df["monitoring_date"])
    df["issued_time"] = pd.to_datetime(df["issued_time"], utc=True)
    return df.sort_values(["source", "station", "valid_date"]).reset_index(drop=True)


def latest_monitoring_date():
    """Most recent day with rows on blob."""
    prefix = f"{cfg.PROJECT_PREFIX}/monitoring/forecasts/"
    days = []
    for b in _container().list_blobs(name_starts_with=prefix):
        m = re.fullmatch(r"(\d{4}-\d{2}-\d{2})\.parquet", b.name[len(prefix):])
        if m:
            days.append(date.fromisoformat(m.group(1)))
    if not days:
        raise LookupError("no monitoring day on blob yet")
    return max(days)


def monitoring_date_from_env():
    raw = os.getenv("MONITORING_DATE", "").strip()
    return date.fromisoformat(raw) if raw else datetime.now(timezone.utc).date()
