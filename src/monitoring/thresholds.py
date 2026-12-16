"""Per-station trigger thresholds for every candidate climatology.

Exactly the estimator the trigger analysis used (scripts/page_additions/
somlib.model_threshold): for one model, station and season, take the
seasonal maximum of the model's own daily record in each year of
TRIGGER_YEARS and read the return level off the Weibull plotting position
(log-log interpolation, no extrapolation). Both legs read these reanalysis
rows (src/monitoring/config.py READINESS_RULES caps the readiness return
period). The readiness_band rows, fitted the same way on the 8-12 day
reforecast series, are kept for reference and are not read by the pipeline.

`build()` needs the processed parquets in data/processed/ (restore with
scripts/restore_from_blob.py) and is run by
scripts/build_monitoring_thresholds.py, which freezes the result to
thresholds.json next to this file. The pipeline only ever reads the JSON.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.constants import (ALL_TRIGGER_STATIONS, SEASONS, STATIONS,
                           TRIGGER_YEARS)
from src.utils import weibull_threshold

HERE = Path(__file__).resolve().parent
JSON_PATH = HERE / "thresholds.json"
PROCESSED = HERE.parents[1] / "data" / "processed"

REANALYSIS_SOURCES = ["google_grrr", "google_grrr_2026_11", "glofas_v4", "glofas_v5"]
RPS = [3, 4, 5, 6]
# google_grrr_2026_11 (the model Google's API serves since 2026-11-30; processed table written by
# scripts/google_model_update.py fetch) also carries 1-in-7, the Juba Gu setting from 2 to 7 December 2026.
SOURCE_RPS = {"google_grrr_2026_11": [3, 4, 5, 6, 7]}
READINESS_BAND = (8, 12)  # the archived band is 8-12 (reforecast_glofas_v4_lead8_12)


def _season_annual_max(series, season, years=TRIGGER_YEARS):
    s = series[series.index.month.isin(SEASONS[season])]
    s = s[(s.index.year >= years[0]) & (s.index.year <= years[1])]
    return s.groupby(s.index.year).max().dropna()


def fit(series, season, rp, years=TRIGGER_YEARS):
    """Return level at `rp` for one daily series, one season."""
    am = _season_annual_max(series, season, years)
    if len(am) < 2:
        return np.nan
    return float(weibull_threshold(am.values, rp))


def _daily(source):
    d = pd.read_parquet(PROCESSED / f"discharge_daily_{source}.parquet")
    d["date"] = pd.to_datetime(d["date"])
    return d


def readiness_series(source="glofas_v4", band=READINESS_BAND):
    """Daily series per station: ensemble median per lead, max over the band."""
    name = {"glofas_v4": "reforecast_glofas_v4_lead8_12"}[source]
    rf = pd.read_parquet(PROCESSED / f"{name}.parquet")
    rf["valid_time"] = pd.to_datetime(rf["valid_time"])
    rf = rf[rf.leadtime_days.between(*band) & rf.station.isin(ALL_TRIGGER_STATIONS)]
    med = (rf.groupby(["station", "valid_time", "leadtime_days"])["discharge"].median()
             .groupby(level=["station", "valid_time"]).max()
             .reset_index().rename(columns={"valid_time": "date"}))
    return med


def build_source(source):
    """Reanalysis rows of one source: every trigger station, both seasons, its return periods."""
    rows = []
    d = _daily(source)
    for st in ALL_TRIGGER_STATIONS:
        s = d[d.station == st].set_index("date")["discharge"].sort_index()
        for season in SEASONS:
            am = _season_annual_max(s, season)
            for rp in SOURCE_RPS.get(source, RPS):
                rows.append({"basis": "reanalysis", "source": source, "station": st,
                             "river": STATIONS[st].river, "season": season, "rp": rp,
                             "threshold": fit(s, season, rp), "n_years": int(len(am)),
                             "years": f"{TRIGGER_YEARS[0]}-{TRIGGER_YEARS[1]}"})
    return rows


def refit_source(source, note=None, path=JSON_PATH):
    """Replace one source's reanalysis rows in thresholds.json; every other row stays as frozen."""
    doc = json.loads(path.read_text())
    keep = [r for r in doc["rows"] if not (r["basis"] == "reanalysis" and r["source"] == source)]
    new = pd.DataFrame(build_source(source)).replace({np.nan: None}).to_dict(orient="records")
    doc["rows"] = keep + new
    if note:
        doc.setdefault("notes", []).append(note)
    path.write_text(json.dumps(doc, indent=1) + chr(10))
    return len(new)


def build():
    rows = []
    for source in REANALYSIS_SOURCES:
        rows += build_source(source)
    # readiness band, GloFAS v4 reforecast (the only archive at leads 8-12)
    med = readiness_series("glofas_v4")
    y0, y1 = int(med.date.dt.year.min()), int(med.date.dt.year.max())
    for st in ALL_TRIGGER_STATIONS:
        s = med[med.station == st].set_index("date")["discharge"].sort_index()
        for season in SEASONS:
            am = _season_annual_max(s, season, (y0, y1))
            for rp in RPS:
                rows.append({"basis": "readiness_band", "source": "glofas_v4", "station": st,
                             "river": STATIONS[st].river, "season": season, "rp": rp,
                             "threshold": fit(s, season, rp, (y0, y1)), "n_years": int(len(am)),
                             "years": f"{y0}-{y1}"})
    return pd.DataFrame(rows)


def save(df, path=JSON_PATH):
    recs = df.replace({np.nan: None}).to_dict(orient="records")
    notes = json.loads(path.read_text()).get("notes", []) if path.exists() else []
    path.write_text(json.dumps({"generated": pd.Timestamp.today().strftime("%Y-%m-%d"),
                                "estimator": "Weibull plotting position, log-log interpolation, seasonal annual maxima",
                                "rows": recs, "notes": notes}, indent=1) + "\n")


def load(path=JSON_PATH):
    return pd.DataFrame(json.loads(path.read_text())["rows"])


# The trigger reads every level rounded up to the next LEVEL_STEP m3/s (decided 2026-12-16). The
# fitted values stay in thresholds.json; rounding removes Shabelle Deyr 2013 (one day at 100.1% of the
# fitted 1-in-5 levels at the cells containing the gauges) and changes no other season, on the
# record 1999-2023 or on the forecasts, in any window.
LEVEL_STEP = 10


def lookup(df, source, season, rp, stations, basis="reanalysis", step=LEVEL_STEP):
    """station -> threshold for one (source, season, rp), rounded up to the next `step` m3/s
    (step=None returns the fitted value)."""
    sub = df[(df.basis == basis) & (df.source == source) & (df.season == season) & (df.rp == rp)]
    out = sub.set_index("station")["threshold"].reindex(stations)
    missing = out[out.isna()].index.tolist()
    if missing:
        raise KeyError(f"no {basis} threshold for {source} {season} RP{rp} at {missing}")
    out = out.astype(float)
    if step:
        out = np.ceil(out / step) * step
    return out.to_dict()
