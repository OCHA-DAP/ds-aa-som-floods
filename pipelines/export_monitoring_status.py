"""Step 4 of the daily run: write status.json + latest.png for the public page.

Re-uses evaluate.evaluate on the latest stored day, so the dashboard can
never disagree with the last email. Output goes to STATUS_OUT_DIR (default
pages/monitoring/), which the workflow pushes to the orphan
`monitoring-status` branch; deploy-pages.yml overlays that branch onto the
site so /monitoring/ reads it next to index.html.
"""

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
load_dotenv(Path(__file__).resolve().parents[1] / ".env")

import pandas as pd  # noqa: E402

from src.constants import TRIGGER_STATIONS  # noqa: E402
from src.monitoring import config as cfg  # noqa: E402
from src.monitoring import etl, evaluate, plot  # noqa: E402
from src.monitoring import thresholds as thr  # noqa: E402

OUT_DIR = Path(os.environ.get("STATUS_OUT_DIR", cfg.STATUS_DIR))
GOOGLE_VIEW_RP = {"deyr": 6}  # informational Google reading, see google_levels below


def series_for_page(df):
    """Compact per-point forecast series for the dashboard's own rendering."""
    out = {}
    for (source, st), g in df.groupby(["source", "station"]):
        g = g.sort_values("valid_date")
        out.setdefault(source, {})[st] = {
            "issued": pd.Timestamp(g.issued_time.iloc[0]).strftime("%Y-%m-%dT%H:%MZ"),
            "dates": [d.strftime("%Y-%m-%d") for d in g.valid_date],
            "leads": [int(x) for x in g.leadtime_days],
            "value": [round(float(x), 1) for x in g.value],
            "p25": [None if pd.isna(x) else round(float(x), 1) for x in g.value_p25],
            "p75": [None if pd.isna(x) else round(float(x), 1) for x in g.value_p75],
        }
    return out


def levels_for_page(levels_df):
    out = {}
    for w in cfg.WINDOWS:
        river, season = w
        stations = TRIGGER_STATIONS[river]
        a, r = cfg.ACTION_RULES[w], cfg.READINESS_RULES[w]
        out[cfg.WINDOW_KEY[w]] = {
            "action": thr.lookup(levels_df, cfg.threshold_source(a["source"]), season, a["rp"], stations),
            "readiness": thr.lookup(levels_df, cfg.GLOFAS_OPERATIONAL, season, r["rp"], stations),
        }
    return out


def load_recent_reanalysis():
    """The current season's entry of the reanalysis store (pipelines/fetch_recent_reanalysis.py)."""
    from azure.core.exceptions import ResourceNotFoundError
    local = os.environ.get("REANALYSIS_STORE_FILE")
    if local:
        store = json.loads(Path(local).read_text(encoding="utf-8"))
    else:
        try:
            store = json.loads(etl._container().get_blob_client(f"{cfg.PROJECT_PREFIX}/monitoring/reanalysis_season.json").download_blob().readall())
        except ResourceNotFoundError:
            return None
    cur = store.get("current")
    return store.get("seasons", {}).get(cur) if cur else None


def load_google_hindsight():
    """The current season's entry of the Google hindsight store (pipelines/fetch_google_hindsight.py),
    for the model the pipeline reads now."""
    from azure.core.exceptions import ResourceNotFoundError
    local = os.environ.get("GOOGLE_HINDSIGHT_STORE_FILE")
    if local:
        store = json.loads(Path(local).read_text(encoding="utf-8")) if Path(local).exists() else {}
    else:
        try:
            store = json.loads(etl._container().get_blob_client(f"{cfg.PROJECT_PREFIX}/monitoring/google_hindsight_season.json").download_blob().readall())
        except ResourceNotFoundError:
            return None
    entry = store.get("seasons", {}).get(store.get("current"))
    return entry if entry and entry.get("model") == etl.GOOGLE_MODEL_LABEL else None


def announced_glofas(announced):
    """The GloFAS version behind each trigger announced this season, {leg: "glofas_v4"}, read from
    the stored evaluation of the day it was announced. The operational version can change within
    a season (v4 to v5 on 2026-12-10), so the page states which version an announced trigger was
    reached on. A leg reached on Google only, or a day with no stored evaluation, is left out."""
    out = {}
    for leg in etl.NOTIFIED_LEGS:
        day = announced.get(leg)
        if not day:
            continue
        try:
            st = etl.load_status(day)
        except Exception as exc:  # a banner detail must not stop the status page
            print(f"  warning: stored evaluation of {day} not read ({type(exc).__name__})")
            continue
        if not st or not st.get("glofas_version"):
            continue
        key = "action" if leg == "action" else "readiness"
        hit = st.get(f"{key}_windows", [])
        if any(st["windows"][k][key]["source"] == "glofas" for k in hit):
            out[leg] = st["glofas_version"].split(" ")[0]
    return out


def announced_rivers_for_page(announced):
    """{leg: {river: day}} for the banner. A river is named only when the record, or the stored
    evaluation of the day an older record points to, names it; otherwise the banner gives the date alone."""
    out = {}
    try:  # activation only: readiness is announced once per season, not by river
        out["action"] = etl.announced_rivers(announced, "action", fallback=False)
    except Exception as exc:  # a banner detail must not stop the status page
        print(f"  warning: rivers of the activation announcement not read ({type(exc).__name__})")
        out["action"] = {}
    return out


def no_data_note(result, day, kept):
    """What the page says about windows whose activation source did not report enough stations."""
    keys = result["no_data_windows"]
    return {"date": str(day), "kept_last_evaluation": kept,
            "none_reporting": all(result["windows"][k]["n_with_data"] == 0 for k in keys),
            "windows": [result["windows"][k]["title"] for k in keys],
            "sources": sorted({cfg.SOURCE_TITLE[result["windows"][k]["action"]["source"]] for k in keys})}


def main():
    latest = etl.latest_monitoring_date()
    df = etl.load_day(latest)
    levels_df = thr.load()
    result = evaluate.evaluate(df, latest, levels_df)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # A day an open window's activation source reported too few stations (result["no_data_windows"])
    # does not replace the page: the last evaluation stays, with a note of the day and the windows.
    prev_path = OUT_DIR / "status.json"
    if result["status"] == "NO DATA" and prev_path.exists():
        prev = json.loads(prev_path.read_text(encoding="utf-8"))
        if prev.get("status") != "NO DATA":
            prev["no_data"] = no_data_note(result, latest, kept=True)
            prev_path.write_text(json.dumps(prev, indent=1, default=str) + chr(10), encoding="utf-8")
            print(f"no data on {latest} for {result['no_data_windows']}: kept the evaluation of {prev['monitoring_date']} on the page")
            return
    chart = plot.load_chart(latest)
    chart_stale = chart is None
    if chart is not None:
        (OUT_DIR / "latest.png").write_bytes(chart)
    elif not (OUT_DIR / "latest.png").exists():
        print("  warning: no chart in blob and no previous latest.png")
    # What has already been announced this season (the email record, src.monitoring.etl.notified_blob,
    # activation once per river, readiness once per season): the page banner keeps "reached" for the rest of the
    # season once a trigger has been announced, while the day's own reading stays in `status`.
    season = {}
    if result["open_windows"]:
        name = result["windows"][result["open_windows"][0]]["season"]
        year = etl.season_year(latest, name)
        announced = etl.load_notified(name, year)
        season = {"name": name, "year": year, "title": cfg.SEASON_TITLE[name], "announced": announced,
                  "announced_rivers": announced_rivers_for_page(announced),
                  "announced_glofas": announced_glofas(announced)}
    status = {
        **result,
        # a reached trigger (or a first run) is published even on a day a window had no data
        **({"no_data": no_data_note(result, latest, kept=False)} if result["no_data_windows"] else {}),
        "season": season,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "chart": "latest.png", "chart_stale": chart_stale,
        "glofas_operational": cfg.GLOFAS_OPERATIONAL,
        "lead_bands": {"action": list(cfg.ACTION_LEADS), "readiness": list(cfg.READINESS_LEADS)},
        "levels": levels_for_page(levels_df),
        # Google Flood Hub's own levels for the informational page /monitoring-google/;
        # not used by the trigger. Deyr reads Google at 1-in-6 on both rivers (decision
        # 2026-10-07: at 1-in-6 Google's Shabelle Deyr activation years match GloFAS v5's,
        # 2006, 2014, 2019, 2023); Gu keeps the configured return period, where Google is
        # the trigger source anyway.
        "google_levels": {cfg.WINDOW_KEY[w]: thr.lookup(levels_df, cfg.threshold_source("google"), w[1], GOOGLE_VIEW_RP.get(w[1], cfg.ACTION_RULES[w]["rp"]), TRIGGER_STATIONS[w[0]])
                          for w in cfg.WINDOWS},
        "google_view_rp": {cfg.WINDOW_KEY[w]: GOOGLE_VIEW_RP.get(w[1], cfg.ACTION_RULES[w]["rp"]) for w in cfg.WINDOWS},
        # the season's GloFAS v4 and v5 reanalysis so far (pipelines/fetch_recent_reanalysis.py),
        # with each version's own levels at the return period the trigger reads GloFAS at for the
        # window (config.glofas_rp); informational,
        # read by /monitoring-google/. Absent when the fetch has never succeeded.
        "reanalysis_recent": load_recent_reanalysis(),
        # the days behind each Google forecast this season (pipelines/fetch_google_hindsight.py);
        # informational, read by /monitoring-google/ against google_levels. Absent until first stored.
        "google_hindsight": load_google_hindsight(),
        "reanalysis_levels": {v: {cfg.WINDOW_KEY[w]: thr.lookup(levels_df, v, w[1], cfg.glofas_rp(w), TRIGGER_STATIONS[w[0]])
                                  for w in cfg.WINDOWS} for v in ("glofas_v4", "glofas_v5")},
        "series": series_for_page(df),
        "stations": {r: list(s) for r, s in TRIGGER_STATIONS.items()},
        "titles": {"station": cfg.STATION_TITLE, "river": cfg.RIVER_TITLE, "source": cfg.SOURCE_TITLE,
                   "season": cfg.SEASON_TITLE},
        "swalim_note": ("The framework also allows the readiness trigger to be reached on a SWALIM moderate "
                        "flood risk alert for either river. Bulletins are not read by this pipeline."),
    }
    (OUT_DIR / "status.json").write_text(json.dumps(status, indent=1, default=str) + "\n", encoding="utf-8")
    print(f"wrote {OUT_DIR / 'status.json'} for {latest}: {result['status']}; chart_stale={chart_stale}")


if __name__ == "__main__":
    main()
