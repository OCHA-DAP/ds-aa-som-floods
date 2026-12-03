"""Informational step: the days behind each Google Flood Hub forecast, for the /monitoring-google/ page.

Google publishes no reanalysis for the current year (its reanalysis archive is a fixed release). Each
forecast issue also carries the model's values for the two days before it was issued, and the API serves
about ten issues. Each day the served issues are read and, for every calendar day that lies before an
issue, the value of the latest issue carrying it is merged into a store that runs from the first day of
the season being monitored (Deyr from 1 September, Gu from 1 February). Past seasons stay in the store
under their own key. The store is one JSON on blob (monitoring/google_hindsight_season.json) that
export_monitoring_status.py embeds in status.json. It is not a reanalysis and not part of the trigger.

A series never mixes two Google models: a season's entry carries the model label and starts again if the
label changes. src/monitoring/google_hindsight_seed.json holds the first days of the model served since
2026-11-30 (22 November to 2 December 2026, read from the API on 2026-12-03, before those issues expired).

Failures here must not stop the daily run: the workflow step is continue-on-error.

    MONITORING_DATE=YYYY-MM-DD python pipelines/fetch_google_hindsight.py
"""

import datetime as dt
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
load_dotenv(Path(__file__).resolve().parents[1] / ".env")

from src.constants import ALL_TRIGGER_STATIONS  # noqa: E402
from src.monitoring import config as cfg, etl  # noqa: E402
from src.monitoring.flags import env_flag  # noqa: E402

BLOB = f"{cfg.PROJECT_PREFIX}/monitoring/google_hindsight_season.json"
SEED = Path(__file__).resolve().parents[1] / "src" / "monitoring" / "google_hindsight_seed.json"


def season_of(day):
    """(key, first day) of the season whose monitoring window holds `day`: Deyr runs September to
    January, Gu February to June. Outside both there is no season and nothing is stored."""
    for season, months in cfg.MONITORING_OPEN_MONTHS.items():
        if day.month in months:
            start_month = min(m for m in months if m >= 7) if season == "deyr" else min(months)
            year = day.year - 1 if (season == "deyr" and day.month < 7) else day.year
            return f"{season}_{year}", dt.date(year, start_month, 1)
    return None, None


def hindsight(issues):
    """{station: {day: value}} from {station: [(issue day, day, value), ...]}: every calendar day that
    lies before an issue, with the value of the latest issue that carries it."""
    out = {}
    for st, rows in issues.items():
        best = {}
        for issue, day, value in rows:
            if day < issue and (day not in best or issue > best[day][0]):
                best[day] = (issue, value)
        out[st] = {d: round(v, 1) for d, (_, v) in best.items()}
    return out


def load_store():
    from azure.core.exceptions import ResourceNotFoundError
    local = os.environ.get("GOOGLE_HINDSIGHT_STORE_FILE")
    if local and Path(local).exists():
        return json.loads(Path(local).read_text(encoding="utf-8"))
    if local:
        return {}
    try:
        return json.loads(etl._container().get_blob_client(BLOB).download_blob().readall())
    except ResourceNotFoundError:
        return {}


def load_seed():
    """The seed's days, only for the model the pipeline reads now."""
    if not SEED.exists():
        return {}
    seed = json.loads(SEED.read_text(encoding="utf-8"))
    return seed["stations"] if seed.get("model") == etl.GOOGLE_MODEL_LABEL else {}


def merge(prev, seed, new, start):
    """Days from `start`: the seed first, then the stored days, then today's reading, which wins."""
    out = {}
    for st in ALL_TRIGGER_STATIONS:
        days = dict(seed.get(st, {}))
        old = prev.get(st, {"dates": [], "value": []})
        days.update(zip(old["dates"], old["value"]))
        days.update(new.get(st, {}))
        keep = sorted(d for d in days if d >= str(start))
        out[st] = {"dates": keep, "value": [days[d] for d in keep]}
    return out


def main():
    monitoring_date = etl.monitoring_date_from_env()
    if cfg.GOOGLE_PAUSED:
        print("Google Flood Hub is paused (config.GOOGLE_PAUSED): nothing fetched")
        return
    season, start = season_of(monitoring_date)
    if season is None:
        print("no window open: nothing stored")
        return
    store = load_store()
    entry = store.get("seasons", {}).get(season, {})
    if entry.get("model") != etl.GOOGLE_MODEL_LABEL:   # a different Google model: the series starts again
        entry = {}
    new = hindsight(etl.fetch_google_issues(start))
    series = merge(entry.get("series", {}), load_seed(), new, start)
    dates = sorted({d for s in series.values() for d in s["dates"]})
    entry = {"season": season, "season_start": str(start), "model": etl.GOOGLE_MODEL_LABEL,
             "monitoring_date": str(monitoring_date), "fetched_at": dt.datetime.now(dt.timezone.utc).isoformat(),
             "first_date": dates[0] if dates else None, "last_date": dates[-1] if dates else None, "series": series}
    store.setdefault("seasons", {})[season] = entry
    store["current"] = season
    print(f"{season}: {len(dates)} days, {entry['first_date']} to {entry['last_date']}; "
          f"stations with days today: {sum(1 for s in new.values() if s)} of {len(ALL_TRIGGER_STATIONS)}")
    if env_flag("DRY_RUN", True):
        p = Path("temp"); p.mkdir(exist_ok=True)
        (p / "google_hindsight_season.json").write_text(json.dumps(store, indent=1), encoding="utf-8")
        print("DRY_RUN: written to temp/google_hindsight_season.json, not to blob")
    else:
        etl._container(write=True).upload_blob(BLOB, json.dumps(store, indent=1).encode(), overwrite=True)
        print(f"wrote {BLOB}")


if __name__ == "__main__":
    main()
