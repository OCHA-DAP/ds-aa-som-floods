"""Apply the four river-season window rules to one monitoring day's forecasts.

A window's rule (src.constants.TRIGGER_CONFIG, via config.ACTION_RULES and
READINESS_RULES): on any single forecast valid day, at least n_req of the
river's points are at or above their own return-period threshold, reading
the ensemble median for GloFAS and the deterministic value for Google.
Action reads the window's source at leads 1-7; readiness reads GloFAS at
leads 8-12 against the same reanalysis thresholds at the capped return period.
The window is open, so the status is evaluated and emails go out, in
config.MONITORING_OPEN_MONTHS (Deyr September to January, Gu February to
June). Only forecast valid days inside the three season months count towards
the rule (src.constants.SEASONS: Deyr October to December, Gu March to May),
the months the thresholds and return periods are fitted on (decided
2026-12-14). The months either side are a surveillance buffer: forecasts are
read and shown, but a valid day in them cannot reach the trigger. On the
GloFAS v5 reanalysis 1999-2023 the Shabelle Deyr rule is also met in September
2010 and September 2020, seasons no return period counts. On a day whose lead
band holds no valid day in the season months (most of September, January,
February and June) a leg has nothing to read: it is not reached and its
stations are not missing data (no_season_days).

The result is a plain dict of scalars, lists and dicts so the same object
feeds the email template, the chart header and status.json; the status page
therefore cannot disagree with the last email.

Missing station data (_missing_data): a window with fewer stations than its
rule needs is not evaluated; with enough stations the rule is checked, and if
it is not reached but the missing stations could have completed it, the trigger
cannot be evaluated either. Such windows are listed in no_data_windows and the
day's status is NO DATA (unless another window or the readiness leg is
reached): the owner is emailed and the status page keeps the last evaluation
(pipelines/send_emails.py, pipelines/export_monitoring_status.py).
"""


import numpy as np
import pandas as pd

from src.constants import SEASONS, TRIGGER_STATIONS
from src.monitoring import config as cfg
from src.monitoring import thresholds as thr


def _window_open(monitoring_date, season):
    """A window is open, so the status is evaluated and emails go out, in the
    calendar months of cfg.MONITORING_OPEN_MONTHS: Deyr September to January,
    Gu February to June."""
    return monitoring_date.month in cfg.MONITORING_OPEN_MONTHS[season]


def _season_days_expected(monitoring_date, leads, months):
    """Whether the lead band of a forecast issued on the monitoring day (or the day before, when
    the day's issue is late) holds a valid day in the season months. Used only when the source
    returned no row in the band, so the days cannot be read from the data."""
    day = pd.Timestamp(monitoring_date)
    return any((day + pd.Timedelta(days=k)).month in months for k in range(leads[0] - 2, leads[1] + 1))


def _leg(df, source, stations, levels, leads, months, n_req, monitoring_date):
    band = df[(df.source == source) & df.station.isin(stations) & df.leadtime_days.between(*leads)]
    sub = band[band.valid_date.dt.month.isin(months)]
    # no valid day of the lead band falls in the season months: nothing to read, which is not missing data
    no_season_days = (not band.valid_date.dt.month.isin(months).any() if len(band)
                      else not _season_days_expected(monitoring_date, leads, months))
    per_station = {}
    live = set(df[df.source == source].station)  # served by the product at all
    for st in stations:
        s = sub[sub.station == st]
        if s.empty:
            per_station[st] = {"threshold": round(levels[st], 1), "max_value": None, "max_date": None,
                               "pct_of_threshold": None, "exceeds": False, "reporting": st in live}
            continue
        i = s["value"].idxmax()
        mx = float(s.loc[i, "value"])
        per_station[st] = {"threshold": round(levels[st], 1), "max_value": round(mx, 1),
                           "max_date": s.loc[i, "valid_date"].strftime("%Y-%m-%d"),
                           "pct_of_threshold": round(100 * mx / levels[st], 1),
                           "exceeds": bool(mx >= levels[st]), "reporting": True}
    if sub.empty:
        votes = pd.Series(dtype=int)
    else:
        over = sub.assign(over=sub["value"] >= sub["station"].map(levels))
        votes = over.groupby("valid_date")["over"].sum().astype(int)
    max_votes = int(votes.max()) if len(votes) else 0
    return {
        "n_req": n_req, "n_of": len(stations),
        "votes_by_day": {d.strftime("%Y-%m-%d"): int(v) for d, v in votes.items()},
        "max_votes": max_votes,
        "max_votes_date": votes.idxmax().strftime("%Y-%m-%d") if max_votes else None,
        "activated": bool(max_votes >= n_req),
        "n_reporting": int(sum(1 for v in per_station.values() if v["reporting"])),
        "no_season_days": bool(no_season_days),
        # stations with no value on the days the rule reads: they cannot count towards it
        "missing_stations": [] if no_season_days else [st for st, v in per_station.items() if v["max_value"] is None],
        "stations": per_station,
    }


def _missing_data(action):
    """Whether missing station data leaves the activation rule unevaluated, which is not the same
    as "not reached".

    - too_few: fewer stations with data than the rule needs. Not evaluated.
    - could_change: enough stations and the rule is not reached, but the stations over their level
      plus the missing ones would reach it. Missing station data means the trigger cannot be evaluated.
    A reached rule is reached, and a rule that the missing stations could not complete is not reached."""
    n_missing = len(action["missing_stations"])
    n_data = action["n_of"] - n_missing
    if action["activated"] or not n_missing:
        reason = None
    elif n_data < action["n_req"]:
        reason = "too_few"
    elif action["max_votes"] + n_missing >= action["n_req"]:
        reason = "could_change"
    else:
        reason = None
    return {"no_data": reason is not None, "no_data_reason": reason, "n_with_data": n_data}


def check_row_version(df):
    """Stored GloFAS rows carry the version they were fetched as ("glofas_v4 (gpi5/bp21)").
    The levels follow config.GLOFAS_OPERATIONAL, so a day stored under another version (the days
    up to 2026-12-09 are v4) must not be read against today's levels: v4 flows run about twice
    v5's here. Re-reading such a day needs GLOFAS_OPERATIONAL set to the version of its rows."""
    if "model_version" not in df.columns:
        return
    versions = {str(v).split(" ")[0] for v in df.loc[df.source == "glofas", "model_version"].dropna().unique()}
    other = sorted(v for v in versions if v.startswith("glofas_v") and v != cfg.GLOFAS_OPERATIONAL)
    if other:
        raise ValueError(f"the GloFAS rows of this day are {', '.join(other)} and the levels read are "
                         f"{cfg.GLOFAS_OPERATIONAL}: set GLOFAS_OPERATIONAL={other[0]} to re-read this day")


def evaluate(df, monitoring_date=None, levels_df=None):
    check_row_version(df)
    levels_df = thr.load() if levels_df is None else levels_df
    if monitoring_date is None:
        monitoring_date = pd.Timestamp(df.monitoring_date.iloc[0]).date()
    assert df.monitoring_date.nunique() == 1, "one monitoring day at a time"
    windows = {}
    for w in cfg.WINDOWS:
        river, season = w
        stations = TRIGGER_STATIONS[river]
        months = SEASONS[season]   # only valid days in the fitted season months count, not the buffer months
        a = cfg.ACTION_RULES[w]
        r = cfg.READINESS_RULES[w]
        a_levels = thr.lookup(levels_df, cfg.threshold_source(a["source"]), season, a["rp"], stations)
        r_levels = thr.lookup(levels_df, cfg.GLOFAS_OPERATIONAL, season, r["rp"], stations)
        action = _leg(df, a["source"], stations, a_levels, cfg.ACTION_LEADS, months, a["n_req"], monitoring_date)
        action.update({"source": a["source"], "rp": a["rp"], "leads": list(cfg.ACTION_LEADS)})
        ready = _leg(df, r["source"], stations, r_levels, cfg.READINESS_LEADS, months, r["n_req"], monitoring_date)
        ready.update({"source": r["source"], "rp": r["rp"], "leads": list(cfg.READINESS_LEADS)})
        is_open = _window_open(monitoring_date, season)
        windows[cfg.WINDOW_KEY[w]] = {
            "river": river, "season": season, "title": cfg.WINDOW_TITLE[w],
            "open": is_open, "in_season": monitoring_date.month in SEASONS[season],
            "action": action, "readiness": ready,
            **_missing_data(action),
        }
    open_w = [k for k, v in windows.items() if v["open"]]
    action_hit = [k for k in open_w if windows[k]["action"]["activated"]]
    ready_hit = [k for k in open_w if windows[k]["readiness"]["activated"]]
    no_data = [k for k in open_w if windows[k]["no_data"]]
    glofas = df[df.source == "glofas"]
    google = df[df.source == "google"]
    return {
        "monitoring_date": str(monitoring_date),
        "open_windows": open_w,
        "action": bool(action_hit), "action_windows": action_hit,
        "readiness": bool(ready_hit), "readiness_windows": ready_hit,
        "status": ("ACTIVATION TRIGGER REACHED" if action_hit else
                   "READINESS TRIGGER REACHED" if ready_hit else
                   "NO DATA" if no_data else
                   "TRIGGER NOT REACHED" if open_w else "NO WINDOW OPEN"),
        # open windows whose activation source did not report enough stations today
        "no_data_windows": no_data,
        "glofas_version": glofas.model_version.iloc[0] if len(glofas) else None,
        "glofas_issue": (pd.Timestamp(glofas.issued_time.iloc[0]).strftime("%Y-%m-%d")
                         if len(glofas) else None),
        "google_issue": (pd.Timestamp(google.issued_time.max()).strftime("%Y-%m-%d %H:%M UTC")
                         if len(google) else None),
        "n_glofas_points": int(glofas.station.nunique()),
        "n_google_gauges": int(google.station.nunique()),
        "windows": windows,
    }


def status_label(result):
    return result["status"]
