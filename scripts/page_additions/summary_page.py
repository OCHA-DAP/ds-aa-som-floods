"""Summary page: how we got to the trigger, step by step, with tables and plots.

Every number on the page is computed here from the analysis outputs and cross-checked with
assertions against the analysis page (index.html), so the two cannot drift apart silently.
Writes pages/trigger-single-model/summary.html, three figures (figs/s_*.png) and summary_rows.json.
"""
import datetime
import json
import re
from html import escape
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

import somlib as L

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.constants import TRIGGER_CONFIG  # noqa: E402
from src.monitoring.config import READINESS_LEADS, READINESS_RP_CAP  # noqa: E402

S = Path(__file__).parent
PAGE = Path(__file__).resolve().parents[2] / "pages" / "trigger-single-model"
FIGS = PAGE / "figs"
OUT = PAGE / "summary.html"

# ---------------------------------------------------------------- the design, as adopted
WINDOWS = [("juba", "deyr"), ("shabelle", "deyr"), ("juba", "gu"), ("shabelle", "gu")]   # Deyr before Gu
RULE = {k: (v["rp"], v["n_req"]) for k, v in TRIGGER_CONFIG.items()}
CAL = {"deyr": "glofas_v5", "gu": "google_grrr_2026_11"}                    # calibrated model per season (data key)
SOURCE = {"deyr": "GloFAS", "gu": "Google Flood Hub"}               # how the trigger names its source
NICE = {"google_grrr_2026_11": "Google Flood Hub", "glofas_v5": "GloFAS v5", "glofas_v4": "GloFAS v4"}
COL = {"google_grrr_2026_11": "#1d4ed8", "glofas_v5": "#0f766e", "glofas_v4": "#6b7280", "swalim": "#d97706", "gauge": "#111827"}
SEASON = {"deyr": ("Deyr", "October to December"), "gu": ("Gu", "March to May")}
STATIONS = {"juba": "Dollow, Luuq, Bardheere, Bualle", "shabelle": "Belet Weyne, Bulo Burti, Jowhar"}
ARCHIVE = {"google_grrr_2026_11": (2016, 2025), "glofas_v4": (2003, 2024)}
SPAN = list(range(1999, 2025))
N_YEARS = 25                                                        # 1999 to 2023, the calibration record


def wname(river, season):
    return f"{SEASON[season][0]} {river.title()}"


def rp_text(n_act, n=N_YEARS):
    """Return period as the analysis page reports it: Weibull (n+1)/m."""
    return f"1-in-{(n + 1) / n_act:.1f}"


def dfmt(x):
    return f"{x.day} {x.strftime('%b')}"


def all_issue_dates(model, river, season, rp, n_req, span, leads=(1, 7)):
    """Year -> sorted issue dates (normalised) on which the ensemble median at the given leads
    put >= n_req of the river's points over their level. Same construction as
    somlib.first_issue_dates, keeping every issue rather than the first."""
    import numpy as np
    rf = L.reforecast(model)
    rf = rf[rf.station.isin(L.TRIGGER_STATIONS[river]) & rf.leadtime_days.between(*leads)
            & rf.valid_time.dt.month.isin(L.SEASONS[season])]
    med = rf.groupby(["issued_time", "valid_time", "station"]).discharge.median().unstack("station")
    thr = L.model_thresholds(model, river, season, rp)
    cols = [c for c in thr.index if c in med.columns and not np.isnan(thr[c])]
    votes = (med[cols] >= thr[cols]).sum(axis=1)
    hit = votes[votes >= n_req].reset_index()
    hit.columns = ["issued", "valid", "votes"]
    hit["year"] = hit["valid"].dt.year
    out = {}
    for y, g in hit.groupby("year"):
        if y in span:
            out[y] = sorted(set(g["issued"].dt.normalize()))
    return out


# ---------------------------------------------------------------- inputs already computed
metrics = json.load(open(S / "metrics.json"))
win = {w["window"]: w for w in metrics["windows"]}
station = json.load(open(S / "station_metrics.json"))
swalim_tl = json.load(open(S / "swalim_timeline.json"))
fallback = json.load(open(S / "obs_fallback.json"))["rows"]
G24 = json.load(open(S / "gu2024_issue.json"))
rp3c = pd.DataFrame(json.load(open(S / "rp3_corr.json")))
rp3t = pd.DataFrame(json.load(open(S / "rp3_track.json")))          # tracking, 1-in-3 seasons only
# range of each window value when the flood seasons are drawn again with replacement
_tci, _cci = json.load(open(S / "rp3_track_ci.json")), json.load(open(S / "rp3_corr_ci.json"))
assert _tci["n_boot"] == _cci["n_boot"] and _tci["percentiles"] == _cci["percentiles"] == [5, 95], (_tci["n_boot"], _cci["n_boot"])
CI_N = _tci["n_boot"]
track_ci = {tuple(k.split("|")): (v["lo"], v["hi"]) for k, v in _tci["windows"].items()}
agree_ci = {tuple(k.split("|")): (v["lo"], v["hi"]) for k, v in _cci["windows"].items()}
index_html = (PAGE / "index.html").read_text(encoding="utf-8")
index_text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", re.sub(r"<script.*?</script>", " ", index_html, flags=re.S)))

# ---------------------------------------------------------------- step 1: floods on the gauges
flood, severe = {}, {}
for river, season in WINDOWS:
    w = win[wname(river, season)]
    flood[(river, season)] = set(w["flood_years"]); severe[(river, season)] = set(w["severe_years"])
flood_all = set().union(*flood.values()); severe_all = set().union(*severe.values())

# ---------------------------------------------------------------- step 4/5: activations at the rule
act = {}
for river, season in WINDOWS:
    w = win[wname(river, season)]
    act[(river, season)] = set(w["models"][CAL[season]]["activations"])
env_years = set().union(*act.values())
env_page = set(metrics["envelope"]["activations"])
assert env_years == env_page, ("envelope mismatch", sorted(env_years), sorted(env_page))
sev_caught = len(env_years & severe_all)
outside = sorted(env_years - flood_all)
per_river = {r: set().union(*(act[(r, s)] for s in ("deyr", "gu"))) for r in ("juba", "shabelle")}
per_season = {s: set().union(*(act[(r, s)] for r in ("juba", "shabelle"))) for s in ("deyr", "gu")}
# a bimodal year: a year reached in both Gu and Deyr counts as two activations (the amount is released per season)
act_pairs = {(s_, y_) for s_ in ("deyr", "gu") for y_ in per_season[s_]}
n_act = len(act_pairs)
both_seasons = sorted(per_season["deyr"] & per_season["gu"])
river_pairs = {r_: {(s_, y_) for s_ in ("deyr", "gu") for y_ in act[(r_, s_)]} for r_ in ("juba", "shabelle")}


def pt(pairs):
    """Years of a set of (season, year), marking a year present in both seasons."""
    ys = sorted({y_ for _, y_ in pairs})
    return ", ".join(f"{y_} (Gu and Deyr)" if {("gu", y_), ("deyr", y_)} <= set(pairs) else str(y_) for y_ in ys) or "none"


twice_txt = (f" {' and '.join(map(str, both_seasons))} count{'s' if len(both_seasons) == 1 else ''} twice: the mechanism activates in both Gu and Deyr that year."
             if both_seasons else "")
rate_env = rp_text(n_act)
severe_pairs = {(s_, y_) for (r_, s_), ys_ in severe.items() for y_ in ys_}
severe_missed = sorted(severe_pairs - act_pairs, key=lambda p_: (p_[1], p_[0]))
# severe coverage is counted by season (decided 2026-12-08), the way activations are
flood_pairs = {(s_, y_) for (r_, s_), ys_ in flood.items() for y_ in ys_}
severe_txt = (f"It reaches {len(severe_pairs & act_pairs)} of the {len(severe_pairs)} severe seasons: "
              + ", ".join(f"{s_.title()} {y_}" for s_, y_ in severe_missed) + (" is" if len(severe_missed) == 1 else " are") + " not reached."
              if severe_missed else f"It reaches all {len(severe_pairs)} severe seasons.")
rate_river = {r: rp_text(len(v)) for r, v in river_pairs.items()}
rate_season = {s: rp_text(len(v)) for s, v in per_season.items()}
# readiness leg as it runs live (src/monitoring/evaluate.py): GloFAS v4 ensemble median at leads 8 to 12,
# one issue at a time, levels from the v4 reanalysis at min(window rp, cap), on the 8-12 reforecast archive
_rf = pd.read_parquet(L.P / "reforecast_glofas_v4_lead8_12.parquet")
_rf["issued_time"] = pd.to_datetime(_rf["issued_time"]); _rf["valid_time"] = pd.to_datetime(_rf["valid_time"])
_rf = _rf[_rf.leadtime_days.between(*READINESS_LEADS)]
RSPAN = set(_rf.valid_time.dt.year.unique())
_med = _rf.groupby(["issued_time", "valid_time", "station"]).discharge.median().unstack("station")
ready_years, ready_by_window = set(), {}
for _r, _s in WINDOWS:
    _rp, _n = RULE[(_r, _s)]
    _lev = L.model_thresholds("glofas_v4", _r, _s, min(_rp, READINESS_RP_CAP))
    _m = _med[_med.index.get_level_values("valid_time").month.isin(L.SEASONS[_s])]
    _cols = [c for c in _lev.index if c in _m.columns and not pd.isna(_lev[c])]
    _v = (_m[_cols] >= _lev[_cols]).sum(axis=1)
    ready_by_window[(_r, _s)] = sorted(set(_v[_v >= _n].index.get_level_values("valid_time").year))
    ready_years |= set(ready_by_window[(_r, _s)])
either_years = ready_years | (env_years & RSPAN)
# the SWALIM route: a moderate or higher flood risk bulletin for either river reaches readiness.
# Counted here only in seasons the two-gauge benchmark calls a flood (swalim_seasons.json, the
# bulletin archive read season by season, 2006-2023); bulletins in other seasons are listed but
# not counted.
_sw = json.load(open(S / "swalim_seasons.json"))
SW_LEVELS = ["moderate", "high", "bank full"]
_sw_seasons = {(x["season"].split()[0].lower(), int(x["season"].split()[1])) for x in _sw["seasons"] if x["level"] in SW_LEVELS}
_flood_seasons = set()
for _r, _s in WINDOWS:
    _fl, _sv, _ = L.benchmark(_r, _s)
    _flood_seasons |= {(_s, _y) for _y in _fl}
swalim_flood_years = {y for (s_, y) in _sw_seasons if (s_, y) in _flood_seasons}
swalim_other_years = {y for (s_, y) in _sw_seasons if (s_, y) not in _flood_seasons} - swalim_flood_years
ready_sw_years = ready_years | (swalim_flood_years & RSPAN)
ready_pairs = {(s_, y_) for (_, s_), ys_ in ready_by_window.items() for y_ in ys_}
sw_pairs = {(s_, y_) for (s_, y_) in _sw_seasons if (s_, y_) in _flood_seasons and y_ in RSPAN}
ready_sw_pairs = ready_pairs | sw_pairs
rate_ready_sw = rp_text(len(ready_sw_pairs), n=len(RSPAN))
assert len(RSPAN) == 21 and 5 <= len(ready_years) <= 12 and env_years <= RSPAN | {1999, 2000, 2001, 2002}, (len(ready_years), sorted(env_years))
rate_ready, rate_either = rp_text(len(ready_pairs), n=len(RSPAN)), rp_text(len(either_years), n=len(RSPAN))
# cross-check against the analysis page's own headline tiles
assert f"{rate_env} overall action return period" in index_text, rate_env
assert f"{rate_season['deyr']} / {rate_season['gu']} per season" in index_text, rate_season
assert sev_caught == len(severe_all) == 7, (sev_caught, len(severe_all))
outside_txt = (f"{'once' if len(outside) == 1 else str(len(outside)) + ' times'} in a year with no gauge flood ({', '.join(map(str, outside))})"
               if outside else "in no year without a gauge flood")

# ---------------------------------------------------------------- step 6: forecasts, flood by flood
V4_2024 = {r: (pd.Timestamp(f"2024 {G24[r]['v4_fc_issue'][0]}") if G24[r]["v4_fc_issue"][0] else None) for r in ("juba", "shabelle")}


def verdict(first_onset, when, year, model):
    lo, hi = ARCHIVE[model]
    if not (lo <= year <= hi):
        return ("na", "no archive", None)
    if when is None:
        return ("never", "rule never met", None)
    lead = (first_onset - when).days
    return ("before", f"{lead} d before", lead) if lead > 0 else ("same", "same day", 0) if lead == 0 else ("after", f"{-lead} d after", lead)


fb_rows, fb_tot = {}, {}
for season in ("deyr", "gu"):
    onset, sev_s, fc, fc_all, first1 = {}, {}, {"google_grrr_2026_11": {}, "glofas_v4": {}}, {}, {}
    for river in ("juba", "shabelle"):
        rp, n = RULE[(river, season)]
        onset[river] = L.gauge_crossings(river, season, 3, span=SPAN)
        first1.setdefault(river, L.gauge_crossings(river, season, 3, n_req=1, span=SPAN))   # day the river's FIRST gauge crossed
        sev_s[river] = set(L.severe_onsets(river, season, span=SPAN))
        for mdl in fc:
            fc[mdl][river] = {y: v[0] for y, v in L.first_issue_dates(mdl, river, season, rp, n, span=SPAN, leads=(1, 7)).items()}
            fc_all.setdefault(mdl, {})[river] = all_issue_dates(mdl, river, season, rp, n, SPAN)
        if season == "gu" and V4_2024[river] is not None:
            fc["glofas_v4"][river][2024] = V4_2024[river]
            fc_all["glofas_v4"][river][2024] = [V4_2024[river]]          # only the first is archived for 2024
    years = sorted({y for r in onset for y in onset[r] if y in SPAN and (season == "gu" or y <= 2023)})
    # the 1999-2023 flood years must agree with the benchmark used everywhere else
    assert {y for y in years if y <= 2023} == set().union(*(flood[(r, season)] for r in ("juba", "shabelle"))), season
    # Deyr 2020 is not shown (decided 2026-12-08): the Shabelle window does not activate that season
    # on its design record at 1-in-5
    if season == "deyr":
        years = [y for y in years if y != 2020]
    rows, tot, h2h, n_both = [], {k: {} for k in fc}, {k: 0 for k in fc}, 0
    for y in years:
        flooded = [r for r in onset if y in onset[r]]
        first = min(onset[r][y] for r in flooded)
        r0 = min(flooded, key=lambda r_: onset[r_][y])                        # the river whose second gauge set the reference day
        first_gauge_before = (first - first1[r0][y]).days                     # days the river's first gauge crossed ahead of its second
        assert first_gauge_before >= 0, (y, r0, first_gauge_before)
        rec = {"year": y, "rivers": [r.title() for r in flooded], "severe": any(y in sev_s[r] for r in flooded), "first_onset": dfmt(first),
               "first_gauge_before": first_gauge_before}
        leads = {}
        for mdl in fc:
            c = {r: fc[mdl][r][y] for r in fc[mdl] if y in fc[mdl][r]}
            when, river = (min(c.values()), min(c, key=c.get)) if c else (None, None)
            kind, text, lead = verdict(first, when, y, mdl)
            issues = sorted({d for r_ in fc_all.get(mdl, {}) for d in fc_all[mdl][r_].get(y, [])})
            rec[mdl] = {"kind": kind, "text": text, "river": river.title() if river else None, "when": dfmt(when) if when is not None else None,
                        "lead": lead, "all_leads": [(first - d_).days for d_ in issues], "n_issues": len(issues)}
            tot[mdl][kind] = tot[mdl].get(kind, 0) + 1
            leads[mdl] = (kind, lead)
        g, v = leads["google_grrr_2026_11"], leads["glofas_v4"]
        rec["first"] = ""
        if g[0] != "na" and v[0] != "na":
            n_both += 1
            gl = g[1] if g[1] is not None else -999; vl = v[1] if v[1] is not None else -999
            rec["first"] = "Google" if gl > vl else "GloFAS v4" if vl > gl else ("tie" if g[1] is not None else "neither")
            if gl > vl: h2h["google_grrr_2026_11"] += 1
            elif vl > gl: h2h["glofas_v4"] += 1
        rows.append(rec)
    fb_rows[season], fb_tot[season] = rows, {"per_model": tot, "head_to_head": h2h, "n_both": n_both, "n": len(rows), "n_severe": sum(r["severe"] for r in rows),
                                             "n_g": sum(r["google_grrr_2026_11"]["kind"] != "na" for r in rows), "n_v": sum(r["glofas_v4"]["kind"] != "na" for r in rows)}
json.dump({"rows": fb_rows, "totals": fb_tot}, open(S / "summary_rows.json", "w"), indent=1, default=str)
FB_D, FB_G = fb_tot["deyr"], fb_tot["gu"]

# ---------------------------------------------------------------- step 3: agreement in flood seasons
agree = {}
for river, season in WINDOWS:
    g = rp3c[(rp3c.river == river) & (rp3c.season == season)]
    agree[(river, season)] = {m: float(g[m].median()) for m in ("google_grrr_2026_11", "glofas_v5", "glofas_v4")} | {"n": (int(g.n_flood_seasons.min()), int(g.n_flood_seasons.max()))}
pooled = {m: float(rp3c[m].median()) for m in ("google_grrr_2026_11", "glofas_v5", "glofas_v4")}


def _med(v):
    v = sorted(v); m_ = len(v) // 2
    return v[m_] if len(v) % 2 else (v[m_ - 1] + v[m_]) / 2


track = {}
for river, season in WINDOWS:
    g_ = rp3t[(rp3t.river == river) & (rp3t.season == season)]
    assert len(g_) == len(STATIONS[river].split(", ")), (river, season)
    track[(river, season)] = {m: float(g_[m].median()) for m in ("google_grrr_2026_11", "glofas_v5")}
track_season = {(s, m): float(rp3t[rp3t.season == s][m].median()) for s in ("deyr", "gu") for m in ("google_grrr_2026_11", "glofas_v5")}
TRACK_TXT = (f"In Deyr the two sources track the gauges about equally: Google {track_season[('deyr', 'google_grrr_2026_11')]:.2f}, "
             f"GloFAS {track_season[('deyr', 'glofas_v5')]:.2f}. In Gu, Google tracks them more closely: "
             f"{track_season[('gu', 'google_grrr_2026_11')]:.2f} against {track_season[('gu', 'glofas_v5')]:.2f}.")
assert abs(track_season[("deyr", "google_grrr_2026_11")] - track_season[("deyr", "glofas_v5")]) <= 0.05, "Deyr tracking is no longer close: reword TRACK_TXT"
assert track_season[("gu", "google_grrr_2026_11")] - track_season[("gu", "glofas_v5")] > 0.05, "Gu tracking is no longer apart: reword TRACK_TXT"
rank_season = {(s_, m_): float(rp3c[rp3c.season == s_][m_].median()) for s_ in ("deyr", "gu") for m_ in ("google_grrr_2026_11", "glofas_v5")}
lead_band = json.load(open(S / "lead_band_design.json"))
FADE = {int(k_): v for k_, v in lead_band["fade_share_of_day1"].items()}
# counted by season. Deyr 2020 is left out, as in the forecast replay (decided 2026-12-09): the Shabelle
# window does not activate that season at 1-in-5 on its design record
_BAND_OUT = ("deyr", 2020)
_band_sev = {tuple(p) for p in lead_band["severe_season_list"]}
assert len(_band_sev) == lead_band["n_severe_seasons"], _band_sev
BAND = {}
for k_, v in lead_band["bands"].items():
    _p = {tuple(p) for p in v["season_list"]}
    assert (len(_p), len(_p & _band_sev)) == (v["n_seasons"], v["severe_seasons"]), k_
    BAND[k_] = (len(_p - {_BAND_OUT}), len((_p & _band_sev) - {_BAND_OUT}))
BAND_SPAN = lead_band["span"]; BAND_SEVERE = len(_band_sev - {_BAND_OUT})
assert BAND_SPAN == [2003, 2023] and lead_band["fade_years"] == [2003, 2023], (BAND_SPAN, lead_band["fade_years"])
assert 0.85 <= FADE[7] <= 0.92 and 0.68 <= FADE[12] <= 0.78, FADE
assert BAND["1-7"][0] > BAND["8-12"][0] and BAND["1-7"][1] > BAND["8-12"][1], BAND
_iss4 = L.reforecast("glofas_v4").issued_time.drop_duplicates(); GLOFAS_ISSUES = int(_iss4.groupby(_iss4.dt.year).size().median())
_issg = L.reforecast("google_grrr_2026_11").issued_time.drop_duplicates(); GOOGLE_ISSUES = int(_issg.groupby(_issg.dt.year).size().median())
assert 100 <= GLOFAS_ISSUES <= 110 and GOOGLE_ISSUES >= 360, (GLOFAS_ISSUES, GOOGLE_ISSUES)
adopted_station = [r for r in station if r["adopted"]]
lag_min, lag_max = min(r["lag_days"] for r in adopted_station), max(r["lag_days"] for r in adopted_station)
# what each source's record does at the windows' rules, for the paragraph under the comparison table
rec = {}
for _r, _s in WINDOWS:
    for _m in ("google_grrr_2026_11", "glofas_v5"):
        _a = set(win[wname(_r, _s)]["models"][_m]["activations"])
        rec[(_r, _s, _m)] = (len(_a), sorted(_a - flood[(_r, _s)]), sorted(flood[(_r, _s)] - _a))


def rec_txt(season, m):
    """'N years on the Juba (K without a gauge flood: years) and N on the Shabelle (...)'"""
    out = []
    for r_ in ("juba", "shabelle"):
        n_, nf_, _ = rec[(r_, season, m)]
        out.append(f"{n_} year{'s' if n_ != 1 else ''} on the {r_.title()} "
                   + (f"({len(nf_)} without a gauge flood: {', '.join(map(str, nf_))})" if nf_ else "(none without a gauge flood)"))
    return " and ".join(out)

# ---------------------------------------------------------------- step 7: SWALIM
both_flag = [t for t in swalim_tl if " d before " in t["vs_trigger"]]
sw_first = sum(1 for t in both_flag if t["vs_trigger"].startswith("SWALIM"))
sw_only = [t for t in swalim_tl if t["vs_trigger"].startswith("SWALIM only")]

# ---------------------------------------------------------------- step 8: fail-safe
fs_only = [r for r in fallback if r["bank1"] and not r["trigger"]]
fs_both = [r for r in fallback if r["bank1"] and r["trigger"] and r["bank1_vs_trigger"] is not None]

# ================================================================ figures
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False})


def fig_agreement():
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.3), sharey=True)
    labels = [wname(r, s) for r, s in WINDOWS]
    panels = [(axes[0], track, track_ci, (0.3, 1.0), "Tracking: day to day, in the 1-in-3 flood seasons", "tracking correlation, model against gauge"),
              (axes[1], agree, agree_ci, (-1.05, 1.05), "Ranking: order of the 1-in-3 floods by size", "ranking correlation, model against gauge")]
    for ax, data, ci, xlim, title, xlabel in panels:
        for i, (r, s) in enumerate(WINDOWS):
            for m, dy in (("google_grrr_2026_11", .13), ("glofas_v5", -.13)):
                v = data[(r, s)][m]
                lo, hi = ci[(r, s, m)]
                assert xlim[0] <= lo <= v <= hi <= xlim[1], (r, s, m, lo, v, hi, xlim)
                ax.plot([lo, hi], [i + dy, i + dy], "-", color=COL[m], lw=2.2, alpha=.55, solid_capstyle="butt", zorder=2)
                chosen = (m == CAL[s])
                ax.plot([v], [i + dy], "o", color=COL[m], ms=9 if chosen else 7, mec=("#111827" if chosen else "white"),
                        mew=(1.6 if chosen else .8), zorder=4 if chosen else 3)
            if i < 3:
                ax.axhline(i + .5, color="#eef1f4", lw=1)
        ax.axvline(0, color="#9ca3af", lw=1, ls=":")
        ax.set_xlim(*xlim); ax.set_title(title, fontsize=10, loc="left", color="#111827")
        ax.set_xlabel(xlabel)
        ax.grid(axis="x", color="#eef1f4"); ax.tick_params(length=0)
    axes[0].set_yticks(range(len(labels))); axes[0].set_yticklabels(labels); axes[0].invert_yaxis()
    handles = [Line2D([], [], marker="o", ls="none", color=COL[m], label=("Google Flood Hub" if m == "google_grrr_2026_11" else "GloFAS")) for m in ("google_grrr_2026_11", "glofas_v5")]
    handles.append(Line2D([], [], marker="o", ls="none", color="white", mec="#111827", mew=1.6, ms=9, label="ringed: the source the window runs on"))
    handles.append(Line2D([], [], ls="-", color="#6b7280", lw=2.2, alpha=.55, label="line: 90% confidence interval"))
    fig.legend(handles=handles, loc="lower left", frameon=False, ncol=4, bbox_to_anchor=(0.01, 0.93), fontsize=8.6)
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(FIGS / "s_agreement.png", dpi=150, bbox_inches="tight", pad_inches=0.12); plt.close(fig)


def fig_activations():
    fig, ax = plt.subplots(figsize=(10.4, 2.9))
    yrs = list(range(1999, 2024))
    for i, (r, s) in enumerate(WINDOWS):
        for y in yrs:
            f, sv, a = y in flood[(r, s)], y in severe[(r, s)], y in act[(r, s)]
            if f:
                ax.plot([y], [i], "s", color="#cbd5e1" if not sv else COL["gauge"], ms=11 if sv else 9, zorder=2)
            if a:
                ax.plot([y], [i], "o", color=COL[CAL[s]], ms=5.5, mec="white", mew=.8, zorder=4)
    ax.set_yticks(range(len(WINDOWS))); ax.set_yticklabels([wname(r, s) for r, s in WINDOWS]); ax.invert_yaxis()
    ax.set_xticks(yrs); ax.set_xticklabels([str(y)[2:] for y in yrs], fontsize=8.5); ax.set_xlim(1998.4, 2023.6)
    ax.grid(axis="x", color="#f1f5f9"); ax.tick_params(length=0)
    ax.legend(handles=[Line2D([], [], marker="s", ls="none", color="#cbd5e1", ms=9, label="gauge flood season (two gauges over 1-in-3)"),
                       Line2D([], [], marker="s", ls="none", color=COL["gauge"], ms=11, label="severe (two gauges over 1-in-5)"),
                       Line2D([], [], marker="o", ls="none", color=COL["glofas_v5"], label="window activates, GloFAS"),
                       Line2D([], [], marker="o", ls="none", color=COL["google_grrr_2026_11"], label="window activates, Google Flood Hub")],
              loc="lower left", frameon=False, ncol=2, bbox_to_anchor=(0, 1.0), fontsize=8.6, columnspacing=2.0)
    fig.tight_layout(); fig.savefig(FIGS / "s_activations.png", dpi=150, bbox_inches="tight", pad_inches=0.12); plt.close(fig)


def fig_leads():
    rows = [(s, r) for s in ("deyr", "gu") for r in fb_rows[s]]
    fig, ax = plt.subplots(figsize=(8.4, 0.34 * len(rows) + 1.4))
    ax.axvspan(-7.5, -0.5, color="#dcfce7", alpha=.8, zorder=0); ax.axvspan(-12.5, -7.5, color="#f0fdf4", alpha=.9, zorder=0)
    ax.axvline(0, color="#374151", lw=1.2)
    labels = []
    for i, (s, r) in enumerate(rows):
        labels.append(f"{SEASON[s][0]} {r['year']}{' *' if r['severe'] else ''}")
        for m, dy in (("google_grrr_2026_11", .17), ("glofas_v4", -.17)):
            v = r[m]
            if v["kind"] == "na":
                continue
            if v["lead"] is None:
                ax.plot([22], [i + dy], "x", color=COL[m], ms=7, mew=1.6, zorder=3)
            else:
                later = [max(min(-ld, 21), -21) for ld in v.get("all_leads", []) if ld != v["lead"]]
                if later:
                    ax.plot(later, [i + dy] * len(later), "|", color=COL[m], ms=9, mew=1.3, alpha=.5, zorder=2)
                x = max(min(-v["lead"], 21), -21)              # negative = before the flood
                ax.plot([x], [i + dy], "o", color=COL[m], ms=7, mec="white", mew=.8, zorder=3)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(labels); ax.invert_yaxis()
    ax.set_xlim(-22, 23.5); ax.set_xticks([-21, -14, -7, 0, 7, 14, 21])
    ax.set_xticklabels(["21 d before", "14 d before", "7 d before", "second gauge\nover 1-in-3", "7 d after", "14 d after", "21 d after"], fontsize=8.5)
    ax.set_xlabel("days before (left) and after (right) the river's second gauge crossed its own 1-in-3 level", fontsize=8.8, color="#374151")
    ax.text(-4, -0.9, "action window", color="#166534", fontsize=8.5, ha="center"); ax.text(-10, -0.9, "readiness", color="#4d7c0f", fontsize=8.5, ha="center")
    ax.grid(axis="x", color="#f1f5f9"); ax.tick_params(length=0)
    ax.legend(handles=[Line2D([], [], marker="o", ls="none", color=COL["google_grrr_2026_11"], label="Google Flood Hub forecast, first issue meeting the rule"),
                       Line2D([], [], marker="o", ls="none", color=COL["glofas_v4"], label="GloFAS v4 forecast (the version running live)"),
                       Line2D([], [], marker="|", ls="none", color="#6b7280", ms=9, mew=1.3, alpha=.6, label="every later issue that also met the rule"),
                       Line2D([], [], marker="x", ls="none", color="#6b7280", mew=1.6, label="rule never met (shown at right edge)")],
              loc="lower left", frameon=False, ncol=2, bbox_to_anchor=(0, 1.02), fontsize=8.6)
    fig.tight_layout(); fig.savefig(FIGS / "s_leads.png", dpi=150, bbox_inches="tight", pad_inches=0.12); plt.close(fig)


fig_agreement(); fig_leads()

# ================================================================ HTML helpers
CSS = """
:root{--ink:#111827;--muted:#6b7280;--rule:#e5e7eb;--green:#1f6f5f;--ok:#166534;--okbg:#dcfce7;--late:#9a3412;--latebg:#ffedd5;--miss:#991b1b;--missbg:#fee2e2;--na:#6b7280;--nabg:#f3f4f6}
body{margin:0;font:15px/1.6 -apple-system,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;color:var(--ink);background:#fff}
html,body{overflow-x:hidden}
header{background:var(--green);color:#fff;padding:40px 0 30px}
.wrap{max-width:980px;margin:0 auto;padding:0 24px}
header h1{font:700 30px/1.15 Georgia,"Times New Roman",serif;margin:6px 0 12px}
header p{font-size:16.5px;max-width:840px;margin:0;opacity:.95}
header small{opacity:.8;letter-spacing:.02em}
h2{font:700 21px/1.25 Georgia,serif;margin:44px 0 6px}
p{max-width:840px} p.note{color:var(--muted);font-size:13.5px}
.tw{overflow-x:auto;max-width:100%}
table{border-collapse:collapse;width:100%;font-size:13.5px;margin:10px 0 6px}
th{text-align:left;font-weight:600;color:var(--muted);border-bottom:2px solid var(--ink);padding:7px 8px;font-size:12.5px;text-transform:uppercase;letter-spacing:.04em}
td{padding:7px 8px;border-bottom:1px solid var(--rule);vertical-align:top}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums} td.pick{font-weight:700}
thead tr:first-child:not(:last-child) th{border-bottom:none;padding-bottom:3px} thead tr:last-child th{padding-top:5px}
tr.sev td:first-child{font-weight:700}
.tablewrap{overflow-x:auto} table.ai{table-layout:fixed;width:100%;border-collapse:collapse;font-size:10.5px} table.ai th{font-size:9px;letter-spacing:.04em;padding:4px 1px;text-align:center;color:#5e6a6b;text-transform:uppercase;font-weight:700;border-bottom:2px solid #d4eae4;overflow:hidden} table.ai td{padding:3px 1px;text-align:center;border-bottom:1px solid #eef1f1;color:#3f4748;white-space:nowrap;overflow:hidden} table.ai .gl{border-left:2px solid #d4eae4} table.ai .num{font-size:10px} td.yes{background:var(--okbg);color:var(--ok)} td.fl{background:var(--latebg);color:var(--late)} td.sv{background:var(--missbg);color:var(--miss)} figure{margin:22px 0 26px} figure img{max-width:100%;display:block} figcaption{color:var(--muted);font-size:13px;margin-top:8px;max-width:840px}
.pill{display:inline-block;padding:2px 8px;border-radius:999px;font-size:12.5px;font-weight:600;white-space:nowrap}
.before{background:var(--okbg);color:var(--ok)} .same,.after{background:var(--latebg);color:var(--late)} .never{background:var(--missbg);color:var(--miss)} .na{background:var(--nabg);color:var(--na)}
.who{color:var(--muted);font-size:12px;display:block}
ul{max-width:840px} li{margin:5px 0}
footer{color:var(--muted);font-size:13px;margin:40px 0 30px;border-top:1px solid var(--rule);padding-top:14px}
"""
H = []                                                                  # page parts


def add(s): H.append(s)


def table(head, rows, cls=None):
    th = "".join(f'<th{" class=\"n\"" if c.startswith("#") else ""}>{escape(c.lstrip("#"))}</th>' for c in head)
    body = "".join("<tr" + (f' class="{cls(r)}"' if cls else "") + ">" + "".join(f"<td{a}>{c}</td>" for c, a in r) + "</tr>" for r in rows)
    return f"<div class='tw'><table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>"


def n(x): return (x, ' class="n"')
def c(x): return (x, "")
def pick(x): return (x, ' class="n pick"')
def pill(v):
    who = f'<span class="who">{escape(v["river"])}, {escape(v["when"])}</span>' if v["river"] else ""
    return f'<span class="pill {v["kind"]}">{escape(v["text"])}</span>{who}'


yl = lambda ys: ", ".join(str(y) for y in sorted(ys)) or "none"

# ================================================================ the page
add(f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Trigger summary | Somalia riverine flood trigger</title><style>{CSS}
details{{margin:14px 0}} summary{{cursor:pointer;font-weight:600;padding:4px 0;color:var(--green)}}
</style></head><body>
<header><div class="wrap"><small>Somalia Riverine Flood Trigger / summary</small>
<h1>Trigger summary</h1>
<p>Summary of findings from the trigger analysis for the Juba and Shabelle rivers: the trigger, how it performs against the gauge record and the historical forecasts, and what runs live. Figures cover 1999 to 2023 unless stated. The full analysis is on the <a href="index.html" style="color:#fff">trigger analysis page</a>.</p></div></header>
<div class="wrap">""")

add("<h2>Findings</h2><ul>"
    f"<li>Four windows, one forecast source each: GloFAS in Deyr and Google Flood Hub in Gu, with thresholds between 1-in-{min(r for r, _ in RULE.values())} and 1-in-{max(r for r, _ in RULE.values())} at each gauge. Any one window activating releases the allocation.</li>"
    f"<li>On the 1999 to 2023 gauge record the mechanism activates {n_act} times in 25 years ({rate_env}).{twice_txt} {severe_txt} It activates {outside_txt}.</li>"
    f"<li>{TRACK_TXT} Ordering the floods by size: Google {rank_season[('deyr', 'google_grrr_2026_11')]:.2f} and GloFAS {rank_season[('deyr', 'glofas_v5')]:.2f} in Deyr, Google {rank_season[('gu', 'google_grrr_2026_11')]:.2f} and GloFAS {rank_season[('gu', 'glofas_v5')]:.2f} in Gu.</li>"
    f"<li>Replayed on the archived forecasts: of the {FB_G['n_both']} Gu seasons both archives cover, Google met the rule first in {FB_G['head_to_head']['google_grrr_2026_11']} and GloFAS v4 in {FB_G['head_to_head']['glofas_v4']}. Of the {FB_D['n_both']} Deyr seasons, Google was first in {FB_D['head_to_head']['google_grrr_2026_11']} and GloFAS v4 in {FB_D['head_to_head']['glofas_v4']}. In Gu, Google met the rule before the second gauge crossed in {FB_G['per_model']['google_grrr_2026_11'].get('before', 0)} of {FB_G['n_g']} seasons, and on the day or later in {FB_G['per_model']['google_grrr_2026_11'].get('same', 0) + FB_G['per_model']['google_grrr_2026_11'].get('after', 0)}.</li>"
    f"<li>SWALIM's bulletins were first in {sw_first} of {len(both_flag)} seasons where both flagged. A SWALIM moderate flood risk alert also reaches readiness. No return period is given for that route. On the GloFAS forecast, readiness is reached {len(ready_pairs)} times in the {len(RSPAN)} years {min(RSPAN)} to {max(RSPAN)} ({rate_ready}). Action needs a rule that can be backtested.</li></ul>")
add("<h2>The trigger</h2><p>The trigger covers two rivers and two rainy seasons, which gives four windows. Each window runs on one forecast source and one rule. If any one window activates, the full allocation is released.</p>")
add(table(["Window", "Season", "Source", "Rule", "Gauges"],
          [[c(wname(r, s)), c(SEASON[s][1]), c(SOURCE[s]), c(f"{RULE[(r, s)][1]} of {4 if r == 'juba' else 3} gauges forecast over their own 1-in-{RULE[(r, s)][0]} level on the same day"), c(STATIONS[r])] for r, s in WINDOWS]))
add(f"<p class=\"note\">Readiness activates {READINESS_LEADS[0]} to {READINESS_LEADS[1]} days ahead and releases the mobilisation share. It is reached in either of two ways: the GloFAS ensemble median forecast meets the window's rule at those leads, against GloFAS's own level at each station, at the window's return period capped at 1-in-{READINESS_RP_CAP}; or SWALIM issues a moderate flood risk alert for either river. Action activates 1 to 7 days ahead on GloFAS and 1 to 5 days ahead on Google, and releases the rest. Thresholds are fitted on each source's own record.</p>")
add(table(["Window", "Readiness rule, GloFAS forecast", f"Years reached, {min(RSPAN)} to {max(RSPAN)}"],
          [[c(wname(r, s)), c(f"{RULE[(r, s)][1]} of {4 if r == 'juba' else 3} gauges forecast over their own 1-in-{min(RULE[(r, s)][0], READINESS_RP_CAP)} level on the same day, {READINESS_LEADS[0]} to {READINESS_LEADS[1]} days ahead"), c(yl(ready_by_window[(r, s)]) if ready_by_window[(r, s)] else "none")] for r, s in WINDOWS]))
add(table(["Readiness, GloFAS forecast", "Action"], [[c(rate_ready), c(rate_env)]]))
add(f"<p class=\"note\">Return periods of the trigger, Weibull (years + 1) over activations. A year reached in both Gu and Deyr counts as two activations. Action: {n_act} activations in 25 years, 1999 to 2023. Readiness on the GloFAS forecast: {len(ready_pairs)} activations in the {len(RSPAN)} years of forecast archive at leads {READINESS_LEADS[0]} to {READINESS_LEADS[1]}, {min(RSPAN)} to {max(RSPAN)} ({pt(ready_pairs)}). No return period is given for the SWALIM alert route.</p>")
add(f"<p><b>Why action stops at 7 days.</b> Google Flood Hub, the Gu source, forecasts up to 5 days after the day of issue, so the Gu windows read it 1 to 5 days ahead. GloFAS forecasts run longer, but the ensemble's high flows are lower at longer lead times. By day 7 they are about {round((1 - FADE[7]) * 100):d} per cent below the day-1 forecast, and by day 12 about {round((1 - FADE[12]) * 100):d} per cent below. On the GloFAS v4 reforecast run on all four windows at their own return periods (without the readiness cap) over the {BAND_SPAN[1] - BAND_SPAN[0] + 1} years its archive covers at both bands, {BAND_SPAN[0]} to {BAND_SPAN[1]}, the rule activated in {BAND['1-7'][0]} seasons at 1 to 7 days and in {BAND['8-12'][0]} seasons at 8 to 12 days; it reached {BAND['1-7'][1]} of the {BAND_SEVERE} severe seasons at 1 to 7 days and {BAND['8-12'][1]} at 8 to 12 days. Deyr 2020 is not counted: the Shabelle window does not activate that season at 1-in-5 on its design record. Days 8 to 12 are used for readiness rather than action.</p>")

add("<h2>What counts as a flood</h2><p>The trigger is scored against the SWALIM gauge record. A river has a flood season when two of its gauges reach their own 1-in-3 level, and a severe season when two reach their 1-in-5 level. Each gauge's levels are fitted on its own record from 2000 to 2023.</p>")
gap = {}
for river, season in WINDOWS:
    for rp_ in (3, 5):
        c2 = L.gauge_crossings(river, season, rp_, span=SPAN); c1 = L.gauge_crossings(river, season, rp_, n_req=1, span=SPAN)
        gaps = sorted((d2 - c1[y]).days for y, d2 in c2.items() if y <= 2023)
        mid = gaps[len(gaps) // 2] if len(gaps) % 2 else (gaps[len(gaps) // 2 - 1] + gaps[len(gaps) // 2]) / 2
        gap[(river, season, rp_)] = (f"{mid:.0f}", f"{gaps[0]} to {gaps[-1]}")
_fh = ("<tr><th colspan='4'></th>"
       "<th colspan='2' class='n' style='border-bottom:1px solid var(--rule)'>First to second gauge, median</th></tr>"
       "<tr><th>Window</th><th class='n'>Flood seasons</th><th class='n'>Severe seasons</th><th>Years of the severe seasons</th>"
       "<th class='n'>Over 1-in-3</th><th class='n'>Over 1-in-5</th></tr>")
_fb = "".join("<tr>" + f"<td>{wname(r, s)}</td><td class='n'>{len(flood[(r, s)])}</td><td class='n'>{len(severe[(r, s)])}</td><td>{yl(severe[(r, s)])}</td>"
              + "".join(f"<td class='n'>{gap[(r, s, rp_)][0]} day{'' if gap[(r, s, rp_)][0] == '1' else 's'}</td>" for rp_ in (3, 5)) + "</tr>" for r, s in WINDOWS)
add(f"<div class='tw'><table><thead>{_fh}</thead><tbody>{_fb}</tbody></table></div>")
add(f"<p class=\"note\">Across both rivers there are {len(flood_pairs)} flood seasons, of which {len(severe_pairs)} are severe. {L.NOT_SEVERE_NOTE} Gauges are capped at bank full, so the largest floods record the same reading. A season in which only one gauge crosses does not count, as in Gu 2021 at Belet Weyne. The flood is dated from the day the second gauge crosses; the last two columns give the median number of days by which the river's first gauge crossed earlier.</p>")

add(f"<h2>Which source, and why</h2><p>The sources were chosen in August 2026, on the Google model of the time. On that model GloFAS tracked the gauges more closely in Deyr (0.85 against 0.66) and Google in Gu (0.86 against 0.79). Google changed its model on 30 November 2026. The Google figures on this page are from the new model. {TRACK_TXT}</p><p>Three global models were considered. GEOGloWS runs 4 to 10 times too high on the Shabelle and has no forecast archive, and was not taken further. Google Flood Hub and GloFAS were compared with the SWALIM gauges on their own records of the past, Google's retrospective run and GloFAS's version 5 reanalysis, using only the seasons in which the gauge reached its own 1-in-3 level between 2000 and 2023 ({rp3t.n_flood_seasons.min()} to {rp3t.n_flood_seasons.max()} seasons per gauge). Both measures are Spearman correlations, which compare ranks rather than raw values, and both are shown as the median across the river's gauges; ranking needs at least four seasons, which leaves Dollow out of it.</p>"
    "<ul><li><b>Tracking</b> correlates the model's daily flow with the gauge's daily level over every day of those seasons, allowing the model to run ahead of or behind the gauge (the best fit was within ten days for every gauge). A value of 1 means the model rises and falls exactly with the gauge, and 0 means no relation.</li>"
    "<li><b>Ranking</b> correlates how high the model went in each of those seasons with how high the gauge went. It tests whether the model orders the floods by size as the gauge did. A value of 1 means the same order, 0 means no relation, and a value below 0 means the wrong order.</li>"
    "</ul>")
rows = []
season_total = {}
for s in ("deyr", "gu"):
    for r in ("juba", "shabelle"):
        w = win[wname(r, s)]
        row = [c(wname(r, s))]
        for m in ("google_grrr_2026_11", "glofas_v5"):
            row.append(n(f"{track[(r, s)][m]:.2f}"))
        for m in ("google_grrr_2026_11", "glofas_v5"):
            row.append(n(f"{agree[(r, s)][m]:.2f}"))
        row.append(c(SOURCE[s]))
        rows.append(row)
    # season total: either river; a flood year is caught if the model's rule activated on either river
    fl_s = flood[("juba", s)] | flood[("shabelle", s)]
    row = [(f"<b>{SEASON[s][0]}, both rivers</b>", "")]
    for m in ("google_grrr_2026_11", "glofas_v5"):
        row.append((f"<b>{track_season[(s, m)]:.2f}</b>", ' class="n"'))
    for m in ("google_grrr_2026_11", "glofas_v5"):
        g_ = rp3c[rp3c.season == s]
        row.append((f"<b>{g_[m].median():.2f}</b>", ' class="n"'))
    row.append(c(SOURCE[s]))
    rows.append(row)
_body = "".join("<tr>" + "".join(f"<td{a}>{c_}</td>" for c_, a in r) + "</tr>" for r in rows)
_mods = "".join(f'<th class="n">{"Google Flood Hub" if m == "google_grrr_2026_11" else "GloFAS"}</th>' for m in ("google_grrr_2026_11", "glofas_v5"))
add("<div class='tw'><table><thead>"
    "<tr><th></th><th colspan='2' class='n' style='border-bottom:1px solid var(--rule)'>Tracking</th>"
    "<th colspan='2' class='n' style='border-bottom:1px solid var(--rule)'>Ranking</th>"
    "<th></th></tr>"
    f"<tr><th>Window</th>{_mods}{_mods}<th>Chosen</th></tr></thead><tbody>{_body}</tbody></table></div>")
add(f"<figure><img src=\"figs/s_agreement.png\" alt=\"Agreement with the gauges in flood seasons, by window and model\"><figcaption>Tracking on the left and ranking on the right, as in the table. The ringed dot marks the source the window runs on. The line through each dot is the 90% confidence interval, from redrawing the flood seasons at random {CI_N:,} times.</figcaption></figure>")
def rec_cell(r_, s_, m_):
    n_, nf_, _ = rec[(r_, s_, m_)]
    return f"{n_} year{'s' if n_ != 1 else ''}" + (f", {len(nf_)} without a gauge flood ({', '.join(map(str, nf_))})" if nf_ else "")


add("<p>The next table shows in how many years each source's own record activates at each window's rule, 1999 to 2023. How many days before or after the flood each source's forecast met the rule is listed season by season under Checked on the forecasts.</p>")
add(table(["Window", "Google Flood Hub", "GloFAS"],
          [[c(wname(r, s)), c(rec_cell(r, s, "google_grrr_2026_11")), c(rec_cell(r, s, "glofas_v5"))] for r, s in WINDOWS]))

add("<h2>How often it activates</h2><p>Every threshold sits at 1-in-3 or rarer. The table lists the years each window activates on its own record, 1999 to 2023.</p>")
add(table(["", "#Activations, 25 years", "Return period", "Years"],
          [[c(wname(r, s)), n(str(len(act[(r, s)]))), c(rp_text(len(act[(r, s)]))), c(yl(act[(r, s)]))] for r, s in WINDOWS]
          + [[c("Deyr, either window"), n(str(len(per_season["deyr"]))), c(rate_season["deyr"]), c(yl(per_season["deyr"]))],
             [c("Gu, either window"), n(str(len(per_season["gu"]))), c(rate_season["gu"]), c(yl(per_season["gu"]))],
             [c("Whole mechanism"), n(str(n_act)), c(rate_env), c(pt(act_pairs))]]))
add("<p>The Gu return periods are those used with the earlier Google model: Juba 1-in-5 and Shabelle 1-in-6. The levels are refitted on the new model. Both models give four Gu seasons in 1999 to 2023, a return period of 6.5 years.</p>")
assert RULE[("juba", "gu")][0] == 5 and RULE[("shabelle", "gu")][0] == 6 and len(per_season["gu"]) == 4, "the sentence above states these"
ai = json.load(open(PAGE / "activation_impact.json"))          # the analysis page's year-by-year table data
for row in ai["rows"]:
    for r, s in WINDOWS:
        assert (y_ := row["year"]) is not None and (y_ in act[(r, s)]) == bool(row["basins"][r][s]["adopted"]), ("activation mismatch with the analysis table", row["year"], r, s)
AI_JSON = json.dumps({"meta": {"windows": ai["meta"]["windows"]}, "rows": ai["rows"]}, separators=(",", ":"))
add("<p>Activations, impact and response, year by year, as on the analysis page. The trigger column is the peak number of monitored points over their thresholds at the same time that season, filled red where the window activates. RP is the gauge benchmark above: 5yr where two of the river's gauges reached their own 1-in-5 level that season, 3yr where two reached 1-in-3 but not 1-in-5. The table fits each gauge's levels on its record from 2000 to its last reading, which runs into 2024 for some gauges, where the rest of this page stops at 2023; the two differ in one cell, Deyr Juba 2008, 5yr here and 1-in-3 above. EM-DAT is people affected and CERF the allocation from the UN Central Emergency Response Fund in US dollars, each attributed to the river named in the record; an event naming both rivers is counted under both, and an allocation naming neither is shown under both and marked *.</p>")
add('<div class="tablewrap"><table class="ai" id="aiTable"><tr><td>loading</td></tr></table></div>')
add("<script>(function(){var AI_DATA=" + AI_JSON + r""";
function fmtN(v){if(!v)return"";if(v>=1e6)return(v/1e6).toFixed(v>=1e7?0:1)+"M";if(v>=1e3)return Math.round(v/1e3)+"k";return String(v);}
function emShade(v){if(!v)return"";if(v>=1e6)return"background:rgba(142,95,168,.42);";if(v>=2.5e5)return"background:rgba(142,95,168,.26);";return"background:rgba(142,95,168,.13);";}
function cerfShade(v){if(!v)return"";return(v>=8e6?"background:rgba(42,120,214,.30);":"background:rgba(42,120,214,.16);");}
var D=AI_DATA;
var groups=[["juba","gu"],["juba","deyr"],["shabelle","gu"],["shabelle","deyr"]];
var h=[];
h.push("<colgroup><col style='width:40px'>"+groups.map(function(){return "<col style='width:46px'><col style='width:32px'><col style='width:42px'><col style='width:40px'>";}).join("")+"</colgroup>");
h.push('<tr><th rowspan="3" style="vertical-align:bottom">year</th>'+["Juba","Shabelle"].map(function(b){return '<th colspan="8" class="gl" style="font-size:10px">'+b+"</th>";}).join("")+"</tr>");
h.push("<tr>"+groups.map(function(g){var m=D.meta.windows[g[0]+"_"+g[1]];return '<th colspan="4" class="gl">'+g[1].charAt(0).toUpperCase()+g[1].slice(1)+": \u2265"+m.n_req+"/"+m.pool+"</th>";}).join("")+"</tr>");
h.push("<tr>"+groups.map(function(){return '<th class="gl" style="color:#B34036">trigger</th><th title="gauge benchmark: two of the river&#39;s gauges over their own level">RP</th><th style="color:#8E5FA8">EM-DAT</th><th style="color:#2A78D6">CERF</th>';}).join("")+"</tr>");
D.rows.slice().reverse().forEach(function(r){
  var cells=["<td><b>"+r.year+"</b></td>"];
  groups.forEach(function(g){
    var w=r.basins[g[0]][g[1]];var m=D.meta.windows[g[0]+"_"+g[1]];
    if(w.adopted)cells.push('<td class="gl" style="background:rgba(179,64,54,.30)" title="trigger activates: '+w.n+" of "+m.pool+' points over their thresholds (requires '+m.n_req+')"><b style="color:#7A241C">'+w.n+"</b></td>");
    else cells.push('<td class="gl"'+(w.n?' title="'+w.n+" of "+m.pool+' points over their thresholds"':"")+">"+(w.n?w.n:'<span style="color:#c9cfd6">0</span>')+"</td>");
    if(w.bench==="severe")cells.push('<td style="background:rgba(179,64,54,.14)" title="two of the river&#39;s gauges over their own 1-in-5 level"><span style="color:#B34036;font-weight:700">5yr</span></td>');
    else if(w.bench==="moderate")cells.push('<td style="background:rgba(244,169,59,.18)" title="two of the river&#39;s gauges over their own 1-in-3 level"><span style="color:#B8860B;font-weight:500">3yr</span></td>');
    else cells.push('<td style="color:#c9cfd6"></td>');
    var e=w.emdat;
    cells.push('<td class="num" style="'+emShade(e&&e.aff)+'"'+(e?' title="'+fmtN(e.aff)+' affected'+(e.deaths?", "+e.deaths+" deaths":"")+(e.multi?"; incl. multi-river event(s) counted under both rivers":"")+'"':"")+">"+(e?fmtN(e.aff):"")+"</td>");
    var c2=w.cerf;
    cells.push('<td class="num" style="'+cerfShade(c2&&c2.usd)+'"'+(c2?' title="US$ '+c2.usd.toLocaleString()+(c2.unattr?"; river not stated in the allocation narrative - shown under both":"")+'"':"")+">"+(c2?fmtN(c2.usd)+(c2.unattr?"*":""):"")+"</td>");
  });
  h.push("<tr>"+cells.join("")+"</tr>");
});
document.getElementById("aiTable").innerHTML=h.join("");
})();</script>""")

d, g = FB_D, FB_G
add(f"<h2>Checked on the forecasts</h2><p>The tests above use each model's record of the past, whereas the trigger runs on forecasts. The historical forecasts were therefore replayed to find the day the alert would have gone out, 1 to 7 days ahead (1 to 5 on Google), and that day was compared with the day the flood season began at the gauges, which is the day the river's second gauge crossed its own 1-in-3 level (the first gauge may have crossed days earlier). Either river counts. Only Google Flood Hub (2016 to 2025) and GloFAS v4 (2003 to 2023, plus the live Gu 2024 forecasts) have archives. The seasons shown run to Deyr 2023 and Gu 2024. Google's archive is read as its live feed serves it, 1 to 5 days after the day of issue. GloFAS's archive holds two issue days a week ({GLOFAS_ISSUES} a year) where Google's holds every day, so replayed GloFAS lead times are coarser by up to three days. The live GloFAS forecast is daily.</p>")
add("<figure><img src=\"figs/s_leads.png\" alt=\"Lead time of the first forecast issue meeting the rule, per flood season\"><figcaption>One row per flood season, with severe seasons starred. The green band is the action window and the pale green band is readiness. The dot is the first forecast issue that met the rule, and the ticks are every later issue that met it. Points left of the zero line went out before the second gauge crossed, and points to the right went out after it. Deyr 2020 is not shown: the Shabelle window does not activate that season at 1-in-5 on its design record.</figcaption></figure>")
def _ba(tot_, m_):
    return tot_["per_model"][m_].get("before", 0), tot_["per_model"][m_].get("same", 0) + tot_["per_model"][m_].get("after", 0), tot_["per_model"][m_].get("never", 0)


_dv, _dg, _gv, _gg = _ba(d, "glofas_v4"), _ba(d, "google_grrr_2026_11"), _ba(g, "glofas_v4"), _ba(g, "google_grrr_2026_11")
add("<p>The table counts the flood seasons each archive covers, by when the first forecast meeting the rule was issued.</p>")
add(table(["Season", "Forecast", "#Seasons covered", "#Before the second gauge crossed", "#On the day or later", "#Rule never met"],
          [[c("Deyr"), c("GloFAS v4"), n(str(d["n_v"])), n(str(_dv[0])), n(str(_dv[1])), n(str(_dv[2]))],
           [c("Deyr"), c("Google Flood Hub"), n(str(d["n_g"])), n(str(_dg[0])), n(str(_dg[1])), n(str(_dg[2]))],
           [c("Gu"), c("GloFAS v4"), n(str(g["n_v"])), n(str(_gv[0])), n(str(_gv[1])), n(str(_gv[2]))],
           [c("Gu"), c("Google Flood Hub"), n(str(g["n_g"])), n(str(_gg[0])), n(str(_gg[1])), n(str(_gg[2]))]]))
add(f"<p>Where both archives cover the season, GloFAS v4 met the rule first in {d['head_to_head']['glofas_v4']} of {d['n_both']} Deyr seasons and {g['head_to_head']['glofas_v4']} of {g['n_both']} Gu seasons. Google was first in {d['head_to_head']['google_grrr_2026_11']} and {g['head_to_head']['google_grrr_2026_11']}.</p>")
rows6 = [[c(f"{SEASON[s][0]} {r['year']}{' *' if r['severe'] else ''}"), c(" and ".join(r["rivers"])), c(r["first_onset"]), c(pill(r["google_grrr_2026_11"])), c(pill(r["glofas_v4"])), c(escape(r["first"]))] for s in ("deyr", "gu") for r in fb_rows[s]]
add("<p>Season by season, the first forecast that met the rule, counted in days before or after the second gauge crossed:</p>"
    + table(["Season", "River(s) that flooded", "Second gauge over 1-in-3", "Google Flood Hub forecast", "GloFAS v4 forecast", "First"], rows6))

add(f"<h2>SWALIM's alerts</h2><p>SWALIM's bulletins were first in {sw_first} of the {len(both_flag)} seasons in which both SWALIM and the window's source flagged, and SWALIM alone flagged in {len(sw_only)} further seasons. First means the bulletin date against the day the window's rule was met on the source's own record, since GloFAS version 5 has no forecast archive. The bulletins are issued ahead of the flood, and a SWALIM moderate flood risk alert for either river activates readiness. They cannot carry the action phase, because CERF needs an activation basis that can be backtested and the bulletins are expert judgement rather than a fixed rule.</p>")
rows7 = [[c(t_["season"]), c(t_["river"]), c(t_["swalim_first"] or "no bulletin"), c(t_["vs_trigger"].replace("never crossed", "rule never met on its record"))] for t_ in swalim_tl]
add("<details><summary>SWALIM against the window's source, season by season</summary>" + table(["Season", "River", "SWALIM first bulletin", "Who was first"], rows7) + "</details>")

add("<h2>What runs live, and what is open</h2><ul>"
    "<li><b>Google Flood Hub serves all seven points.</b> Google changed its model on 30 November 2026. It serves the same seven river reaches under new identifiers, and the Gu levels were refitted on the new model's record. Dollow reads the Juba main stem, as it has since 15 September 2026. Each daily issue covers 2 days back and 5 days ahead.</li>"
    "<li><b>Two gauges have stopped reporting.</b> Bardheere has not reported since 30 November 2023 and Bualle since 14 March 2024.</li>"
    "<li><b>Impact years are not yet defined.</b> The benchmark is gauge levels rather than people affected: 2021 has 400,000 people affected with no gauge flood. Each window holds three to five severe seasons, so one event changes a window's scores.</li></ul>")
add("</div></body></html>")

html = "".join(H)
OUT.write_text(html, encoding="utf-8")

# ================================================================ consistency checks on the rendered page
vis = html
assert "—" not in vis, "em dash on the page"
assert "fail-safe" not in vis and "fail safe" not in vis, "fail-safe still on the page"
assert "seasonal peak" not in vis, "seasonal peaks wording on the page"
for word in (" fired", " fires ", " basin", " product"):
    assert word not in vis, f"forbidden word {word!r}"
for f in re.findall(r'figs/([^"]+)"', vis):
    assert (FIGS / f).exists(), f"missing figure {f}"
design_tbl = re.search(r"<h2>The trigger</h2>.*?</table>", vis, re.S).group(0)
assert not re.search(r"\bv[45]\b", design_tbl), "version in the trigger table"
for tbl in re.findall(r"<table>.*?</table>", vis, re.S):
    names = re.findall(r"<td>(Deyr|Gu) (?:Juba|Shabelle)</td>", tbl)
    if names:
        assert names.index("Gu") > names.index("Deyr") if "Gu" in names and "Deyr" in names else True
        assert all(x == "Deyr" for x in names[:names.index("Gu")]) if "Gu" in names else True, "Deyr rows must precede Gu rows"
print("wrote", OUT.name, "| checks passed")
print(f"envelope {n_act} in {N_YEARS} = {rate_env}; per river {rate_river}; severe seasons {len(severe_pairs & act_pairs)} of {len(severe_pairs)}; outside {outside}")
print("agreement pooled", {NICE[k]: round(v, 2) for k, v in pooled.items()}, "| lag", lag_min, lag_max)
print("SWALIM first", sw_first, "of", len(both_flag), "| only", len(sw_only), "| fail-safe only", [(r['window'], r['year']) for r in fs_only])
