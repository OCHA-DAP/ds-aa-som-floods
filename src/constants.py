from dataclasses import dataclass
from typing import Optional

# Azure Blob (via ocha_stratus): container="projects", stage="dev"
BLOB_PREFIX = "ds-aa-som-floods/processed"
BLOB_STAGE = "dev"

# SWALIM river gauge data (raw)
SWALIM_RAW_PREFIX = "ds-aa-som-floods/raw/swalim"
SWALIM_THRESHOLD_FILENAME = "Search Data  SNRFA.csv"


@dataclass(frozen=True)
class Station:
    """One monitoring point on the Juba or Shabelle and its IDs per source.

    lat/lon are GloFAS v4 grid-cell centres (0.05deg, x.x25/x.x75), supplied
    by the user 2026-08-03 as the canonical point set: 7 on the Shabelle,
    8 on the Juba. Every point was verified to sit on the GloFAS modelled
    channel.

    geoglows_river_id is the TDX-Hydro LINKNO of the nearest main-stem
    stream *line* (>50,000 km2), matched against the actual VPU-103 stream
    geometry in EPSG:3857 — all matches are within 2.1 km. Do NOT match on
    the metadata table's representative points: that put Jowhar 24 km and
    Awdheegle 34 km from their assigned reach and produced spurious
    duplicates. Drainage areas increase monotonically downstream on both
    rivers, which is the check that catches tributary mis-snaps.

    grrr_gauge_id is "hybas_" + a HydroBASINS Africa level-12 basin. For the
    seven trigger points it is the basin whose outlet is the main-river point
    closest to the SWALIM gauge among those the Flood Forecasting API serves
    (set 2026-12-09: Luuq 4.9 km, Bardheere 0.6, Bualle 3.3, Bulo Burti 0.6,
    Jowhar 3.3, Belet Weyne 3.3, Dollow 8.0). Until then Luuq, Bardheere,
    Bualle, Bulo Burti and Jowhar read the basin containing the lat/lon above
    (hybas_1122050700, 1121087010, 1121116000, 1121049060, 1122059030), whose
    outlets are 5.6 to 16.7 km from the gauges; the earlier model's tables
    (data/processed/*_google_grrr.parquet) were downloaded at those ids. For
    the other points it is the basin containing the point.

    swalim_code links to the SNRFA gauge where identified; None where the
    point has no confirmed gauge (its observed levels cannot be joined).

    2026-12-15, the seven trigger stations are read at the gauge. lat/lon is
    the GloFAS 0.05deg cell that contains the SWALIM gauge (SNRFA station list)
    wherever that cell is on the GloFAS river: this moved Luuq from 3.725 to
    3.775N, Bardheere from 42.225 to 42.275E and Bulo Burti from 3.825 to
    3.875N.
    """

    name: str
    river: str  # "shabelle" or "juba"
    lat: float
    lon: float
    geoglows_river_id: int
    grrr_gauge_id: str
    swalim_code: Optional[str] = None
    canonical: bool = True  # part of the user's 7 + 8 point set
    note: str = ""


STATIONS = {
    # ---- Shabelle, upstream to downstream (canonical set of 7) ----
    "belet_weyne": Station(
        "Belet Weyne", "shabelle", 4.725, 45.225, 110895473, "hybas_1121024250",
        "sh001"
    ),
    "bulo_burti": Station(
        "Bulo Burti", "shabelle", 3.875, 45.575, 110858761, "hybas_1121047660",
        "sh002"
    ),
    "jowhar": Station(
        "Jowhar", "shabelle", 2.775, 45.525, 110794493, "hybas_1122058380",
        "sh004",
        note="shares GEOGloWS reach 110794493 (115 km long) with "
             "mahadey_weyne and shabelle_04 — identical GEOGloWS series",
    ),
    "shabelle_04": Station(
        "Shabelle km 2.575N", "shabelle", 2.575, 45.475, 110794493,
        "hybas_1121081050", None,
        note="gauge unidentified; shares GEOGloWS reach with jowhar",
    ),
    "shabelle_05": Station(
        "Shabelle km 2.375N", "shabelle", 2.375, 45.375, 110664625,
        "hybas_1121087720", None,
        note="gauge unidentified (Balad/sh005 is the likely candidate but its "
             "coordinates are not published in the SNRFA table)",
    ),
    "afgooye": Station(
        "Afgooye", "shabelle", 2.125, 45.125, 110682995, "hybas_1122063960",
        "sh006"
    ),
    "awdheegle": Station(
        "Awdheegle", "shabelle", 1.975, 44.825, 110713175, "hybas_1122066080",
        "sh007"
    ),
    # ---- Shabelle, retained from the earlier EF5-derived registry ----
    "mahadey_weyne": Station(
        "Mahadey Weyne", "shabelle", 2.975, 45.525, 110794493,
        "hybas_1122057530", "sh003", canonical=False,
        note="SWALIM gauge, not in the canonical 7; shares GEOGloWS reach "
             "with jowhar and shabelle_04",
    ),
    # ---- Juba, upstream to downstream (canonical set of 8) ----
    "luuq": Station(
        "Luuq", "juba", 3.775, 42.525, 110835148, "hybas_1121048920", "jb001"
    ),
    "bardheere": Station(
        "Bardheere", "juba", 2.325, 42.275, 110673811, "hybas_1121086680",
        "jb002"
    ),
    "bualle": Station(
        "Bualle", "juba", 1.225, 42.575, 110547888, "hybas_1121114250", "jb010"
    ),
    "kaitoi": Station(
        "Kaitoi", "juba", 0.775, 42.675, 110494108, "hybas_1121127010", "jb004"
    ),
    "juba_05": Station(
        "Juba km 0.525N", "juba", 0.525, 42.775, 110483618, "hybas_1121133480",
        None, note="gauge unidentified",
    ),
    "jilib": Station(
        "Jilib", "juba", 0.425, 42.725, 110439014, "hybas_1121137050", None,
        note="matches the earlier Jilib point (3 km); no SNRFA gauge",
    ),
    "juba_07": Station(
        "Juba km 0.175N", "juba", 0.175, 42.775, 110398348, "hybas_1121139500",
        None,
        note="gauge unidentified; outside the legacy GloFAS box (needs the "
             "extended S=-0.1 download). GEOGloWS reach set explicitly to "
             "110398348 (Juba main stem, 210,208 km2, 1.2 km away): the point "
             "sits at the Juba-Shabelle confluence and nearest-line matching "
             "picks the lower Shabelle (110402284, 297,648 km2) instead, which "
             "joins the Juba two reaches downstream. Same trap as Dollow.",
    ),
    "juba_08": Station(
        "Juba km 0.025N", "juba", 0.025, 42.675, 110450833, "hybas_1121144270",
        None, note="gauge unidentified (Jamaame is ~9 km away); outside the "
                   "legacy GloFAS box (needs the extended S=-0.1 download)",
    ),
    # ---- Juba, retained from the earlier registry ----
    "dollow": Station(
        "Dollow", "juba", 4.175, 42.075, 110896800, "hybas_1121039440",
        "jb009", canonical=False,
        note="SWALIM gauge; best lead-time skill of any station. GEOGloWS "
             "reach set explicitly to 110896800 (141,124 km2) = the Juba "
             "immediately below the Genale-Dawa confluence, since both "
             "tributary reaches (110895488 Dawa 58,895; 110894176 Genale "
             "82,224) drain into it. Nearest-line matching alone picks the "
             "Dawa tributary and halves the catchment.",
    ),
    "saakow": Station(
        "Saakow", "juba", 1.925, 42.275, 110705309, "hybas_1121098410", None,
        canonical=False, note="retained from the earlier registry; no gauge",
    ),
}

CANONICAL_STATIONS = {k: v for k, v in STATIONS.items() if v.canonical}

# SNRFA gauge code -> registry key, derived from the registry itself
SWALIM_CODE_TO_KEY = {
    st.swalim_code: key for key, st in STATIONS.items() if st.swalim_code
}


# ---------------------------------------------------------------- seasons
# Analysis season windows (months). EXP_SEASONS extends Gu to June because
# population-exposure peaks lag the gauge crossing as water spreads.
SEASONS = {"gu": [3, 4, 5], "deyr": [10, 11, 12]}
SEASON_MONTHS = {**SEASONS, "any": list(range(1, 13))}
EXP_SEASONS = {"gu": [3, 4, 5, 6], "deyr": [10, 11, 12]}

# ---------------------------------------------------------- chart palette
INK = "#1A2733"  # headline text
BODY = "#3A4552"  # axis label text
FAINT = "#6B7683"  # tick text
GRID = "#E4E8EC"  # gridlines
C_MOD = "#F4A93B"  # severity | Moderate (amber)
C_HIGH = "#B34036"  # severity | High (deep red)
C_GU = "#2A78D6"  # season | Gu (blue)
C_DEYR = "#EB6834"  # season | Deyr (orange)
C_JUBA = "#2A78D6"  # river | Juba (blue)
C_SHAB = "#0E8A7B"  # river | Shabelle (teal)
C_MAIN = "#1C7293"  # single-series default (teal-blue)
C_ISOL = "#065A82"  # isolated events (deep blue)
C_JOINT = "#F4A93B"  # joint events (amber)
C_BAND = "#E8E2D4"  # official Moderate-to-High band (sand)
C_BAND_EDGE = "#B9AF9B"  # band outline
C_REF = "#5C6B7A"  # reference marks (slate)
C_GEOGLOWS = "#8E5FA8"  # source | GEOGloWS (purple)
C_GEOGLOWS_SFDC = "#5B3B70"  # source | GEOGloWS, SFDC bias corrected
C_GOOGLE = "#2A78D6"  # source | Google GRRR (blue)
C_GLOFAS4 = "#EB6834"  # source | GloFAS v4 (orange)
C_GLOFAS5 = "#B34036"  # source | GloFAS v5 (deep red)
C_SWALIM = INK  # benchmark | SWALIM observed levels
C_SFED = "#0E8A7B"  # benchmark | FloodScan SFED (teal)
SOURCE_COLORS = {
    "geoglows": C_GEOGLOWS,
    "geoglows_sfdc": C_GEOGLOWS_SFDC,
    "google": C_GOOGLE,
    "google_grrr": C_GOOGLE,
    "google_grrr_2026_11": C_GOOGLE,
    "glofas": C_GLOFAS4,
    "glofas_v4": C_GLOFAS4,
    "glofas_v5": C_GLOFAS5,
    "swalim": C_SWALIM,
    "sfed": C_SFED,
}


# ------------------------------------------------- trigger station restriction
# Decision 2026-08-26: the trigger is built ONLY on SWALIM gauges that are
# still reporting. One model carries each river-season WINDOW (TRIGGER_CONFIG
# below, directive 2026-08-27).
#
# Four gauges on the Juba and three on the Shabelle carry the trigger. Only
# five still report daily (Luuq, Dollow, Belet Weyne, Bulo Burti, Jowhar):
# Bardheere ends 2023-11-30 and Bualle 2024-03-14, so those two can still be
# forecast at, but no longer verified against observations. The other
# SWALIM stations are excluded for lack of a usable record, not for lack of
# skill: Kaitoi, Afgoi and Audegle stop in 2008 and Mahadey Weyne in 1990,
# while Jamaame, Mareere, Kamsuma, Mogambo and Balad have SNRFA files with no
# readings at all.
# Listed upstream to downstream, the direction the water travels, so tables and
# the map read in the same order.
TRIGGER_STATIONS = {
    "juba": ["dollow", "luuq", "bardheere", "bualle"],
    "shabelle": ["belet_weyne", "bulo_burti", "jowhar"],
}
ALL_TRIGGER_STATIONS = [s for v in TRIGGER_STATIONS.values() for s in v]

# Earlier per-river design (one model per river), kept only because notebooks
# 07 and 10 read it. The adopted design is TRIGGER_CONFIG below.
RIVER_MODEL = {"juba": "google_grrr", "shabelle": "glofas_v5"}

# Google's live feed serves the day of issue and the five days after it, so the
# 8-12 day readiness leg cannot run on it. Readiness therefore runs on GloFAS, whose reforecast covers those
# leads, against the same reanalysis levels as the action leg
# (src/monitoring/config.py READINESS_RULES).
READINESS_MODEL = "glofas_v4"


# The adopted trigger: (station return period, stations that must agree) per
# river-season window, and the years the calibration runs over. Kept here so
# notebook 09 and the summary-page generator cannot drift apart.
# Calibrated on the ENVELOPE, not window by window (see ENVELOPE_TARGET_RP
# above and scripts/envelope_search.py): these settings put the union at
# 1-in-3.2 and catch all 7 severe years, with one activation (2013) in a
# year two gauges did not record a flood. Majority consensus everywhere, so no
# single
# gauge can release the money and no single quiet gauge can block it.
# One model per WINDOW (directive 2026-08-27), chosen by
# scripts/model_selection.py: rank the gauges by how well that model tracks the
# reference gauge, require a consensus of them over their own return-period
# thresholds, and judge the union of the four windows. Models are never mixed
# inside a window, so a window is one product plus one rule.
#
# GEOGloWS is excluded from the adopted design (directive 2026-08-28): its
# return periods cannot yet be fitted on its own forecasts, whose archive
# begins in July 2024. Google carries Gu, GloFAS v5 carries Deyr.
#
# Calibrated to activate no more often than 1-in-3 (directive 2026-08-27): 8
# activations in 25 years, 1-in-3.2, catching all 7 severe years on the
# benchmark fitted 2000-2023 (the earlier fit counted 2008 as an eighth severe
# year and the one miss). The 9-activation alternative sits at 1-in-2.9 with
# the same severe coverage; this one drops 2010, which was not a severe year.
# Shabelle Deyr moved from 1-in-4 to 1-in-5 on 2026-09-18 so that the envelope
# releases in 8 river-seasons, not 10: the full amount is released per season.
#
# Verified independently 2026-08-31 by recomputing from the daily series: the
# envelope activates in 2006, 2013, 2014, 2016, 2018, 2019, 2020, 2023, and
# within the GEOGloWS-excluded restriction this is the frontier pick at its own
# activation rate under the two-gauge benchmark. Excluding GEOGloWS is not free:
# with GEOGloWS allowed, 1-in-3.2 reaches 7 of 8 severe years with NO activation
# in a no-flood year (2016 becomes the miss instead of 2008), and 1-in-2.9
# reaches 8 of 8 with none. The cost of the exclusion is therefore the 2013
# activation plus keeping 2008 as the miss. Every GEOGloWS-allowed best-scoring
# tie puts GEOGloWS on Juba Gu, which is where the cost falls.
#
# The backtest does not identify the model on its own: 161 assignments across
# the four windows reach the same severe-year coverage near 1-in-3. Rechecked
# 2026-08-31 against the two-gauge benchmark: 8,808 assignments land on 8
# activations, 267 tie for the best score, and those 267 span only two distinct
# activation-year sets, so the choice of product is not identified by the
# backtest. The GEOGloWS-cost figures two paragraphs up ("7 of 8", "2008 as
# the miss") were computed on the earlier benchmark that counted 2008 as an
# eighth severe year; on the corrected benchmark the adopted design catches
# all 7 severe years.
# Where the envelope is indifferent, the forecast side decides, which is why
# Shabelle Deyr runs on GloFAS: it leads the Shabelle at lead time in both
# seasons, its thresholds come from the v5 reanalysis that matches the
# operational v5 forecast, and the v4 reforecast supplies the lead-time
# evidence.
# Gu, from 2026-12: Google moved its live forecasts to a new model on 2026-11-30, so the Gu windows
# read that model (google_grrr_2026_11, the November 2026 reanalysis and reforecast) with levels
# refitted on its Gu maxima, 1999 to 2023. Juba 1-in-5 and Shabelle 1-in-6, the return periods of the
# earlier model, reach the threshold in 2016, 2018, 2020 (both rivers) and 2023 (Shabelle): four Gu
# seasons in 25, a return period of 6.5 years, as the earlier model gave (2013, 2016, 2018, 2020).
# After the fit years the Juba also reaches it in Gu 2024. On the Juba every level from 1-in-5 to
# 1-in-8 reaches the same Gu seasons; the refit of 2026-12-02 set 1-in-7, and 1-in-5 was chosen on
# 2026-12-07 (the forecast meets it 1 to 2 days sooner; Gu 2013 and Gu 2023 peak at 101 to 104 per
# cent of the 1-in-5 levels at single stations, without three over on the same day).
# Severe coverage is counted by season from 2026-12-08, the way activations are (a year severe in both
# Gu and Deyr is two). Deyr 2020 on the Shabelle is not counted as severe from 2026-12-09 (NOT_SEVERE
# below), so this configuration reaches all 8 severe seasons of 1999 to 2023. The history above counts
# severe years, as it was written.
TRIGGER_CONFIG = {
    ("juba", "gu"): {"source": "google_grrr_2026_11", "rp": 5, "n_req": 3},
    ("juba", "deyr"): {"source": "glofas_v5", "rp": 4, "n_req": 3},
    ("shabelle", "gu"): {"source": "google_grrr_2026_11", "rp": 6, "n_req": 2},
    ("shabelle", "deyr"): {"source": "glofas_v5", "rp": 5, "n_req": 2},
}
# The operative source per window, which is what the trigger, the envelope
# search and the summary page all read.
WINDOW_MODEL = {k: v["source"] for k, v in TRIGGER_CONFIG.items()}
# The 1-in-3 target applies to the ENVELOPE, not to each window (directive
# 2026-08-27): the full amount is released whenever any window fires, so the
# union of the four windows is what the budget is sized on. Four windows each
# calibrated to 1-in-3 give a union of about 1-in-1.5, so the per-window
# settings are searched against the union instead (scripts/envelope_search.py).
ENVELOPE_TARGET_RP = 3

# A season counts as severe when two of the river's gauges reached their own
# 1-in-5 level (scripts/envelope_search.py gauge_consensus_years, levels fitted
# 2000-2023). These are the years the envelope is judged on: at a 1-in-3
# activation rate it cannot catch every 1-in-3 flood, so it should catch the
# worst ones.
SEVERE_RP = 5
# Seasons the two-gauge rule puts at the severe level that are not counted as severe (decided
# 2026-12-09). Deyr 2020 on the Shabelle: Bulo Burti was over its 1-in-5 level, Jowhar's peak (5.30 m)
# equals its 1-in-5 level and Belet Weyne (7.65 m) stayed under its own (7.78 m). It stays a flood
# season (two gauges over their 1-in-3 level). (river, season, year)
NOT_SEVERE = {("shabelle", "deyr", 2020)}
# the sentence the pages carry wherever the severe seasons are defined
NOT_SEVERE_NOTE = ("Deyr 2020 on the Shabelle is counted as a flood season, not a severe one: Bulo Burti was over its 1-in-5 level, "
                   "Jowhar's peak equalled its own, and Belet Weyne stayed below.")

TRIGGER_YEARS = (1999, 2023)
BENCHMARK_RP = 3  # a flood season: two gauges over their own 1-in-3 level
# the gauge each river's model is ranked against in scripts/model_selection.py
REFERENCE_GAUGE = {"juba": "luuq", "shabelle": "belet_weyne"}
