"""Monitoring settings that are not part of the trigger definition.

The trigger (windows, sources, return periods, votes) is TRIGGER_CONFIG in
src.constants. Everything here is operational plumbing: which GloFAS system
version is live, lead bands, storage locations, Listmonk lists.
"""

import os

from src.constants import SEASONS, TRIGGER_CONFIG, TRIGGER_STATIONS

PROJECT_PREFIX = "ds-aa-som-floods"
BLOB_STAGE = "dev"

# ------------------------------------------------------------ GloFAS version
# The trigger analysis fitted the Deyr thresholds on the GloFAS v5 reanalysis.
# Until 2026-12-09 the operational forecast on EWDS was v4, so the pipeline read
# v4 forecasts against v4 levels. On 2026-12-10 EWDS made version_5_0 the
# operational forecast (first issue 2026-12-09) and moved version_4_0 to
# "Legacy versions"; the pipeline reads v5 forecasts against v5 levels since.
# Thresholds must come from the climatology of the model that produces the
# forecast they are applied to, so this is the one switch: it selects both the
# system version requested from EWDS and the levels in thresholds.json.
# It is read from the environment so the switch is the repo variable
# GLOFAS_OPERATIONAL (monitoring.yml passes it through); the default here is
# what runs when the variable is unset. The switch runbook is in CLAUDE.md.
GLOFAS_REANALYSIS_VERSION = {"glofas_v4": "version_4_0", "glofas_v5": "version_5_0"}
# the forecast dataset names its system versions the same way since 2026-12-10
GLOFAS_SYSTEM_VERSION = GLOFAS_REANALYSIS_VERSION
GLOFAS_OPERATIONAL = os.getenv("GLOFAS_OPERATIONAL", "").strip() or "glofas_v5"
if GLOFAS_OPERATIONAL not in GLOFAS_REANALYSIS_VERSION:
    raise ValueError(f"GLOFAS_OPERATIONAL={GLOFAS_OPERATIONAL!r}; expected one of {sorted(GLOFAS_REANALYSIS_VERSION)}")
# Process identifiers stamped in the operational GRIB, per version. A change
# means the system version changed; the run then fails loudly. v4: read on
# 2026-09-13 (v4.5). v5: read on 2026-12-10 from the issue of 2026-12-09.
GLOFAS_PROCESS_KEYS = ("generatingProcessIdentifier", "backgroundProcess")
GLOFAS_EXPECTED_PROCESS_BY_VERSION = {
    "glofas_v4": {"generatingProcessIdentifier": 5, "backgroundProcess": 21},
    "glofas_v5": {"generatingProcessIdentifier": 42, "backgroundProcess": 147},
}
GLOFAS_EXPECTED_PROCESS = GLOFAS_EXPECTED_PROCESS_BY_VERSION[GLOFAS_OPERATIONAL]
GLOFAS_LEADS = list(range(1, 13))  # days 1..12, GloFAS labelling
GLOFAS_ENSEMBLE_MEMBERS_MIN = 40  # 51 expected; fewer means a truncated download

# Points the live Google API does not serve are listed here and probed each
# day so they are picked up if they appear. Empty since 2026-09-15: Dollow now
# reads the Juba main-stem gauge hybas_1121039440 (src/constants.py), which the
# API serves; the design's Dawa-branch gauge hybas_1121038740 returned 404.
GOOGLE_NOT_SERVED = []

# On 2026-11-30 Google moved the Flood Forecasting API to a new hydrological model: the hybas_
# gauge ids return 404, the same basins are served as subhybas_<number> (etl.live_gauge_id), and
# the flows differ from the earlier model's. The Google levels the pipeline reads are those of
# GOOGLE_LEVELS_SOURCE in thresholds.json, fitted on the new model's own reanalysis.
# Set GOOGLE_PAUSED to True to stop fetching Google (the run then reads GloFAS only and stops
# with an error on a day a window that reads Google is open).
GOOGLE_PAUSED = False
GOOGLE_LEVELS_SOURCE = "google_grrr_2026_11"

# ------------------------------------------------------------- lead bands
# GloFAS "day n" describes calendar day issue+(n-1); Google lead n describes
# issue+n. Both are filtered on each product's own leadtime_days labelling,
# exactly as the backtest did (scripts/page_additions/somlib.first_issue_dates).
ACTION_LEADS = (1, 7)
READINESS_LEADS = (8, 12)

# ------------------------------------------------------- monitoring windows
# Calendar months in which each season's windows are open: Deyr from September
# to January, Gu from February to June (decided 2026-09-15). While open, the
# status is evaluated, the page updates and emails go out. The rule itself only
# counts forecast valid days inside the three season months in SEASONS (Gu
# March to May, Deyr October to December), the months every threshold and
# return period is fitted on (decided 2026-12-14; before that the buffer months
# counted too). The months outside SEASONS are a surveillance buffer: forecasts
# are read and shown, but a valid day in them cannot reach the trigger.
MONITORING_OPEN_MONTHS = {"deyr": (9, 10, 11, 12, 1), "gu": (2, 3, 4, 5, 6)}

# ------------------------------------------------------------- windows
WINDOWS = [("juba", "gu"), ("juba", "deyr"), ("shabelle", "gu"), ("shabelle", "deyr")]
WINDOW_KEY = {w: f"{w[0]}_{w[1]}" for w in WINDOWS}
WINDOW_TITLE = {
    ("juba", "gu"): "Gu Juba",
    ("juba", "deyr"): "Deyr Juba",
    ("shabelle", "gu"): "Gu Shabelle",
    ("shabelle", "deyr"): "Deyr Shabelle",
}
SEASON_TITLE = {"gu": "Gu (window February to June)", "deyr": "Deyr (window September to January)"}
RIVER_TITLE = {"juba": "Juba", "shabelle": "Shabelle"}
STATION_TITLE = {
    "dollow": "Dollow", "luuq": "Luuq", "bardheere": "Bardheere", "bualle": "Bualle",
    "belet_weyne": "Belet Weyne", "bulo_burti": "Bulo Burti", "jowhar": "Jowhar",
}
SOURCE_TITLE = {"google": "Google Flood Hub", "glofas": "GloFAS"}


def operational_source(analysis_source):
    """Map a source name from the trigger analysis to the live product.

    The analysis names model versions (glofas_v5, google_grrr); the pipeline
    stores products (glofas, google). GloFAS thresholds are looked up under
    GLOFAS_OPERATIONAL, whatever version the analysis assumed.
    """
    if analysis_source.startswith("glofas"):
        return "glofas"
    if analysis_source.startswith("google"):
        return "google"
    raise ValueError(analysis_source)


def threshold_source(product):
    """The climatology a live product's thresholds are fitted on."""
    return {"glofas": GLOFAS_OPERATIONAL, "google": GOOGLE_LEVELS_SOURCE}[product]


# The readiness leg carries each window's own votes and return period, but
# with GloFAS at leads 8-12 for every window and the return period capped at
# 1-in-5 where the 21-year reforecast archive cannot resolve rarer levels
# (trigger-single-model page, "The readiness leg"). Both legs read the same
# reanalysis levels, so a station's 1-in-5 is one number on either leg.
READINESS_RP_CAP = 5
READINESS_RULES = {
    w: {
        "source": "glofas",
        "rp": min(TRIGGER_CONFIG[w]["rp"], READINESS_RP_CAP),
        "n_req": TRIGGER_CONFIG[w]["n_req"],
        "n_of": len(TRIGGER_STATIONS[w[0]]),
    }
    for w in WINDOWS
}
ACTION_RULES = {
    w: {
        "source": operational_source(TRIGGER_CONFIG[w]["source"]),
        "rp": TRIGGER_CONFIG[w]["rp"],
        "n_req": TRIGGER_CONFIG[w]["n_req"],
        "n_of": len(TRIGGER_STATIONS[w[0]]),
    }
    for w in WINDOWS
}


def glofas_rp(w):
    """The return period at which the trigger reads GloFAS for a window: the activation rule's where
    GloFAS is the activation source, otherwise the readiness rule's (capped at READINESS_RP_CAP).
    GloFAS levels are fitted at 1-in-3 to 1-in-6 only, so a Google window's own return period
    may have no GloFAS level."""
    return ACTION_RULES[w]["rp"] if ACTION_RULES[w]["source"] == "glofas" else READINESS_RULES[w]["rp"]


def season_of(month):
    for season, months in SEASONS.items():
        if month in months:
            return season
    return None


# ------------------------------------------------------------- Listmonk
LISTMONK_PROJECT_TAG = "ds-aa-som-floods"
LISTMONK_LISTS = {
    # the Monday informational email goes here in every run mode. List 103 ("Pauline") holds
    # only the framework owner (decision 2026-09-21); it carries no project tag, so it is
    # given by id. The tagged list "[AA framework] Somalia riverine flooding (informational)"
    # (som:info, id 122) is not used by the pipeline.
    "info": {"id": 103, "name": "Pauline"},
    # readiness and activation emails go to the live consolidated list (HC, heads of agencies,
    # clusters, task team; decision 2026-09-28). It carries no project tag, so it is given by id.
    # The tagged list "[AA framework] Somalia riverine flooding (trigger)" (som:trigger, id 123)
    # is not used by the pipeline.
    "trigger": {"id": 127, "name": "Somalia Flood AA Monitoring - Consolidated List"},
    # test sends go to the framework owner only (decision 2026-09-29); the tagged list
    # "[TEST] Somalia riverine flooding" (som:test, id 124) is not used by the pipeline.
    "test": {"id": 103, "name": "Pauline"},
}
# The live list must never receive a test or simulated campaign; send_emails.py refuses.
LIVE_LIST_IDS = {LISTMONK_LISTS["trigger"]["id"]}
EMAIL_SUBJECT_PREFIX = "Somalia AA: Riverine Flooding"
CONTACT_NAME = "OCHA Data Science"
CONTACT_EMAIL = "ocha-datascience@un.org"

# ------------------------------------------------------------- outputs
STATUS_DIR = "pages/monitoring"  # on the orphan monitoring-status branch too
STATUS_BRANCH = "monitoring-status"
PAGES_URL = "https://ocha-dap.github.io/ds-aa-som-floods/"
REPO_URL = "https://github.com/OCHA-DAP/ds-aa-som-floods"
