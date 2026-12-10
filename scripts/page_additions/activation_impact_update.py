"""Refresh the trigger columns of the year-by-year activations table (activation_impact.json and
its inline copy in index.html) from TRIGGER_CONFIG: per window and year, the peak number of
monitored points over their thresholds on one day of the season and whether the window's rule
is met, on the window's own record with levels fitted on 1999 to 2023 (somlib). The gauge
benchmark, EM-DAT and CERF entries are left as they are."""
import json
import re
from pathlib import Path

import numpy as np

import somlib as L
from src.constants import TRIGGER_CONFIG, TRIGGER_STATIONS

PAGE = Path(__file__).resolve().parents[2] / "pages" / "trigger-single-model"
SHORT = {"google_grrr_2026_11": "Google GRRR", "glofas_v5": "GloFAS v5", "glofas_v4": "GloFAS v4"}

ai = json.loads((PAGE / "activation_impact.json").read_text(encoding="utf-8"))
peak = {}
for (river, season), cfg in TRIGGER_CONFIG.items():
    m = L.daily_matrix(cfg["source"], river, season)
    thr = L.model_thresholds(cfg["source"], river, season, cfg["rp"])
    cols = [c for c in thr.index if c in m.columns and not np.isnan(thr[c])]
    votes = (m[cols] >= thr[cols]).sum(axis=1)
    peak[(river, season)] = votes.groupby(votes.index.year).max().to_dict()
    meta = {"label": f"{SHORT[cfg['source']]} at {len(TRIGGER_STATIONS[river])} points", "n_req": cfg["n_req"],
            "pool": len(TRIGGER_STATIONS[river]), "rp": cfg["rp"]}
    ai["meta"]["windows"][f"{river}_{season}"] = meta
    ai["meta"]["windows_v"][f"{river}_{season}"] = dict(meta)
changed = []
for row in ai["rows"]:
    for (river, season), cfg in TRIGGER_CONFIG.items():
        w = row["basins"][river][season]
        n = int(peak[(river, season)].get(row["year"], 0))
        met = n >= cfg["n_req"]
        if (w["n"], w["adopted"]) != (n, met):
            changed.append((row["year"], river, season, w["n"], w["adopted"], n, met))
        w["n"] = w["nv"] = n
        w["adopted"] = w["adopted_v"] = met
        assert met == (row["year"] in L.activation_years(cfg["source"], river, season, cfg["rp"], cfg["n_req"]))
(PAGE / "activation_impact.json").write_text(json.dumps(ai, indent=1), encoding="utf-8")

html = (PAGE / "index.html").read_text(encoding="utf-8")
blob = '  "activation_impact.json": ' + json.dumps(ai).replace("</", "<\\/")
html, k = re.subn(r'  "activation_impact\.json": \{.*?\}(?=\n)', lambda _: blob, html, count=1, flags=re.S)
assert k == 1, "inline copy of activation_impact.json not found"
(PAGE / "index.html").write_text(html, encoding="utf-8")
for c in changed:
    print("changed", c)
print("years met:", {f"{r}_{s}": sorted(row["year"] for row in ai["rows"] if row["basins"][r][s]["adopted"]) for r, s in TRIGGER_CONFIG})
