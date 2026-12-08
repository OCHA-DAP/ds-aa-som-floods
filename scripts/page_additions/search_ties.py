"""The window search (scripts/model_selection.py: season activations, thresholds 1-in-3 to 1-in-10)
for three provider sets; writes search_ties.json with the tie counts the page states."""
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

W = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(W)); sys.path.insert(0, str(W / "scripts"))
import model_selection as ms  # noqa: E402
import envelope_search as es  # noqa: E402
from src.constants import TRIGGER_CONFIG, ENVELOPE_TARGET_RP  # noqa: E402

G = "google_grrr_2026_11"
SETS = {"adopted": [G, "glofas_v5", "glofas_v4"], "all": [G, "glofas_v5", "glofas_v4", "geoglows"], "nogoogle": ["glofas_v5", "glofas_v4", "geoglows"]}
WINDOWS = list(TRIGGER_CONFIG)
N = len(ms.SPAN)
lv = ms.load("swalim_levels"); lv["date"] = pd.to_datetime(lv["date"])
dd = pd.concat([ms.load(f"discharge_daily_{m}").assign(src=m) for m in SETS["all"]], ignore_index=True)
dd["date"] = pd.to_datetime(dd["date"])
any_flood, _ = es.benchmark_years_from_gauges(lv)
_, severe = es.benchmark_seasons_from_gauges(lv)           # severe coverage is counted by season
cfg_years = {k: ms.rule_years(dd, k[0], k[1], c["source"], c["rp"], c["n_req"]) for k, c in TRIGGER_CONFIG.items()}
out = {"rps": ms.RPS, "n_severe": len({p for p in severe if p[1] in ms.SPAN}), "severe_unit": "seasons"}
for name, models in SETS.items():
    cands = {k: ms.window_candidates(dd, lv, k[0], k[1], models=models) for k in WINDOWS}
    scored, near = 0, []
    for combo in itertools.product(*[cands[k] for k in WINDOWS]):
        if any(len(c["years"]) < ms.MIN_WINDOW_FIRES for c in combo):
            continue
        scored += 1
        r = ms.evaluate(combo, any_flood, severe)
        if not r["fires"] or not (ENVELOPE_TARGET_RP - 0.01 <= r["env_rp"] <= ENVELOPE_TARGET_RP + 0.6):
            continue
        near.append(((r["severe_caught"], -len(r["no_flood_years"]), -abs(r["env_rp"] - ENVELOPE_TARGET_RP), -sum(c["unanimous"] for c in combo)), combo, r))
    top = max(s for s, _, _ in near)
    ties = [(c, r) for s, c, r in near if s == top]
    seasons = Counter((tuple(sorted(set().union(*[c["years"] for k, c in zip(WINDOWS, combo) if k[1] == "gu"]))),
                       tuple(sorted(set().union(*[c["years"] for k, c in zip(WINDOWS, combo) if k[1] == "deyr"])))) for combo, _ in ties)
    src = {f"{k[0]}_{k[1]}": dict(Counter(c[i]["model"] for c, _ in ties)) for i, k in enumerate(WINDOWS)}
    is_cfg = lambda combo: all(c["model"] == TRIGGER_CONFIG[k]["source"] and c["n_req"] == TRIGGER_CONFIG[k]["n_req"] and c["years"] == cfg_years[k] for k, c in zip(WINDOWS, combo))
    first = ties[0]
    out[name] = {"models": models, "scored": scored, "in_range": len(near), "ties": len(ties),
                 "best": {"severe": top[0], "no_flood": -top[1], "activations": first[1]["fires"], "rp": first[1]["env_rp"],
                          "severe_missed": sorted({m for _, r in ties for m in r["severe_missed"]}),
                          "severe_missed_all": sorted(set.intersection(*[set(r["severe_missed"]) for _, r in ties]))},
                 "configured_among_ties": any(is_cfg(c) for c, _ in ties) if name != "nogoogle" else None,
                 "sources": src, "season_sets": [{"n": n, "gu": list(g), "deyr": list(d)} for (g, d), n in seasons.most_common()],
                 "first": [{"window": f"{k[0]}_{k[1]}", "model": c["model"], "rp": c["rp"], "n_req": c["n_req"], "n_of": len(c["stations"]), "years": sorted(c["years"])} for k, c in zip(WINDOWS, first[0])],
                 "first_distinct_years": first[1]["n_distinct_years"]}
    print(name, json.dumps({k: v for k, v in out[name].items() if k not in ("season_sets", "first")}))
    for s in out[name]["season_sets"][:6]:
        print("     ", s)
    print("      first:", [(f["window"], f["model"], f["rp"], f"{f['n_req']} of {f['n_of']}", f["years"]) for f in out[name]["first"]])
(Path(__file__).parent / "search_ties.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
