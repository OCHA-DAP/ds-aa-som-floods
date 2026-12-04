"""Gu 2024 on the operational GloFAS v4 forecasts: the first issue on which the window's rule
is met (ensemble median, one valid day at leads 1 to 7, the window's point count over the v4
reanalysis levels at the window's return period in TRIGGER_CONFIG). Reads the daily 50-member
forecasts saved by scripts/download_gu2024_forecast.py under data/glofas/raw/forecast_gu2024
and writes gu2024_issue.json in the shape trigger_detail.first_issue returns."""
import glob
import json
from pathlib import Path

import pandas as pd
import xarray as xr

import somlib as L
from src.constants import SEASONS, STATIONS, TRIGGER_CONFIG, TRIGGER_STATIONS

S = Path(__file__).parent
RAW = L.DATA_REPO / "data" / "glofas" / "raw" / "forecast_gu2024"
NAME = L.NAME
fmt = lambda d: pd.Timestamp(d).strftime("%d %b")


def station_median(st):
    """(issued_time, valid_time) -> ensemble median at the station's cell, leads 1 to 7."""
    parts = []
    for f in sorted(glob.glob(str(RAW / f"{st}_2024*_ens_*.nc"))):
        ds = xr.open_dataset(f)
        da = ds["dis24"].sel(latitude=STATIONS[st].lat, longitude=STATIONS[st].lon, method="nearest")
        df = da.median("number").to_dataframe(name="discharge").reset_index()
        df["lead"] = (df["forecast_period"] / pd.Timedelta(days=1)).astype(int)
        df["issued_time"] = df["forecast_reference_time"]
        df["valid_time"] = df["issued_time"] + pd.to_timedelta(df["lead"] - 1, unit="D")   # the 24 hours a value covers end at issue + lead
        parts.append(df[df.lead.between(1, 7)][["issued_time", "valid_time", "discharge"]])
        ds.close()
    d = pd.concat(parts).dropna().drop_duplicates(["issued_time", "valid_time"])
    return d.set_index(["issued_time", "valid_time"])["discharge"].sort_index()


def first_issue(med_iv, thr, n_req):
    cols = [c for c in thr.index if c in med_iv.columns and pd.notna(thr[c])]
    over = med_iv[cols] >= thr[cols]
    vd = over.index.get_level_values("valid_time")
    over = over[(vd.year == 2024) & vd.month.isin(SEASONS["gu"])]
    votes = over.sum(axis=1)
    per_issue = votes.groupby(level="issued_time").max()
    mx = int(per_issue.max()); imax = per_issue.idxmax()
    vmax = votes.loc[imax].idxmax() if mx else None
    pk = [NAME[c] for c in cols if over.loc[(imax, vmax), c]] if mx else []
    hit = per_issue[per_issue >= n_req]
    if len(hit):
        i0 = hit.index[0]; v0 = votes.loc[i0].idxmax()
        return [fmt(i0), fmt(v0), [NAME[c] for c in cols if over.loc[(i0, v0), c]], mx, fmt(imax), fmt(vmax), pk, int(len(hit))]
    return [None, None, [], mx, fmt(imax) if mx else None, fmt(vmax) if mx else None, pk, 0]


out = {}
for river in ("juba", "shabelle"):
    cfg = TRIGGER_CONFIG[(river, "gu")]
    med = pd.DataFrame({st: station_median(st) for st in TRIGGER_STATIONS[river]})
    thr = L.model_thresholds("glofas_v4", river, "gu", cfg["rp"])
    peak = {NAME[st]: round(100 * float(med[st].max()) / float(thr[st])) for st in TRIGGER_STATIONS[river]}
    out[river] = {"v4_fc_issue": first_issue(med, thr, cfg["n_req"]), "n_points": len(TRIGGER_STATIONS[river]), "rp": cfg["rp"],
                  "peak_pct_of_level": peak,
                  "thr_v4": {NAME[k]: round(float(v), 1) for k, v in thr.items()}}
    print(river, "1-in-%d" % cfg["rp"], out[river]["v4_fc_issue"])
    if river == "juba":      # the same replay at 1-in-5, the level the earlier pages used: a check on the reading
        print("  at 1-in-5:", first_issue(med, L.model_thresholds("glofas_v4", river, "gu", 5), cfg["n_req"]))
(S / "gu2024_issue.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print("wrote gu2024_issue.json")
