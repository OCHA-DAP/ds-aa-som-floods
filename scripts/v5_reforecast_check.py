"""GloFAS v5 reforecast against the v5 reanalysis at the seven trigger stations, Deyr (Oct-Dec).

usage: v5_lead_check.py <repo_root> <worktree> <out_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

root, wt, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)

JUBA = ["dollow", "luuq", "bardheere", "bualle"]
SHAB = ["belet_weyne", "bulo_burti", "jowhar"]
RULE = {"juba": (JUBA, 4, 3), "shabelle": (SHAB, 5, 2)}
ST = JUBA + SHAB
DEYR = [10, 11, 12]

thr = pd.DataFrame(json.load(open(Path(wt) / "src/monitoring/thresholds.json", encoding="utf-8"))["rows"])
thr = thr[(thr.source == "glofas_v5") & (thr.basis == "reanalysis") & (thr.season == "deyr")]
LEVEL = {}
for river, (sts, rp, _) in RULE.items():
    for st in sts:
        LEVEL[st] = float(thr[(thr.station == st) & (thr.rp == rp)].threshold.iloc[0])
print("levels:", {k: round(v, 1) for k, v in LEVEL.items()})

rean = pd.read_parquet(f"{root}/data/processed/discharge_daily_glofas_v5.parquet")
rean = rean[rean.station.isin(ST)].pivot(index="date", columns="station", values="discharge")[ST]
rf = pd.read_parquet(f"{root}/data/processed/reforecast_glofas_v5.parquet")
rf = rf[rf.station.isin(ST)]
print("reforecast issues", rf.issued_time.min().date(), "to", rf.issued_time.max().date(),
      "| members", rf.member.nunique(), "| reanalysis", rean.index.min().date(), "to", rean.index.max().date())
med = (rf.groupby(["station", "issued_time", "valid_time", "leadtime_days"], observed=True).discharge
       .median().reset_index().rename(columns={"discharge": "fc"}))
med["station"] = med.station.astype(str)

# ---- 1. which reanalysis day does lead 1 describe
m1 = med[med.leadtime_days == 1]
print("\n1. alignment: correlation of the lead-1 ensemble median with the reanalysis, by day offset")
for sh in (-2, -1, 0, 1):
    r = rean.shift(-sh).stack().rename("re").rename_axis(["valid_time", "station"]).reset_index()
    j = m1.merge(r, on=["valid_time", "station"])
    print(f"   reanalysis day = valid day {sh:+d}: corr {j.fc.corr(j.re):.4f} | median |fc/re - 1| {((j.fc / j.re) - 1).abs().median() * 100:.1f}%")

re_long = rean.stack().rename("re").rename_axis(["valid_time", "station"]).reset_index()
j = med.merge(re_long, on=["valid_time", "station"], how="inner")
j = j[j.valid_time.dt.month.isin(DEYR)]
j["year"] = j.valid_time.dt.year
j["level"] = j.station.map(LEVEL)
j["river"] = np.where(j.station.isin(JUBA), "juba", "shabelle")
years = sorted(j.year.unique())
print("\nDeyr seasons with both forecast and reanalysis:", years[0], "to", years[-1], "| n", len(years))

# ---- 2. forecast / reanalysis on the same valid day, high-flow days
print("\n2. forecast / reanalysis on the same valid day, days with reanalysis at or over half the level")
hi = j[j.re >= 0.5 * j.level]
t = hi.groupby(["station", "leadtime_days"]).apply(lambda g: np.median(g.fc / g.re), include_groups=False).unstack()
print(t.loc[ST].round(2).to_string())
n = hi.groupby(["station", "leadtime_days"]).size().unstack()
print("   days counted per station (lead 1 .. 15):", n.loc[ST].min(axis=1).to_dict(), "to", n.loc[ST].max(axis=1).to_dict())
print("\n   same, days with reanalysis at or over the level")
ov = j[j.re >= j.level]
t2 = ov.groupby(["station", "leadtime_days"]).apply(lambda g: np.median(g.fc / g.re), include_groups=False).unstack()
print(t2.reindex(ST).round(2).to_string())
print("   days counted:", ov.groupby("station").size().reindex(ST).div(15).round(0).to_dict())
t.loc[ST].to_csv(out / "ratio_half_level.csv")
t2.reindex(ST).to_csv(out / "ratio_over_level.csv")

# ---- 3. season maxima on the same sampled days: forecast vs reanalysis, per lead
print("\n3. season maximum, forecast / reanalysis, on the same valid days (median over the seasons that follow)")
sm = j.groupby(["station", "leadtime_days", "year"]).agg(fc=("fc", "max"), re=("re", "max"), level=("level", "first")).reset_index()
big = sm[sm.re >= 0.5 * sm.level]
print("   seasons with the sampled reanalysis maximum at or over half the level")
print(big.groupby(["station", "leadtime_days"]).apply(lambda g: np.median(g.fc / g.re), include_groups=False).unstack().reindex(ST).round(2).to_string())
print("\n   seasons in which the station is over its level, of", len(years), ": reanalysis (same sampled days) / forecast")
cnt_re = sm[sm.re >= sm.level].groupby(["station", "leadtime_days"]).size().unstack(fill_value=0).reindex(ST, fill_value=0)
cnt_fc = sm[sm.fc >= sm.level].groupby(["station", "leadtime_days"]).size().unstack(fill_value=0).reindex(ST, fill_value=0)
print("reanalysis"); print(cnt_re.to_string())
print("forecast"); print(cnt_fc.to_string())

# ---- 4. the rule, replayed
print("\n4. rule replay on the reforecast (ensemble median, same valid day, valid days in Oct-Dec)")
full = med[med.valid_time.dt.month.isin(DEYR)].copy()
full["level"] = full.station.map(LEVEL)
full["over"] = full.fc >= full.level
full["year"] = full.valid_time.dt.year
res = {}
for river, (sts, rp, need) in RULE.items():
    for leg, (a, b) in (("activation 1-7 d", (1, 7)), ("readiness 8-12 d", (8, 12))):
        g = full[full.station.isin(sts) & full.leadtime_days.between(a, b)]
        v = g.groupby(["issued_time", "valid_time"]).over.sum().reset_index()
        v["year"] = v.valid_time.dt.year
        best = v.groupby("year").over.max()
        met = v[v.over >= need]
        first = met.groupby("year").issued_time.min().dt.strftime("%d %b").to_dict()
        res[(river, leg)] = {"years": sorted(met.year.unique().tolist()), "first_issue": first, "best": best.to_dict()}
        print(f"   {river} {leg}: needs {need} of {len(sts)} | years reached {sorted(met.year.unique().tolist())} | first issue {first}")
        print(f"      most stations over on one day, by year: {best.to_dict()}")
    wide = rean[sts][rean.index.month.isin(DEYR)]
    votes = (wide >= pd.Series({s: LEVEL[s] for s in sts})).sum(axis=1)
    ry = sorted(set(votes[votes >= need].index.year))
    firstd = {y: votes[(votes >= need) & (votes.index.year == y)].index.min().strftime("%d %b") for y in ry if y >= 2006}
    print(f"   {river} reanalysis: years reached, 2006 on: {[y for y in ry if y >= 2006]} | first day {firstd}")

# ---- 5. station peaks in the years that matter, by lead
print("\n5. highest ensemble median as % of level, by lead, valid days in Oct-Dec, selected years")
full["pct"] = full.fc / full.level * 100
for y in (2006, 2014, 2015, 2018, 2019, 2023, 2024, 2025):
    g = full[full.year == y].groupby(["station", "leadtime_days"]).pct.max().unstack().reindex(ST).round(0)
    r = (rean[ST][(rean.index.year == y) & rean.index.month.isin(DEYR)].max() / pd.Series(LEVEL) * 100).round(0) if y <= 2023 else None
    g.insert(0, "reanalysis", r if r is not None else np.nan)
    print(y); print(g.to_string())
json.dump({f"{k[0]}|{k[1]}": v for k, v in res.items()}, open(out / "rule_replay.json", "w"), indent=1, default=str)
