"""Correlation with the SWALIM gauges in flood seasons only: for each station, season and model,
Spearman rank correlation between the model's seasonal peak and the gauge's seasonal peak,
using only the seasons in which the gauge reached its own 1-in-3 level or rarer. Writes
rp3_corr.json, and rp3_corr_ci.json: the range of each window's median when the flood seasons are
drawn again with replacement."""
import json
import numpy as np
import pandas as pd
import somlib as L

MODELS = ["google_grrr_2026_11", "glofas_v5", "glofas_v4"]
out = []
peaks = {}      # (river, season) -> model -> station -> frame of (gauge peak, model peak) by flood year
for river in ("juba", "shabelle"):
    for season in ("deyr", "gu"):
        lev3 = L.gauge_levels(river, season, 3)
        gm = L.gauge_matrix(river, season)
        for st in L.TRIGGER_STATIONS[river]:
            if st not in gm.columns or np.isnan(lev3[st]):
                continue
            g = gm[st].dropna(); gmax = g.groupby(g.index.year).max()
            gmax = gmax[(gmax.index >= 2000) & (gmax.index <= 2023)]
            flood_years = gmax[gmax >= lev3[st]].index
            rec = {"river": river, "season": season, "station": L.NAME[st], "n_flood_seasons": int(len(flood_years))}
            for m in MODELS:
                s = L.season_series(m, st, season); mmax = s.groupby(s.index.year).max()
                j = pd.concat([gmax.rename("g"), mmax.rename("m")], axis=1).dropna()
                jf = j.loc[j.index.intersection(flood_years)]
                rec[m] = round(float(jf["g"].corr(jf["m"], method="spearman")), 2) if len(jf) >= 4 else None
                rec[m + "_n"] = int(len(jf))
                if len(jf) >= 4:
                    peaks.setdefault((river, season), {}).setdefault(m, {})[L.NAME[st]] = jf
            out.append(rec)
json.dump(out, open("rp3_corr.json", "w"), indent=1)

# ---- range of each window value when the seasons are drawn again (2026-12-08)
# The years 2000 to 2023 are drawn with replacement, the same draw for every gauge and model of a
# window; each gauge keeps the flood seasons that fall in the draw (a season can appear more than
# once), its correlation is recomputed, and the window value is the median across its gauges.
N_BOOT, YEARS, PCT = 1000, list(range(2000, 2024)), (5, 95)
rng = np.random.default_rng(20261208)
# A gauge enters a redraw with four or more flood seasons in it, as in the table above.
ci = {}
for (river, season), bym in peaks.items():
    draws = rng.integers(0, len(YEARS), (N_BOOT, len(YEARS)))
    for m in MODELS:
        boot = np.full(N_BOOT, np.nan)
        for b in range(N_BOOT):
            ys = [YEARS[i] for i in draws[b]]
            vals = []
            for jf in bym.get(m, {}).values():
                d = jf.loc[[y for y in ys if y in jf.index]]
                if len(d) >= 4 and d["g"].nunique() > 1 and d["m"].nunique() > 1:
                    vals.append(float(d["g"].corr(d["m"], method="spearman")))
            if vals:
                boot[b] = float(np.median(vals))
        ci[f"{river}|{season}|{m}"] = {"lo": round(float(np.nanpercentile(boot, PCT[0])), 2),
                                       "hi": round(float(np.nanpercentile(boot, PCT[1])), 2),
                                       "draws_with_a_value": int(np.isfinite(boot).sum())}
json.dump({"n_boot": N_BOOT, "percentiles": list(PCT), "windows": ci}, open("rp3_corr_ci.json", "w"), indent=1)
df = pd.DataFrame(out)
print("per station: Spearman rho of seasonal peaks over the gauge's own 1-in-3+ seasons (n = seasons used)")
for _, r in df.iterrows():
    print(f"  {r.season:4} {r.river:9} {r.station:12} n={r.n_flood_seasons:2d} | Google {r.google_grrr_2026_11} (n{r.google_grrr_2026_11_n}) | v5 {r.glofas_v5} (n{r.glofas_v5_n}) | v4 {r.glofas_v4} (n{r.glofas_v4_n})")
print("\nper window: median across stations (range over redrawn seasons)")
for (s, rv), g in df.groupby(["season", "river"]):
    print(f"  {s:4} {rv:9} | " + " | ".join(
        f"{m} {g[m].median():.2f} ({ci[f'{rv}|{s}|{m}']['lo']} to {ci[f'{rv}|{s}|{m}']['hi']}, {ci[f'{rv}|{s}|{m}']['draws_with_a_value']} draws)" for m in MODELS))
print("\nall stations pooled, median:", {m: round(df[m].median(), 2) for m in MODELS})
