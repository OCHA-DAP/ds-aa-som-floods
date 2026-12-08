"""Tracking correlation in flood seasons only: for each station, season and model, the Spearman
rank correlation between the model's daily flow and the gauge's daily level, using only the days
of the seasons in which the gauge reached its own 1-in-3 level (2000 to 2023), at the best lag
between -10 and +30 days (positive: the model leads the gauge; the full-year gauge series is
shifted, as in station_metrics.py). Writes rp3_track.json, and rp3_track_ci.json: the range of
each window's median when the flood seasons are drawn again with replacement (lag held at the
best lag)."""
import json
import numpy as np
import pandas as pd
from scipy.stats import rankdata
import somlib as L

MODELS = ["google_grrr_2026_11", "glofas_v5"]
lv = L.levels()
out = []
pairs = {}      # (river, season) -> model -> station -> {year: array of (model, gauge) days at the best lag}
for river in ("juba", "shabelle"):
    for season in ("deyr", "gu"):
        lev3 = L.gauge_levels(river, season, 3)
        for st in L.TRIGGER_STATIONS[river]:
            g_all = lv[lv.station == st].set_index("date")["level_m"].dropna().sort_index()
            g = g_all[g_all.index.month.isin(L.SEASONS[season]) & (g_all.index.year >= 2000) & (g_all.index.year <= 2023)]
            if np.isnan(lev3[st]) or not len(g):
                continue
            cnt = g.groupby(g.index.year).size(); gmax = g.groupby(g.index.year).max()
            flood_years = sorted(y for y in gmax[gmax >= lev3[st]].index if cnt[y] >= 30)
            rec = {"river": river, "season": season, "station": L.NAME[st], "flood_years": flood_years, "n_flood_seasons": len(flood_years)}
            for m in MODELS:
                s = L.season_series(m, st, season); s = s[s.index.year.isin(flood_years)]
                best, best_lag, n_best = 0.0, 0, 0
                for lag in range(L.MIN_LAG, L.MAX_LAG + 1):
                    gg = g_all.copy(); gg.index = gg.index - pd.Timedelta(days=lag)
                    j = pd.concat([s.rename("m"), gg.rename("g")], axis=1).dropna()
                    if len(j) < L.MIN_OBS:
                        continue
                    r = j["m"].corr(j["g"], method="spearman")
                    if r > best:
                        best, best_lag, n_best = float(r), lag, len(j)
                rec[m] = round(best, 2); rec[m + "_lag"] = best_lag; rec[m + "_n_days"] = n_best
                gg = g_all.copy(); gg.index = gg.index - pd.Timedelta(days=best_lag)
                j = pd.concat([s.rename("m"), gg.rename("g")], axis=1).dropna()
                pairs.setdefault((river, season), {}).setdefault(m, {})[L.NAME[st]] = {
                    int(y): v[["m", "g"]].to_numpy() for y, v in j.groupby(j.index.year)}
            out.append(rec)
json.dump(out, open("rp3_track.json", "w"), indent=1)

# ---- range of each window value when the seasons are drawn again (2026-12-08)
# The years 2000 to 2023 are drawn with replacement, the same draw for every gauge and model of a
# window; each gauge keeps the flood seasons that fall in the draw (a season can appear more than
# once), its correlation is recomputed, and the window value is the median across its gauges.
N_BOOT, YEARS, PCT = 1000, list(range(2000, 2024)), (5, 95)
rng = np.random.default_rng(20261208)


def rho(a):
    """Spearman rank correlation of the two columns; nan under MIN_OBS days or with a constant column."""
    if len(a) < L.MIN_OBS:
        return np.nan
    x, y = rankdata(a[:, 0]), rankdata(a[:, 1])
    return float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else np.nan


station_value = {(r["river"], r["season"], r["station"]): r for r in out}
ci = {}
for (river, season), bym in pairs.items():
    draws = rng.integers(0, len(YEARS), (N_BOOT, len(YEARS)))
    for m in MODELS:
        for st, byy in bym[m].items():          # the undrawn value is the one in rp3_track.json
            full = rho(np.vstack(list(byy.values()))) if byy else np.nan
            want = station_value[(river, season, st)][m]
            assert (np.isnan(full) and want == 0) or abs(full - want) < 0.006, (river, season, st, m, full, want)
        boot = np.full(N_BOOT, np.nan)
        for b in range(N_BOOT):
            ys = [YEARS[i] for i in draws[b]]
            vals = []
            for byy in bym[m].values():
                arr = [byy[y] for y in ys if y in byy]
                r = rho(np.vstack(arr)) if arr else np.nan
                if not np.isnan(r):
                    vals.append(r)
            if vals:
                boot[b] = float(np.median(vals))
        ci[f"{river}|{season}|{m}"] = {"lo": round(float(np.nanpercentile(boot, PCT[0])), 2),
                                       "hi": round(float(np.nanpercentile(boot, PCT[1])), 2),
                                       "draws_with_a_value": int(np.isfinite(boot).sum())}
json.dump({"n_boot": N_BOOT, "percentiles": list(PCT), "windows": ci}, open("rp3_track_ci.json", "w"), indent=1)
df = pd.DataFrame(out)
print("per station: best-lag daily Spearman over the gauge's own 1-in-3 seasons")
for _, r in df.iterrows():
    print(f"  {r.season:4} {r.river:9} {r.station:12} seasons={r.n_flood_seasons} | Google {r.google_grrr_2026_11} lag {r.google_grrr_2026_11_lag:+d} n{r.google_grrr_2026_11_n_days} | v5 {r.glofas_v5} lag {r.glofas_v5_lag:+d} n{r.glofas_v5_n_days}")
print("per window, median across stations (range over redrawn seasons)")
for (s, rv), g in df.groupby(["season", "river"]):
    cg, cv = ci[f"{rv}|{s}|google_grrr_2026_11"], ci[f"{rv}|{s}|glofas_v5"]
    print(f"  {s:4} {rv:9} | Google {g.google_grrr_2026_11.median():.2f} ({cg['lo']} to {cg['hi']}) | v5 {g.glofas_v5.median():.2f} ({cv['lo']} to {cv['hi']})")
for s, g in df.groupby("season"):
    print(f"  {s:4} either river | Google {g.google_grrr_2026_11.median():.2f} | v5 {g.glofas_v5.median():.2f}")
