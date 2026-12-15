"""Assemble the new trigger-page sections from the analysis outputs and fold the
station-level material into one section. Idempotent: each inserted section sits
between HTML comment markers and is replaced on rerun; moved blocks are moved once.
Run toc_inject.py afterwards."""
import json
import re
from datetime import datetime
from pathlib import Path

S = Path(__file__).parent
PAGE_DIR = Path(__file__).resolve().parents[2] / "pages" / "trigger-single-model"
PAGE = PAGE_DIR / "index.html"
V = "?v=202609190000"
t = PAGE.read_text(encoding="utf-8")

metrics = json.loads((S / "metrics.json").read_text(encoding="utf-8"))
obs = json.loads((S / "obs_fallback.json").read_text(encoding="utf-8"))
metrics_tables = (S / "metrics_tables.html").read_text(encoding="utf-8")
# the severe-year table stays visible; the wider flood-year one folds away
_k = metrics_tables.find('<p class="muted"', metrics_tables.find('<p class="muted"') + 1)
assert _k > 0, "expected two tables in metrics_tables.html"
NL = chr(10)
_fold = ('<details class="supp"><summary>The same scores against the wider flood years'
         ' (two gauges over 1-in-3)</summary>' + NL + '<div class="supp-body">' + NL)
metrics_tables = (metrics_tables[:_k] + _fold + metrics_tables[_k:]
                  + NL + "</div></details>" + NL)
station_table = (S / "station_metrics_table.html").read_text(encoding="utf-8")
obs_table = (S / "obs_fallback_table.html").read_text(encoding="utf-8")


def find_anchor(t, anchor):
    """Position of an anchor, tolerating the ids toc_inject adds to headings."""
    k = t.find(anchor)
    if k >= 0:
        return k
    m = re.match(r"(\s*)<(h[234])>(.*)</\2>", anchor, re.S)
    if m:
        indent, tag, text = m.groups()
        m2 = re.search(rf'{indent}<{tag}(?: id="[^"]*")?>{re.escape(text)}</{tag}>', t)
        if m2:
            return m2.start()
    return -1


def replace_section(t, key, html, before_anchor):
    """Put html (wrapped in markers) immediately before before_anchor; replace if present."""
    start, end = f"<!-- begin {key} -->", f"<!-- end {key} -->"
    block = f"{start}\n{html}\n{end}\n"
    if start in t:
        i, j = t.find(start), t.find(end) + len(end) + 1
        return t[:i] + block + t[j:]
    k = find_anchor(t, before_anchor)
    assert k > 0, before_anchor
    return t[:k] + block + t[k:]


def drop_section(t, key):
    """Remove a marked section so it can be re-inserted somewhere else."""
    start, end = f"<!-- begin {key} -->", f"<!-- end {key} -->"
    if start in t:
        i, j = t.find(start), t.find(end) + len(end) + 1
        return t[:i] + t[j:]
    return t


def cut(t, start_marker, end_marker, include_end=False):
    """Remove the block from start_marker to end_marker (exclusive unless include_end) and return (t, block)."""
    i = t.find(start_marker)
    if i < 0:
        return t, ""
    j = t.find(end_marker, i)
    assert j > i, end_marker
    if include_end:
        j += len(end_marker)
    return t[:i] + t[j:], t[i:j]


def auc_line(key):
    parts = []
    for w in metrics["windows"]:
        a = {m: w["models"][m][key] for m in w["models"]}
        best = max(a, key=a.get)
        nice = {"google_grrr_2026_11": "Google", "glofas_v5": "GloFAS v5", "glofas_v4": "GloFAS v4"}
        parts.append(f"{w['window']}: " + ", ".join(f"{nice[m]} {a[m]:.2f}" for m in ("google_grrr_2026_11", "glofas_v5", "glofas_v4")))
    return "; ".join(parts)


def auc_table():
    ms_ = ("google_grrr_2026_11", "glofas_v5", "glofas_v4")
    head = "".join(f"<th>{x}</th>" for x in ("Google", "GloFAS v5", "GloFAS v4"))
    rows = "".join(f"<tr><td>{w['window']}</td>" + "".join(f"<td>{w['models'][m][k]:.2f}</td>" for k in ("auc_severe", "auc_flood") for m in ms_) + "</tr>"
                   for w in metrics["windows"])
    return ('    <div class="tablewrap">\n    <table class="data"><thead><tr><th rowspan="2">window</th><th colspan="3">AUC against the severe seasons</th>'
            f'<th colspan="3">AUC against the 1-in-3 flood years</th></tr><tr>{head}{head}</tr></thead>\n    <tbody>{rows}</tbody></table></div>')


def rng(vals, fmt="{:.2f}"):
    lo, hi = min(vals), max(vals)
    return fmt.format(lo) if lo == hi else f"{fmt.format(lo)} to {fmt.format(hi)}"


def yl(ys):
    return ", ".join(str(y) for y in sorted(ys))


# ------------------------------------------------------------------ 1. skill scores
E = metrics["envelope"]["vs_severe_seasons"]            # counted by season (decided 2026-12-08)
_sev_seasons = metrics["envelope"]["severe_seasons"]
_w_deyr = {w_["window"]: w_ for w_ in metrics["windows"]}
assert 2008 in _w_deyr["Deyr Juba"]["flood_years"] and 2008 not in _w_deyr["Deyr Juba"]["severe_years"], "the benchmark note names Deyr 2008"
_fa = metrics["envelope"]["activations_outside_severe_seasons"]
_ms = metrics["envelope"]["missed_severe_seasons"]
_outside = (f"{len(_fa)} activation{'s' if len(_fa) != 1 else ''} outside the severe seasons ({', '.join(_fa)})" if _fa
            else "no activation outside the severe seasons")
_misses = f"{E['misses']} miss{'' if E['misses'] == 1 else 'es'}" + (f" ({', '.join(_ms)})" if _ms else "")
skill = f"""    <h2>Skill scores beyond POD, FAR and F1</h2>
    <p>The sections above score the models with POD (probability of detection, the same
      quantity as recall), FAR (false alarm ratio: activations with no flood behind them, as
      a share of all activations) and F1. The tables below give the full
      contingency table and the scores derived from it, for each window's rule on each
      candidate model at the adopted return period and point count, 1999 to 2023. All 25
      years are counted, as elsewhere on the page. The Juba gauges did not report in 1999 to
      2001 and the Shabelle gauges in 1999, so those years count as non-flood years.</p>
    <ul>
      <li><strong>POFD</strong>, the false alarm rate: false alarms divided by non-flood
        years. It does not depend on how many activations there were.</li>
      <li><strong>CSI</strong> (critical success index): hits divided by hits plus misses
        plus false alarms. Correct negatives are left out.</li>
      <li><strong>Bias</strong>: activations divided by flood years. Above 1 the rule
        activates more often than floods occur.</li>
      <li><strong>PSS</strong> (Peirce skill score): POD minus POFD. Zero for a rule that
        activates at random, one for a perfect rule.</li>
      <li><strong>HSS</strong> (Heidke skill score): correct calls beyond chance, using all
        four cells.</li>
      <li><strong>AUC</strong>: the area under the ROC curve. The curve sweeps the station
        return period from 1-in-1.3 to 1-in-12 at the window's point count and plots POD
        against POFD at each setting. 0.5 is chance; 1 means every flood year ranks above
        every non-flood year.</li>
    </ul>
    <figure><img src="figs/l_roc.png{V}" alt="ROC curves per window and model, against severe and flood years">
      <figcaption>Top row against the severe seasons (two gauges over 1-in-5), bottom row
        against the flood seasons (two gauges over 1-in-3). Each curve is one model's window
        rule as its station return period is relaxed; the diamond is the adopted model at its
        adopted return period. With three to seven flood years per window the curves are
        coarse, and the AUC ranks the models rather than measuring them precisely.</figcaption></figure>
""" + metrics_tables + f"""
    <p>Against the severe seasons the envelope has POD {E['POD']:.2f}, FAR {E['FAR']:.2f} and POFD
      {E['POFD']:.2f}: {E['hits']} hits, {_misses}, {_outside}.
      CSI {E['CSI']:.2f}, bias {E['bias']:.2f}, PSS {E['PSS']:.2f}, HSS {E['HSS']:.2f}. Window
      scores are lower than the envelope's because a window is judged on its own
      river-season, while the envelope is credited with a season whichever river's window reached it.
      The table gives the area under the curve for each window and model.</p>
{auc_table()}
    <div class="callout warn">
      <strong>Benchmark note.</strong> These tables use the two-gauge benchmark as the repo's
      code now computes it, with gauge levels fitted on 2000 to 2023. On that record there
      are {len(_sev_seasons)} severe seasons ({', '.join(_sev_seasons)}); Deyr 2008 is a flood season
      but not a severe one. {metrics['envelope']['not_severe_note']} Earlier sections of this page were generated before the fit
      window was corrected; they count by year, and still count 2008 as severe and as the one miss.
      The activation years are the same in both; only the label on 2008 differs.
    </div>
"""
# the scores read better once the reader knows how the models differ, so this section
# sits after "Why the models perform the way they do" and before "Station by station"
t = drop_section(t, "skill-scores")
_anchor = ("<!-- begin station-by-station -->" if "<!-- begin station-by-station -->" in t
           else "    <h2>Thresholds and calibration</h2>")
t = replace_section(t, "skill-scores", skill, _anchor)

# ------------------------------------------------------------------ 2. station by station
t, gauge_block = cut(t, "    <h3>How each model maps the RP3 events, gauge by gauge</h3>",
                     "    <p>The same comparison at the level the trigger operates:")
t, peaks_block = cut(t, '    <p class="muted carrynote"><em>The seasonal-peak comparison', "</div></details>\n", include_end=True)
t, ownskill_block = cut(t, '    <p class="muted carrynote"><em>The forecast-vs-own-reanalysis comparison', "</div></details>\n", include_end=True)
if "<!-- begin station-by-station -->" in t:
    # a previous run already built the section: recover any block the cuts above did not find
    i, j = t.find("<!-- begin station-by-station -->"), t.find("<!-- end station-by-station -->")
    old = t[i:j]
    if not gauge_block:
        # headings carry ids once toc_inject has run, so match loosely
        mg = re.search(r"    <h3[^>]*>How each model maps", old)
        if mg:
            b = old.find("    </div></details>", mg.start())
            gauge_block = old[mg.start():b] if b > mg.start() else ""
    if not peaks_block:
        m = re.search(r'    <p class="muted carrynote"><em>The seasonal-peak comparison.*?</div></details>\n', old, re.S)
        peaks_block = m.group(0) if m else ""
    if not ownskill_block:
        m = re.search(r'    <p class="muted carrynote"><em>The forecast-vs-own-reanalysis comparison.*?</div></details>\n', old, re.S)
        ownskill_block = m.group(0) if m else ""
assert gauge_block and peaks_block and ownskill_block, "a carried-over block went missing; restore the page from git first"
# the two carried-over studies become sub-sections of this one (h3), so the contents list stays at h2 level
peaks_block = re.sub(r'<h2(?: id="[^"]*")?>Seasonal peaks: model vs gauge</h2>', "<h3>Seasonal peaks: model vs gauge</h3>", peaks_block)
ownskill_block = re.sub(r"<h2(?: id=\"[^\"]*\")?>Forecast skill against each model's own reanalysis</h2>",
                        "<h3>Forecast skill against each model's own reanalysis</h3>", ownskill_block)
gauge_block = gauge_block.replace("<h3>How each model maps the RP3 events, gauge by gauge</h3>",
                                  "<h3>How each model maps the 1-in-3 events, gauge by gauge (event matching within 7 days)</h3>")
_sm = json.loads((S / "station_metrics.json").read_text(encoding="utf-8"))


def _col(season, river, model, key):
    return [r[key] for r in _sm if r["season"] == season and r["river"] == river and r["model"] == model]


def _tot(model):
    x = [r["rp3"] for r in _sm if r["model"] == model]
    return sum(v["hits"] for v in x), sum(v["gauge_events"] for v in x), sum(v["false_alarms"] for v in x)


def _lag(v):
    return rng(v, "{:+d}").replace("+0", "0")


_g3, _v3 = _tot("Google"), _tot("GloFAS v5")
_st_rows = "".join(
    f"<tr><td>{se}</td><td>{rv.title()}</td><td>{rng(_col(se, rv, 'Google', 'rho'))}</td><td>{rng(_col(se, rv, 'GloFAS v5', 'rho'))}</td>"
    f"<td>{_lag(_col(se, rv, 'Google', 'lag_days'))}</td><td>{_lag(_col(se, rv, 'GloFAS v5', 'lag_days'))}</td></tr>"
    for se in ("Gu", "Deyr") for rv in ("juba", "shabelle"))
station_prose = (
    "The next table sums up the table above by season and river: the range of rank correlations across the river's points, "
    "and the range of best lags in days. A negative lag means the model trails the gauge.</p>"
    '<div class="tablewrap"><table class="data"><thead><tr><th>season</th><th>river</th><th>Google, rank correlation</th>'
    "<th>GloFAS v5, rank correlation</th><th>Google, best lag</th><th>GloFAS v5, best lag</th></tr></thead>"
    f"<tbody>{_st_rows}</tbody></table></div>"
    f"<p>At 1-in-3, over the seven points and both seasons, Google's crossings match {_g3[0]} of the gauges' {_g3[1]} events "
    f"with {_g3[2]} false alarms. GloFAS v5's match {_v3[0]} of {_v3[1]} with {_v3[2]}.")
station = """    <h2>Station by station</h2>
    <p>This section gathers the station-level results. The table scores Google and GloFAS
      v5 at each of the seven points, per season, on two things: how closely its daily
      series ranks the days like the gauge's level record (Spearman rank correlation at the
      best lag between minus 10 and plus 30 days, positive when the model leads the gauge;
      the search shifts the gauge's full-year series, so it does not suffer the understated
      lags that review note R2 flags in the selection table above),
      and whether the model's own 1-in-3 and 1-in-5 crossings in a season match the gauge's
      own crossings, counted by year over the years the gauge reported (at least 30 readings
      in the season, 2000 to 2023). Gauge levels are fitted on 2000 to 2023 and model
      thresholds on 1999 to 2023, as elsewhere on the page. The adopted model for each window
      is in bold. Bardheere's and Bualle's records are short or suspect (see the tail-ratio
      figure above), so their rows carry less weight.</p>
""" + station_table + """
    <p>""" + station_prose + """</p>
    <details class="supp"><summary>Event matching per gauge: hit and false-alarm rates on 1-in-3 crossings</summary>
    <div class="supp-body">
""" + gauge_block + """
    </div></details>
""" + peaks_block + ownskill_block
t = replace_section(t, "station-by-station", station, "    <h2>Thresholds and calibration</h2>")

# ------------------------------------------------------------------ 3. model timeline, every year
tla = json.loads((S / "model_timeline_all.json").read_text(encoding="utf-8"))


def dshort(iso):
    return datetime.fromisoformat(iso).strftime("%d %b").lstrip("0") if iso else None


def cell_date(iso, onset_iso, archive=True):
    if not archive:
        return "no archive"
    if not iso:
        return "never"
    s = dshort(iso)
    if onset_iso:
        n = (datetime.fromisoformat(onset_iso) - datetime.fromisoformat(iso)).days
        s += " (on the day)" if n == 0 else (f" ({n} d before)" if n > 0 else f" ({-n} d after)")
    return s


tl_rows = "".join(
    f"<tr><td>{r['window']}</td><td>{r['year']}{' *' if r['severe'] else ''}</td>"
    f"<td>{('flood' if r['gauge_flood'] else ('none' if r['gauges_reporting'] else 'not reporting'))}</td>"
    f"<td>{dshort(r['onset3']) or ''}</td><td>{dshort(r['onset5']) or ''}</td>"
    f"<td>{cell_date(r['google_rean'], r['onset3'])}</td><td>{cell_date(r['glofas_v5_rean'], r['onset3'])}</td>"
    f"<td>{cell_date(r['google_issue'], r['onset3'], r['google_archive'])}</td>"
    f"<td>{cell_date(r['glofas_v4_issue'], r['onset3'], r['v4_archive'])}</td></tr>"
    for r in tla)
figs_years = "".join(
    f'    <figure><img src="figs/l_years_{s}_{rv}.png{V}" alt="{w}: when each model would have flagged, every year 1999 to 2023"></figure>\n'
    for s, rv, w in (("deyr", "juba", "Deyr Juba"), ("deyr", "shabelle", "Deyr Shabelle"), ("gu", "juba", "Gu Juba"), ("gu", "shabelle", "Gu Shabelle")))


def _lead(r, key):
    return (datetime.fromisoformat(r["onset3"]) - datetime.fromisoformat(r[key])).days if r[key] else None


def _days(v):
    return f"{rng(v, '{:d}')} d" if v else ""


_tl = []
for _w in ("Deyr Juba", "Deyr Shabelle", "Gu Juba", "Gu Shabelle"):
    _rs = [r for r in tla if r["window"] == _w]
    for _name, _key, _arch in (("Google reanalysis", "google_rean", None), ("GloFAS v5 reanalysis", "glofas_v5_rean", None),
                               ("Google forecast", "google_issue", "google_archive"), ("GloFAS v4 forecast", "glofas_v4_issue", "v4_archive")):
        _in = [r for r in _rs if _arch is None or r[_arch]]
        _fl = [r for r in _in if r["gauge_flood"]]
        _nf = [r for r in _in if not r["gauge_flood"] and r["gauges_reporting"]]
        _ld = [x for x in (_lead(r, _key) for r in _fl) if x is not None]
        _b, _a = [x for x in _ld if x >= 1], [-x for x in _ld if x < 1]
        _tl.append(f"<tr><td>{_w}</td><td>{_name}</td><td>{len(_ld)} of {len(_fl)}</td>"
                   f"<td>{len(_b)}{' (' + _days(_b) + ')' if _b else ''}</td><td>{len(_a)}{' (' + _days(_a) + ')' if _a else ''}</td>"
                   f"<td>{sum(r[_key] is not None for r in _nf)} of {len(_nf)}</td></tr>")
tl_summary = "".join(_tl)
timeline = f"""    <h2>When each model would have flagged, year by year</h2>
    <p>One timeline per window, one row per year from 1999 to 2023, on calendar dates within
      the season. Each model runs the window's point count over 1-in-3 station levels fitted
      on its own reanalysis, rather than at the adopted return periods, so this is the earliest
      a flag could reasonably have come; the years without a gauge flood show what that
      costs in extra flags. Diamonds are the first day the reanalysis crossed (Google in blue,
      GloFAS v5 in teal). Triangles are the first forecast issue that crossed at leads 1 to 7 (1 to 5 for Google, the days its live feed serves):
      the Google reforecast covers 2016 onwards, the GloFAS v4 reforecast 2003 to 2023 at
      two issues a week. The grey band runs from the gauges' two-gauge 1-in-3 crossing to
      their 1-in-5 crossing, and an asterisk marks a severe season. The text at right gives
      days before or after the gauges' 1-in-3 crossing, or, in years without a gauge flood,
      which models flagged. The Juba gauges did not report in 1999 to 2001 and the Shabelle
      gauges in 1999.</p>
""" + figs_years + """
    <p>The table below counts, for each window and each record, how many flood years met the
      rule at 1-in-3. It splits them into those that met it before the second gauge crossed, with
      the range of days, and those that met it on the day or later. The last column counts the
      years without a gauge flood that still met the rule. Forecast rows cover only the years in
      the archive.</p>
    <div class="tablewrap">
    <table class="data" style="font-size:12.5px"><thead><tr><th>window</th><th>record</th><th>flood years met</th>
      <th>before the second gauge</th><th>on the day or after</th><th>met in years without a gauge flood</th></tr></thead>
    <tbody>""" + tl_summary + """</tbody></table></div>
    <details class="supp"><summary>Every year in a table: dates and leads</summary>
    <div class="supp-body">
    <p>Dates are the first day the rule crossed (reanalysis) or the first issue that crossed
      (forecast), with the lead against the gauges' two-gauge 1-in-3 crossing in brackets
      where there was one.</p>
    <div class="tablewrap">
    <table class="data" style="font-size:12px"><thead><tr><th>window</th><th>year</th><th>gauge benchmark</th>
      <th>gauges 1-in-3</th><th>gauges 1-in-5</th><th>Google reanalysis</th><th>GloFAS v5 reanalysis</th>
      <th>Google forecast issue</th><th>GloFAS v4 forecast issue</th></tr></thead>
    <tbody>""" + tl_rows + """</tbody></table></div>
    </div></details>
"""
t = replace_section(t, "model-timeline", timeline, "    <h2>Open items before a trigger report</h2>")

# ------------------------------------------------------------------ 4. observational fallback
lev = {s["window"]: s["levels"] for s in obs["summary"]}
sm = {s["window"]: s for s in obs["summary"]}
_bt = sorted(r["bank1_vs_trigger"] for r in obs["rows"] if r["bank1"] and r["trigger"] and r["bank1_vs_trigger"] is not None)
assert _bt and min(_bt) >= 0, _bt
_same = [f"{r['window'].split()[0]} {r['year']} on the {r['window'].split()[1]}" for r in obs["rows"]
         if r["bank1"] and r["trigger"] and r["bank1_vs_trigger"] == 0]
_pos = [x for x in _bt if x > 0]
_bt_txt = f"{min(_pos)} to {max(_pos)} days earlier" + (f" (on the same day in {' and '.join(_same)})" if _same else "")
# season activations: a year reached in both Gu and Deyr counts twice
_n_env = sum(len(set().union(*(set(w_["models"][w_["adopted_model"]]["activations"]) for w_ in metrics["windows"] if w_["season"] == s_)))
             for s_ in ("gu", "deyr"))
_n_add = sum(len(s_["added_outside_benchmark_by_bank_full"]) for s_ in obs["summary"])
# the paragraph below names the seasons; it holds only while these are the facts
assert all(not s_["recovered_by_bank_full"] for s_ in obs["summary"]), "a benchmark season is recovered by bank full: rewrite the paragraph"
assert ({(s_["window"], tuple(s_["added_outside_benchmark_by_bank_full"])) for s_ in obs["summary"] if s_["added_outside_benchmark_by_bank_full"]}
        == {("Deyr Shabelle", (2015,)), ("Gu Shabelle", (2015, 2021))})
assert not ({2015, 2021} & set(metrics["envelope"]["activations"]))
fallback = f"""    <h2>An observational fallback: bank full at the gauges</h2>
    <p>SWALIM publishes an official bank-full level for each gauge, the reading at which the
      river tops its banks (Juba: {lev['Deyr Juba']}; Shabelle: {lev['Deyr Shabelle']}), and
      a high-risk level below it. This section scores an observational trigger set at those
      levels, on its own and as a fallback that releases funds when no forecast window has
      activated. Two limits apply. The gauge record is capped at bank full, so a reading at
      bank full means at least bank full. Bardheere's official bank-full level (10.4 m) is
      above the highest reading in its record (8.0 m), so that gauge can never reach it.</p>
    <figure><img src="figs/l_obs_fallback.png{V}" alt="Years in which the gauges reached the high-risk and bank-full levels, against the benchmark and the forecast trigger">
      <figcaption>Per window and year: the benchmark (two gauges over 1-in-3, over 1-in-5),
        the adopted forecast trigger's activations, and the years in which two gauges read the
        high-risk level, one gauge read bank full, and two did.</figcaption></figure>
    <details class="supp"><summary>Every season in a table: dates, stations and lags</summary>
    <div class="supp-body">
""" + obs_table + f"""
    </div></details>
    <p>Where a gauge reached bank full in a benchmark flood, it did so between 9 days before
      and 9 days after the 1-in-5 crossing: Deyr Shabelle 2006, 2019 and 2023 at 1 day before, 3 days after and 7 days
      before; Gu Shabelle 2016 and 2020 on the day and Gu Shabelle 2023 at 9 days before; Deyr
      Juba 2023 at 9 days after. In each of those seasons the trigger's rule had already been
      met on its record, {_bt_txt}. No Juba gauge has read bank full in Gu in the record. Bank full confirms a
      flood; it does not warn of one.</p>
    <p>The fallback adds no benchmark season to the adopted trigger: in every benchmark
      season where a gauge read bank full, the trigger's rule is also met on its record. It
      adds three seasons the two-gauge benchmark does not call floods: Deyr 2015 and Gu 2015
      on the Shabelle, and Gu 2021 at Belet Weyne. All three had flooding. Gu 2021 is the
      flood the benchmark misses because the gauge is censored at bank full; SWALIM reported
      flooding upstream of Belet Weyne and EM-DAT records 400,000 people affected. In both
      2015 seasons SWALIM issued high-risk watches or a Flood Alert, with floods reported at
      Jamame and Jilib. The fallback would therefore have released funds in three seasons the
      forecast trigger did not (Gu 2015, Deyr 2015 and Gu 2021, all on the
      Shabelle), each time at or after the point where the river was already over its banks.
      In 2015 and 2021 no window activated at all, so the envelope's activation rate would
      rise from {_n_env} to {_n_env + _n_add} activations in 25 years, about 1-in-{26 / (_n_env + _n_add):.1f}.</p>
    <p>The high-risk level is too loose to release funds on its own. Two Juba gauges at the
      high-risk level occurs in seven Deyr seasons (2006, 2011, 2014, 2017, 2019, 2022,
      2023), three of them (2011, 2019, 2022) in seasons without a two-gauge flood. Two Shabelle gauges at the high-risk
      level in Deyr matches the five severe Deyr seasons exactly; in Gu it adds 2005, 2010 and 2018.
      It is the level at which SWALIM's own bulletins escalate, and the SWALIM section above
      shows that step arriving 1 to 7 days before onset in six of the twelve seasons with a
      bulletin and a gauge event. On this record the
      fallback would be: bank full at any monitored gauge releases the action funds when no
      forecast window has activated, and two gauges at the high-risk level counts as a
      readiness signal, not a release. SWALIM publishes the gauge readings daily with about
      a day's delay, so the fallback's lead is zero or negative. It covers floods the models
      miss; it does not add lead time.</p>
"""
t = replace_section(t, "obs-fallback", fallback, "    <h2>Open items before a trigger report</h2>")

PAGE.write_text(t, encoding="utf-8")
print("assembled; moved blocks:", bool(gauge_block), bool(peaks_block), bool(ownskill_block))
