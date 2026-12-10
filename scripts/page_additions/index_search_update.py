"""Rewrite the search-dependent sections of the analysis page (pages/trigger-single-model/index.html)
from the search re-run on Google's November 2026 model:

  search_ties.json     (search_ties.py)          tie counts per provider set, season activations,
                                                 thresholds 1-in-3 to 1-in-10
  model_compare.json   (model_compare_dump.py)   tail ratios and per-gauge event matching
  metrics.json         (metrics_build.py)        each window's rule run on each model
  ../../pages/trigger-single-model/trigger.json and selection_detail.json (build_multisource_variant.py,
                                                 run with SOM_TRIGGER_OUT set to a scratch folder)

Sections: "What happens if Google Flood Hub goes away", "How the model was chosen", "Why the models
perform the way they do", the forecast refit under "Calibrated on the reanalysis, checked on the
forecasts", the Google archive years under "Would it have worked operationally", the threshold range,
the all-providers note and the provider-switch cells. Idempotent. Run after index_config_update.py and
before toc_inject.py.
"""
import json
import re
from pathlib import Path

S = Path(__file__).parent
PAGE_DIR = Path(__file__).resolve().parents[2] / "pages" / "trigger-single-model"
PAGE = PAGE_DIR / "index.html"
V = "?v=202612040000"
G = "google_grrr_2026_11"
NICE = {G: "Google", "glofas_v5": "GloFAS v5", "glofas_v4": "GloFAS v4", "geoglows": "GEOGloWS"}
WNAME = {"juba_gu": "Gu Juba", "shabelle_gu": "Gu Shabelle", "juba_deyr": "Deyr Juba", "shabelle_deyr": "Deyr Shabelle"}
WORDER = ["juba_gu", "shabelle_gu", "juba_deyr", "shabelle_deyr"]
STN = {"dollow": "Dollow", "luuq": "Luuq", "bardheere": "Bardheere", "bualle": "Bualle", "belet_weyne": "Belet Weyne",
       "bulo_burti": "Bulo Burti", "jowhar": "Jowhar"}

T = json.loads((S / "search_ties.json").read_text(encoding="utf-8"))
M = json.loads((S / "model_compare.json").read_text(encoding="utf-8"))
metrics = json.loads((S / "metrics.json").read_text(encoding="utf-8"))
trig = json.loads((PAGE_DIR / "trigger.json").read_text(encoding="utf-8"))
sel = json.loads((PAGE_DIR / "selection_detail.json").read_text(encoding="utf-8"))
t = PAGE.read_text(encoding="utf-8")
yl = lambda ys: ", ".join(str(y) for y in ys)


def block(key, html, start, end):
    """Replace the marked block `key`, or the first span from `start` to `end` (inclusive), with the marked html."""
    global t
    b, e = f"<!-- begin {key} -->", f"<!-- end {key} -->"
    new = f"{b}\n{html}\n{e}"
    if b in t:
        i, j = t.index(b), t.index(e) + len(e)
    else:
        assert t.count(start) == 1, (key, start[:60], t.count(start))
        i = t.index(start)
        j = t.index(end, i) + len(end)
    t = t[:i] + new + t[j:]


def resub(pattern, repl, done=None, flags=re.S):
    """One regex replacement; passes silently when the page already carries the new text."""
    global t
    t, n = re.subn(pattern, repl, t, count=1, flags=flags)
    assert n == 1 or (done and done in t), pattern[:70]


def sources_table(s):
    """Which source carries each window, as a count of the tied combinations."""
    ms_ = [m for m in (G, "glofas_v5", "glofas_v4", "geoglows") if any(m in s["sources"][w] for w in WORDER)]
    rows = "".join(f"<tr><td>{WNAME[w]}</td>" + "".join(f"<td>{s['sources'][w].get(m, 0)}</td>" for m in ms_) + "</tr>" for w in WORDER)
    return ('<div class="tablewrap"><table class="data"><thead><tr><th>window</th>' + "".join(f"<th>{NICE[m]}</th>" for m in ms_)
            + f"</tr></thead><tbody>{rows}</tbody></table></div>")


def seasons_table(s):
    rows = "".join(f"<tr><td>{x['n']}</td><td>{yl(x['gu'])}</td><td>{yl(x['deyr'])}</td></tr>" for x in s["season_sets"])
    return ('<div class="tablewrap"><table class="data"><thead><tr><th>combinations</th><th>Gu seasons reached</th><th>Deyr seasons reached</th>'
            f"</tr></thead><tbody>{rows}</tbody></table></div>")


def sources(s):
    return "; ".join(f"{WNAME[w]}: " + ", ".join(f"{NICE[m]} {n}" for m, n in sorted(s["sources"][w].items(), key=lambda kv: -kv[1])) for w in WORDER)


def best(s):
    b = s["best"]
    nf = "none in a year without a gauge flood" if b["no_flood"] == 0 else f"{b['no_flood']} in years without a gauge flood"
    assert T["severe_unit"] == "seasons"
    sev = f"all {b['severe']} severe seasons" if b["severe"] == T["n_severe"] else f"{b['severe']} of the {T['n_severe']} severe seasons"
    return f"{b['activations']} activations in 25 years (1-in-{b['rp']}), {sev}, {nf}"


A, ALL, NG = T["adopted"], T["all"], T["nogoogle"]
assert A["configured_among_ties"] and ALL["configured_among_ties"], "the configured mechanism is not among the tied best: rewrite the text"
RNG = f"1-in-{T['rps'][0]} to 1-in-{T['rps'][-1]}"

# ------------------------------------------------------------------ what happens if Google goes away
block("no-google", f"""    <h3 id="what-happens-if-google-flood-hub-goes-away">What happens if Google Flood Hub goes away</h3>
    <p>Without Google, the search tries {NG['scored']:,} combinations of GloFAS v5, GloFAS v4 and GEOGloWS.
      {NG['in_range']:,} fall between 1-in-3.0 and 1-in-3.6. {NG['ties']} share the best score: {best(NG)}.
      The first table counts, for each window, how many of the {NG['ties']} run on each source. The second lists the
      seasons they reach.</p>
    {sources_table(NG)}
    {seasons_table(NG)}
    <p>{'None of them reaches Gu 2023. They reach 2023 through Deyr.' if all(2023 not in x['gu'] and 2023 in x['deyr'] for x in NG['season_sets']) else ''}
      GEOGloWS is still the one model whose thresholds cannot yet be fitted on its own forecasts.</p>""",
      '    <h3 id="what-happens-if-google-flood-hub-goes-away">', "backtest.</p>")

# ------------------------------------------------------------------ how the model was chosen
block("search-steps", f"""<ol>
<li><strong>Build the candidate rules.</strong> For a window and a candidate model, put a threshold at every one of the river's points, taken from that model's own annual maxima ({RNG}). The window activates in a year when at least N points cross in that season.</li>
<li><strong>Score the envelope, not the window.</strong> The money is released when any of the four windows activates, so candidates are judged on that union: how often it activates, how many of the severe seasons it reaches, and how often it activates in a year with no recorded flood. The amount is released per season, so a year reached in both Gu and Deyr counts as two activations.</li>
<li><strong>Apply the constraints.</strong> Thresholds never below 1-in-{T['rps'][0]} nor above 1-in-{T['rps'][-1]}; all seven points monitored; at least two must agree but never all of them; every window must activate at least twice in 25 years.</li>
<li><strong>Pick.</strong> Nearest 1-in-3 overall with the most severe seasons reached. Ties break on fewer no-flood activations, then on tracking correlation.</li>
</ol>
    <p><strong>The search was re-run on 4 December 2026,</strong> on the model Google has served since
      30 November 2026. It tries {A['scored']:,} combinations of the GloFAS and Google sources. {A['in_range']:,} fall
      between 1-in-3.0 and 1-in-3.6. {A['ties']} share the best score: {best(A)}. The configured mechanism is one of
      the {A['ties']}. The tie-break in step 4 does not single it out: among the tied combinations, the sources follow the
      choice made in August 2026, and the Gu levels were set on 3 December 2026 so that Gu keeps four seasons.
      The first table lists the seasons they reach. The second counts, for each window, how many of
      the {A['ties']} run on each source: the search does not single out one source per window.</p>
    {seasons_table(A)}
    {sources_table(A)}""", "<ol>\n<li><strong>Build the candidate rules.</strong>", "</ol>")

# ------------------------------------------------------------------ why the models perform the way they do
tail = {tuple(k.split("|")): v for k, v in M["tail"].items()}


def tr(st, m):
    v = list(tail[(st, m)].values())
    return f"{min(v):.2f} to {max(v):.2f}"


resub(r'(<figcaption>Each model\'s return level divided by the observed return level, RP3 to\s+RP6, at the four gauges with published discharge\.) The lines are close to flat: the\s+bias is a constant scale factor and does not grow with severity\.',
      r"\1", done="at the four gauges with published discharge. Models shown")
block("tail-google", f"""      <li><strong>Google GRRR</strong> reads {tr('belet_weyne', G)} times observed at Belet Weyne,
        {tr('bulo_burti', G)} at Bulo Burti and {tr('luuq', G)} at Luuq.</li>""",
      "      <li><strong>Google GRRR is close on the Shabelle</strong>", "at Luuq.</li>")
_b = [v for (st, m), d in tail.items() if st == "bardheere" for v in d.values()]
block("tail-bardheere", f"""      <li><strong>Bardheere disagrees with everything</strong> ({min(_b):.2f} to {max(_b):.2f} across the
        candidates). That points to problems with the gauge record there, not with the
        models.</li>""", "      <li><strong>Bardheere disagrees with everything</strong>", "models.</li>")

win = {w["window"]: w for w in metrics["windows"]}


def acts(wname, m):
    return set(win[wname]["models"][m]["activations"])


_g23 = {(w, m) for w in ("Gu Juba", "Gu Shabelle") for m in (G, "glofas_v5", "glofas_v4") if 2023 in acts(w, m)}
assert _g23 == {("Gu Shabelle", G)}, _g23
resub(r"Gu 2023 is missed by every candidate; the envelope catches 2023 through\s+the Deyr windows\.",
      "Gu 2023 is reached on the Shabelle by Google's rule and by neither GloFAS version; the Deyr windows reach 2023 on both rivers.",
      done="Gu 2023 is reached on the Shabelle by Google's rule")
_sp = M["fc_action_spans"]
assert _sp[G][0] == 2016 and _sp[G][1] >= 2023 and _sp["glofas_v4"] == [2003, 2023], _sp
resub(r"shown per row: 2016-2023 for Gu, 2016-2022 for\s+Deyr, because Google's archive ends in June 2023\.",
      "shown per row: 2016-2023 in both seasons. Google is read 1 to 5 days ahead, the days its live feed serves.",
      done="shown per row: 2016-2023 in both seasons.")
resub(r"shown per row: 2016-2023 in both seasons\.(?! Google is read)",
      "shown per row: 2016-2023 in both seasons. Google is read 1 to 5 days ahead, the days its live feed serves.",
      done="Google is read 1 to 5 days ahead, the days its live feed serves.")


def rule_cell(wname, m):
    w = win[wname]
    a = acts(wname, m)
    nf = sorted(a - set(w["flood_years"]))
    return (f"{yl(sorted(a)) or 'no year'}<br><span class=\"muted\">{len(a & set(w['severe_years']))} of {len(w['severe_years'])} severe seasons"
            + (f"; without a gauge flood: {yl(nf)}" if nf else "") + "</span>")


def rule_row(wname):
    w = win[wname]
    return (f"<tr><td>{wname}</td><td>{w['n_req']} of {4 if 'Juba' in wname else 3} over 1-in-{w['rp']}</td>"
            f"<td>{rule_cell(wname, G)}</td><td>{rule_cell(wname, 'glofas_v5')}</td></tr>")


block("source-facts", f"""    <div class="callout">
      <strong>Google and GloFAS v5 at each window's rule.</strong> The table lists the years each model's own
      record activates, 1999 to 2023, and how many of the window's severe seasons are among them.
      <div class="tablewrap"><table class="data"><thead><tr><th>window</th><th>rule</th><th>Google</th><th>GloFAS v5</th></tr></thead>
      <tbody>{''.join(rule_row(w) for w in ("Gu Juba", "Gu Shabelle", "Deyr Juba", "Deyr Shabelle"))}</tbody></table></div>
      <p><strong>Forecast archives.</strong> Google's reforecast covers 2016 to 2025. GloFAS v5 has no
        reforecast. The only GloFAS lead-time archive is v4 (2003 to 2023). The Deyr windows keep their
        thresholds on the v5 reanalysis record. Until GloFAS ships a v5 forecast they are
        monitored on the v4 forecast, with levels refit on v4's own climatology at the
        same return periods.</p>
    </div>""", '    <div class="callout">\n      <strong>Why Google carries Gu and GloFAS v5 carries Deyr.</strong>', "</div>")

det = {(d["station"], d["source"]): d for d in M["detection"]}


def det_list(m):
    return ", ".join(f"{STN[st]} {det[(st, m)]['POD']:.2f} ({det[(st, m)]['FAR']:.2f})" for st in STN if (st, m) in det)


block("detection-geoglows", f"""    <p class="altonly"><strong>GEOGloWS on the same events,</strong> share of each gauge's 1-in-3 events matched
      with the false-alarm share in brackets: {det_list('geoglows')}. These detection numbers,
      together with the threshold problem described above, are why it is left out of the
      adopted design.</p>""", '    <p class="altonly"><strong>GEOGloWS maps the RP3 events least well of the models', "adopted design.</p>")
block("detection-models", f"""    <p>The table gives, for each gauge, the share of its 1-in-3 events each model matched and the
      share of the model's own crossings with no gauge event behind them (false alarms).</p>
    <div class="tablewrap"><table class="data"><thead><tr><th>gauge</th><th>GloFAS v5, matched</th><th>GloFAS v5, false alarms</th>
      <th>Google, matched</th><th>Google, false alarms</th></tr></thead>
    <tbody>{''.join(f"<tr><td>{STN[st]}</td><td>{det[(st, 'glofas_v5')]['POD']:.2f}</td><td>{det[(st, 'glofas_v5')]['FAR']:.2f}</td><td>{det[(st, G)]['POD']:.2f}</td><td>{det[(st, G)]['FAR']:.2f}</td></tr>" for st in STN)}</tbody></table></div>""",
      "    <p><strong>GloFAS v5 is best or joint-best at six of the seven gauges</strong>", "which is why it carries Gu.</p>")
_j = [det[("jowhar", m)] for m in (G, "glofas_v5", "geoglows")]
resub(r"<strong>No model does well at Jowhar</strong> \([\d.]+ to [\d.]+, false alarms [\d.]+\s+and up\)",
      f"<strong>No model does well at Jowhar</strong> ({min(d['POD'] for d in _j):.2f} to {max(d['POD'] for d in _j):.2f}, false alarms {min(d['FAR'] for d in _j):.2f}\n      and up)")
_n = [d["n_events"] for d in M["detection"]]
block("small-samples", f"""    <div class="callout warn">
      <strong>Small samples.</strong> Each gauge has only {min(_n)} to {max(_n)} observed RP3 events in
      the scoring window, so a single event moves a rate by 0.1 or more.
    </div>""", '    <div class="callout warn">\n      <strong>Small samples.</strong>', "</div>")

# ------------------------------------------------------------------ the forecast refit
fr = trig["action"]["forecast_nogeoglows"]
fe = fr["envelope"]
rows = "".join(f"<tr><td>{WNAME[w].split()[1]} {WNAME[w].split()[0]}</td><td>{NICE[fr['windows'][w]['source']]}</td><td>1-in-{fr['windows'][w]['rp']}</td>"
               f"<td>{fr['windows'][w]['n_req']} of {fr['windows'][w]['n_of']}</td><td>{yl(fr['windows'][w]['years'])}</td></tr>"
               for w in ("juba_gu", "juba_deyr", "shabelle_gu", "shabelle_deyr"))
resub(r"<tbody><tr><td>Juba Gu</td><td>GloFAS v4</td><td>1-in-\d+</td><td>\d of 4</td><td>[\d, ]+</td></tr><tr><td>Juba Deyr</td><td>GloFAS v4</td>.*?</tbody>",
      lambda m_: f"<tbody>{rows}</tbody>")
# severe coverage by season: a year severe in both Gu and Deyr is two
_fr_span = set(range(fr["years"][0], fr["years"][1] + 1))
assert len(_fr_span) == fe["n_years"], (fr["years"], fe["n_years"])
_fsev = {(w.split("_")[1], y) for w in fr["windows"] for y in win[WNAME[w]]["severe_years"] if y in _fr_span}
_fact = {(w.split("_")[1], y) for w in fr["windows"] for y in fr["windows"][w]["years"]}
_missed = [f"{s_.title()} {y_}" for s_, y_ in sorted(_fsev - _fact, key=lambda p_: (p_[1], p_[0]))]
# the builder scores the same envelope by season: the two counts must agree
assert (len(_fsev & _fact), len(_fsev), _missed) == (fe["severe_caught"], fe["n_severe"], fe["severe_missed"]), (_missed, fe)
_missed_txt = (", ".join(_missed[:-1]) + " and " + _missed[-1]) if len(_missed) > 1 else "".join(_missed)
resub(r"<p><strong>Envelope 1-in-[\d.]+</strong>.*?</p>",
      f"<p><strong>Envelope 1-in-{fe['env_rp']}</strong>: {fe['fires']} activations in {fe['n_years']} years, counting a year reached in "
      f"both Gu and Deyr twice. It reaches {len(_fsev & _fact)} of the {len(_fsev)} severe seasons"
      + (f"; {_missed_txt} {'is' if len(_missed) == 1 else 'are'} not reached" if _missed else "") + ".</p>")
resub(r"thresholds from 1-in-3 to 1-in-\d+\.", f"thresholds from 1-in-{fr['rps_available'][0]} to 1-in-{fr['rps_available'][-1]}.")

# ------------------------------------------------------------------ archive years, threshold range
resub(r"use their own reforecast \(2016(?:–|&ndash;)2023\)", "use their own reforecast (2016 to 2025)", done="use their own reforecast (2016 to 2025)")
resub(r"<strong>1-in-3 is the floor and a quarter of the record is the\s+ceiling</strong>, which on 25 years allows 1-in-3 to 1-in-6\.",
      f"<strong>1-in-{T['rps'][0]} is the floor and 1-in-{T['rps'][-1]} the ceiling</strong> of the search.", done="the ceiling</strong> of the search.")

# ------------------------------------------------------------------ the all-providers view
block("all-providers", f"""    <div class="callout warn altonly" style="margin-top:18px">
      <strong>You are viewing the all-providers view.</strong> With GEOGloWS allowed to compete, the search
      tries {ALL['scored']:,} combinations. {ALL['ties']} share the best score: {best(ALL)}. The configured
      mechanism is one of them. By window, the {ALL['ties']} run on: {sources(ALL)}. The tables show the configured
      mechanism in both views. The comparison sections further down show every candidate model whatever the
      setting here: they are evidence about models, not statements about what was chosen.
    </div>""", '    <div class="callout warn altonly" style="margin-top:18px">', "</div>")
# the switch's table cells showed the August all-providers configuration: both views now show the configured mechanism
n_cells = 0


def _same(m_):
    global n_cells
    n_cells += 1
    inner = m_.group(4)
    alt2 = f' data-alt2="{inner}"' if m_.group(3) else ""
    return f'<{m_.group(1)} class="{m_.group(2)}" data-alt="{inner}"{alt2}>{inner}</{m_.group(1)}>'


t = re.sub(r'<(td|span) class="((?:v )?vswap)" data-alt="[^"]*"( data-alt2="[^"]*")?>([^<"]*)</\1>', _same, t)

# ------------------------------------------------------------------ data, figures
blob = '  "selection_detail.json": ' + json.dumps(sel).replace("</", "<\\/")
t, k = re.subn(r'  "selection_detail\.json": \{.*?\}(?=,\n)', lambda _: blob, t, count=1, flags=re.S)
assert k == 1, "inline copy of selection_detail.json not found"
t = re.sub(r"google_grrr(?!_2026_11)", G, t)          # the page script's model keys follow the data
t = re.sub(r"(figs/(?:a_selection|a_selection_all|g_tail|g_tail_all|h_detection|h_detection_all|j_window_scores|j_window_scores_all|j_window_scores_fc)\.png)\?v=\d+",
           rf"\1{V}", t)
PAGE.write_text(t, encoding="utf-8")
print("sections rewritten; switch cells aligned:", n_cells)
