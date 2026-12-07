"""Bring the hand-edited parts of the analysis page (pages/trigger-single-model/index.html) in line
with TRIGGER_CONFIG after the Gu windows moved to Google's November 2026 model: the headline tiles,
the Gu rows of the mechanism table, the envelope callout, the two-rivers block, the return-period
bookkeeping, the Gu 2024 paragraph, the readiness coverage counts, and a dated note on the sections
that record the August 2026 selection and have not been recomputed. Every number is computed here
with somlib from the windows' own records (levels fitted on 1999 to 2023). Idempotent: each block
is found by its markers or its fixed opening and closing text.

Run after activation_impact_update.py and before summary_page.py, then toc_inject.py.
"""
import json
import re
from pathlib import Path

import somlib as L
from src.constants import TRIGGER_CONFIG, TRIGGER_STATIONS
from src.monitoring.config import READINESS_RP_CAP

S = Path(__file__).parent
PAGE = Path(__file__).resolve().parents[2] / "pages" / "trigger-single-model" / "index.html"
t = PAGE.read_text(encoding="utf-8")
N = len(L.SPAN)
SHORT = {"google_grrr_2026_11": "Google GRRR", "glofas_v5": "GloFAS v5"}
WIN = [("juba", "gu"), ("juba", "deyr"), ("shabelle", "gu"), ("shabelle", "deyr")]
fmt = lambda d: f"{d.day} {d.strftime('%b')}"
yl = lambda ys: ", ".join(str(y) for y in sorted(ys))
rp = lambda k: f"{(N + 1) / k:.1f}"


def block(key, html, start, end):
    """Replace the marked block `key`, or the first span from `start` to `end` (inclusive), with the marked html."""
    global t
    b, e = f"<!-- begin {key} -->", f"<!-- end {key} -->"
    new = f"{b}\n{html}\n{e}"
    if b in t:
        i, j = t.index(b), t.index(e) + len(e)
    else:
        assert t.count(start) == 1, (key, t.count(start))
        i = t.index(start)
        j = t.index(end, i) + len(end)
    t = t[:i] + new + t[j:]


def once(old, new):
    global t
    if new in t and old not in t:
        return
    assert t.count(old) == 1, (old[:70], t.count(old))
    t = t.replace(old, new)


# ------------------------------------------------------------------ the record at the configured rules
dates, years = {}, {}
for k in WIN:
    c = TRIGGER_CONFIG[k]
    dates[k] = L.first_crossing_dates(c["source"], *k, c["rp"], c["n_req"])
    years[k] = set(dates[k])
    assert years[k] == L.activation_years(c["source"], *k, c["rp"], c["n_req"])
river = {r: years[(r, "gu")] | years[(r, "deyr")] for r in TRIGGER_STATIONS}
season = {s: years[("juba", s)] | years[("shabelle", s)] for s in ("gu", "deyr")}
env = river["juba"] | river["shabelle"]
flood_all, severe_all = set(), set()
for k in WIN:
    fl, sv, _ = L.benchmark(*k)
    flood_all |= fl
    severe_all |= sv
outside = sorted(env - flood_all)
# a bimodal year: a year reached in both Gu and Deyr counts as two activations (the amount is released per season)
n_env = len(season["gu"]) + len(season["deyr"])
n_river = {r: len(years[(r, "gu")]) + len(years[(r, "deyr")]) for r in river}
twice = sorted(season["gu"] & season["deyr"])
twice_txt = (f" {' and '.join(map(str, twice))} count{'s' if len(twice) == 1 else ''} twice, because it activates in both Gu and Deyr."
             if twice else "")

# severe seasons, counted the way activations are
sev_pairs, act_pairs = set(), set()
for k in WIN:
    sev_pairs |= {(k[1], y) for y in L.benchmark(*k)[1]}
    act_pairs |= {(k[1], y) for y in years[k]}
_sm = sorted(sev_pairs - act_pairs, key=lambda p_: (p_[1], p_[0]))
sev_season_txt = (f"Counted by season, {len(sev_pairs & act_pairs)} of the {len(sev_pairs)} severe seasons are reached: "
                  + ", ".join(f"{s_.title()} {y_}" for s_, y_ in _sm) + (" is" if len(_sm) == 1 else " are") + " not."
                  if _sm else f"Counted by season, all {len(sev_pairs)} severe seasons are reached.")

# ------------------------------------------------------------------ headline tiles
t, k1 = re.subn(r'(<span class="v vswap" data-alt="[^"]*">)1-in-[\d.]+(</span><span class="l">overall action return period \(either river\)</span>)',
                rf"\g<1>1-in-{rp(n_env)}\g<2>", t)
t, k2 = re.subn(r'(<span class="v vswap" data-alt="[^"]*">)1-in-[\d.]+ / 1-in-[\d.]+(</span><span class="l">per season, Deyr / Gu</span>)',
                rf"\g<1>1-in-{rp(len(season['deyr']))} / 1-in-{rp(len(season['gu']))}\g<2>", t)
assert (k1, k2) == (1, 1), (k1, k2)

# ------------------------------------------------------------------ mechanism table, Gu rows (the default view only)
for k in (("juba", "gu"), ("shabelle", "gu")):
    c = TRIGGER_CONFIG[k]
    name = f"{k[0].title()} Gu"
    pool = len(TRIGGER_STATIONS[k[0]])
    pat = (rf'(<tr><td>{name}</td><td class="vswap" data-alt="[^"]*" data-alt2="[^"]*">)[^<]*(</td><td class="vswap" data-alt="[^"]*" data-alt2="[^"]*">)[^<]*(</td>'
           rf'<td class="vswap" data-alt="[^"]*" data-alt2="[^"]*">GloFAS v4 ens-median: )\d of \d over 1-in-\d+-yr(</td>)')
    new = (rf"\g<1>{SHORT[c['source']]}: {c['n_req']} of {pool} points over their 1-in-{c['rp']}-yr thresholds\g<2>{rp(len(years[k]))} yr\g<3>"
           rf"{c['n_req']} of {pool} over 1-in-{min(c['rp'], READINESS_RP_CAP)}-yr\g<4>")
    t, n_ = re.subn(pat, new, t)
    assert n_ == 1, (name, n_)

# ------------------------------------------------------------------ the envelope callout
block("envelope-callout", f"""    <div class="callout">
      <strong>The envelope.</strong> The full amount is released whenever any window
      activates, so the union is what the 1-in-3 target applies to. As configured it would
      have released <strong>{n_env} times in {N} years, once every
      {rp(n_env)} years</strong>.{twice_txt} It activates in {'all ' + str(len(severe_all)) if env >= severe_all else str(len(env & severe_all)) + ' of the ' + str(len(severe_all))}
      years in which two or more of a river's gauges recorded a 1-in-5 or rarer season.
      {sev_season_txt}
      {('It also activates in ' + yl(outside) + ', which the two-gauge benchmark does not record as a flood.') if outside
       else 'It never activates in a year the two-gauge benchmark does not record as a flood.'}
    </div>""", '    <div class="callout">\n      <strong>The envelope.</strong>', "</div>")

# ------------------------------------------------------------------ how the two rivers behave together
shared = [(s, y) for s in ("gu", "deyr") for y in sorted(years[("juba", s)] & years[("shabelle", s)])]
rows, first = [], {"juba": [], "shabelle": [], "same": []}
for s, y in shared:
    dj, ds = dates[("juba", s)][y], dates[("shabelle", s)][y]
    n = (ds - dj).days
    who = "juba" if n > 0 else "shabelle" if n < 0 else "same"
    first[who].append(f"{s.title()} {y}")
    rows.append(f"<tr><td>{s.title()} {y}</td><td>{fmt(dj)}</td><td>{fmt(ds)}</td><td>"
                + ("same day" if n == 0 else f"{'Juba' if n > 0 else 'Shabelle'} first, {abs(n)} d") + "</td></tr>")
only = {r: sorted(river[r] - river["shabelle" if r == "juba" else "juba"]) for r in river}
more, less = sorted(river, key=lambda r: -n_river[r])
adds = (f"The {less.title()} never activates in a year when the {more.title()} does not. The {more.title()} alone adds {' and '.join(map(str, only[more]))}."
        if not only[less] else f"The {more.title()} alone adds {yl(only[more])} and the {less.title()} alone {yl(only[less])}.")
order = " and ".join(f"the {r.title()} in {len(first[r])} ({', '.join(first[r])})" for r in ("juba", "shabelle") if first[r])
if first["same"]:
    order += f". Both cross on the same day in {', '.join(first['same'])}"
block("two-rivers", f"""    <h3 id="how-the-two-rivers-behave-together">How the two rivers behave together</h3>
    <p>The {more.title()} activates more often: {n_river[more]} times in {N} years (1-in-{rp(n_river[more])}) against the {less.title()}'s {n_river[less]}
      (1-in-{rp(n_river[less])}). {adds} In {len(shared)} seasons both rivers activate. The first to cross is
      {order}.</p>
<div class="tablewrap">
<table class="data">
<thead><tr><th>season</th><th>Juba crosses</th><th>Shabelle crosses</th><th>lead</th></tr></thead>
<tbody>
{chr(10).join(rows)}
</tbody>
</table>
</div>
    <p>Either window releases the full amount, so in a shared season the river that
      crosses first sets the response date.</p>""",
      '    <h3 id="how-the-two-rivers-behave-together">', "adds the years the Juba misses.</p>")

# ------------------------------------------------------------------ return-period bookkeeping (default view cells)
def cell(label, value_html):
    global t
    pat = rf'(<td>{re.escape(label)}</td><td class="vswap" data-alt="[^"]*" data-alt2="[^"]*">)[^<]*(</td><td class="vswap" data-alt="[^"]*" data-alt2="[^"]*">)[^<]*(</td>)'
    t, n_ = re.subn(pat, lambda m: m.group(1) + value_html[0] + m.group(2) + value_html[1] + m.group(3), t)
    assert n_ == 1, (label, n_)


for k in WIN:
    cell(f"{k[0].title()} {k[1].title()} action", (f"{len(years[k])}: {yl(years[k])}", f"{rp(len(years[k]))} yr"))
for r in river:
    cell(f"{r.title()} (Gu or Deyr)", (str(n_river[r]), f"{rp(n_river[r])} yr"))
cell("action, either river", (str(n_env), f"{rp(n_env)} yr"))
block("all-in", f"""    <p>Under all-in funding, where any activation releases the full envelope, the
      effective return period is the overall row: <strong>1-in-{rp(n_env)}</strong>.
      A year reached in both Gu and Deyr counts as two activations.
      The individual windows are set
      rarer than that on purpose, because four windows each calibrated to 1-in-3 give a
      union of roughly 1-in-1.5.</p>""", "    <p>Under all-in funding,", "union of roughly 1-in-1.5.</p>")

# ------------------------------------------------------------------ Gu 2024, after the fit years
G24 = json.loads((S / "gu2024_issue.json").read_text(encoding="utf-8"))
G24T = json.loads((S / "gu2024_trigger.json").read_text(encoding="utf-8"))
cj = TRIGGER_CONFIG[("juba", "gu")]
cs = TRIGGER_CONFIG[("shabelle", "gu")]
gi = {r: L.first_issue_dates(TRIGGER_CONFIG[(r, "gu")]["source"], r, "gu", TRIGGER_CONFIG[(r, "gu")]["rp"], TRIGGER_CONFIG[(r, "gu")]["n_req"],
                             span=range(1999, 2025)).get(2024) for r in ("juba", "shabelle")}
assert G24T["juba"][0] and not G24T["shabelle"][0] and gi["juba"] and not gi["shabelle"], (G24T, gi)
v4 = G24["juba"]["v4_fc_issue"]
assert v4[0] and G24["juba"]["rp"] == cj["rp"] and not G24["shabelle"]["v4_fc_issue"][0], "gu2024_issue.json is not at the configured rule: run gu2024_issue.py"
d = lambda s: f"{int(s.split()[0])} {s.split()[1]}"
_pk = list(G24["shabelle"]["peak_pct_of_level"].values())
assert max(_pk) < 100, "a Shabelle point is over its level on the GloFAS v4 forecasts: rewrite the sentence"
block("gu-2024", f"""    <p><strong>Gu 2024, the one year outside this record,</strong> was severe at the
      Shabelle gauges (all three over their 1-in-5) and a 1-in-3 flood at the Juba gauges
      (no gauge reached its 1-in-5; Luuq peaked 0.02 m below it). On Google's record, with levels
      fitted on 1999 to 2023, the Juba window's rule is met on {d(G24T['juba'][0])} ({', '.join(G24T['juba'][1])}).
      The Shabelle window's rule is not met. On Google's archived forecasts the Juba rule is first
      met on the issue of {fmt(gi['juba'][0])}. On the operational GloFAS v4 forecasts, at the same return
      periods, the Juba rule is first met on the issue of {d(v4[0])}, for {d(v4[1])}, with
      {len(v4[2])} of {G24['juba']['n_points']} points over their levels. On the same GloFAS v4 forecasts the Shabelle window does
      not activate: over the season the highest forecast at its three points reaches {min(_pk)} to {max(_pk)} per cent of
      their levels.</p>""", "    <p><strong>Gu 2024, the one year outside this record,</strong>", "</p>")

# ------------------------------------------------------------------ readiness coverage counts
tbl = re.search(r"<tr><td>Juba Gu</td><td>3 of 4 points over 1-in-5</td><td>([\d, ]*)</td><td>\d of \d</td></tr>", t)
assert tbl, "readiness table row for Juba Gu not found"
ready = {}
for name, k in (("Juba Gu", ("juba", "gu")), ("Juba Deyr", ("juba", "deyr")), ("Shabelle Gu", ("shabelle", "gu")), ("Shabelle Deyr", ("shabelle", "deyr"))):
    m = re.search(rf"(<tr><td>{name}</td><td>\d of \d points over 1-in-\d</td><td>)([\d, ]*)(</td><td>)\d of \d(</td></tr>)", t)
    assert m, name
    ready[k] = {int(y) for y in m.group(2).split(",") if y.strip()}
    t = t[:m.start()] + m.group(1) + m.group(2) + m.group(3) + f"{len(ready[k] & years[k])} of {len(years[k])}" + m.group(4) + t[m.end():]
n_act = sum(len(years[k]) for k in WIN)
n_cov = sum(len(ready[k] & years[k]) for k in WIN)
gu_act = len(years[("juba", "gu")]) + len(years[("shabelle", "gu")])
gu_cov = len(ready[("juba", "gu")] & years[("juba", "gu")]) + len(ready[("shabelle", "gu")] & years[("shabelle", "gu")])
de_act = len(years[("juba", "deyr")]) + len(years[("shabelle", "deyr")])
de_cov = n_cov - gu_cov
t, n_ = re.subn(r"led \d+ of the \d+ Gu window activations and \d+ of the \d+ Deyr ones",
                f"led {gu_cov} of the {gu_act} Gu window activations and {de_cov} of the {de_act} Deyr ones", t)
assert n_ == 1, n_

once("Ten of fourteen window activations have no readiness phase ahead of them.",
     f"{n_act - n_cov} of {n_act} window activations have no readiness phase ahead of them.")
t, n_ = re.subn(r"Juba Gu \d of \d covered, Juba Deyr \d of \d, Shabelle Gu \d of \d, Shabelle Deyr \d of \d\.",
                ", ".join(f"{k[0].title()} {k[1].title()} {len(ready[k] & years[k])} of {len(years[k])}" + (" covered" if i == 0 else "")
                          for i, k in enumerate(WIN)) + ".", t)
assert n_ == 1, n_

WORDS = {4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve", 13: "thirteen", 14: "fourteen"}
t, n_ = re.subn(r"(<a href=\"#R10\">R10</a>: )\w+ of \w+ activations have no readiness phase",
                rf"\g<1>{WORDS[n_act - n_cov]} of {WORDS[n_act]} activations have no readiness phase", t)
assert n_ == 1, n_

# ------------------------------------------------------------------ sections that record the August 2026 selection
NOTE = ('<p class="muted carrynote" data-note="earlier-google-model"><em>This section dates from August 2026 and uses the Google model '
        'of the time. Its Google figures have not been redone on the new model.</em></p>')
# under "Thresholds and calibration" the FloodScan comparison is on the current model, so the note names what it covers
NOTE_THR = ('<p class="muted carrynote" data-note="earlier-google-model"><em>The backtest figure below, and the sub-sections on how far apart '
            'the points cross and on the tuning surface, date from August 2026 and use the Google model of the time. Their Google figures '
            'have not been redone. The FloodScan comparison uses the new model.</em></p>')
t = re.sub(r'\n    <p class="muted carrynote" data-note="earlier-google-model">.*?</p>', "", t)
# the search-dependent sections are rewritten on the current model by index_search_update.py and carry no note
NOTE_CARRY = ('<p class="muted carrynote" data-note="earlier-google-model"><em>The Google figures in this carried-over study are from the '
              'Google model in use until 30 November 2026.</em></p>')
for hid, note in (("thresholds-and-calibration", NOTE_THR), ("how-far-apart-do-the-points-cross", NOTE), ("the-tuning-surface", NOTE),
                  ("seasonal-peaks-model-vs-gauge", NOTE_CARRY), ("forecast-skill-against-each-model-s-own-reanalysis", NOTE_CARRY)):
    m = re.search(rf'<h[234] id="{hid}">.*?</h[234]>', t, re.S)
    assert m, hid
    t = t[:m.end()] + "\n    " + note + t[m.end():]
# sentences left from the earlier model, outside the dated sections
def _fix(pattern, new, done):
    global t
    t, k = re.subn(pattern, new, t, count=1, flags=re.S)
    assert k == 1 or done in t, pattern[:60]


assert 2013 not in env, "2013 is reached again: restore the sentences on Gu 2013"
# the Gu levels sentence under the return-period table (Juba at 1-in-5 since 2026-12-07)
assert (cj["rp"], cs["rp"]) == (5, 6), "the Gu levels sentence states Juba 1-in-5 and Shabelle 1-in-6: rewrite it"
_GU_LEVELS = ("The Gu return periods are those used with the earlier Google model: Juba 1-in-5 and Shabelle 1-in-6. The levels are refitted "
              "on the new model. Both models give four Gu seasons in 1999 to 2023, a return period of 6.5 years.")
_fix(r"The earlier Google model's Juba Gu levels were at 1-in-5\. On the new model they are at 1-in-7, with the Shabelle at 1-in-6\. "
     r"Both give four Gu seasons in 1999 to 2023, a return period of 6\.5 years\.", _GU_LEVELS, _GU_LEVELS)
_fix(r"EM-DAT 50,000 affected; adopted trigger activated on both rivers", "EM-DAT 50,000 affected", "<td>EM-DAT 50,000 affected</td>")
_fix(r"In Gu 2013, when the adopted trigger activated without the gauge benchmark, SWALIM held\s+high risk for four weeks; in Deyr 2013, when it did not activate, for five weeks\.",
     "In Gu 2013 SWALIM held high risk for four weeks, and in Deyr 2013 for five weeks. The adopted trigger does not activate in either season.",
     "The adopted trigger does not activate in either season.")
_fix(r"This rarely matters in practice: flood flows\s+stay high for weeks, and in every past activation the points crossed within 0 to 5\s+days of each other, upstream gauges first \(see \"How far apart do the points cross\?\"\s+below\)\.",
     'This rarely matters in practice: flood flows stay high for weeks (see "How far apart do the points cross?" below).',
     'flood flows stay high for weeks (see "How far apart do the points cross?" below).')
_fix(r"Nothing in the trigger design has been changed: the configuration, the numbers and the figures are exactly as generated\. What has been",
     "When the notes were written, nothing in the trigger design was changed. What was", "When the notes were written, nothing in the trigger design was changed.")
_fix(r"readiness \(leads 8-12 d, same reanalysis levels, RP capped at 1-in-5\)", "readiness (leads 8-12 d, GloFAS levels, RP capped at 1-in-5)",
     "readiness (leads 8-12 d, GloFAS levels, RP capped at 1-in-5)")
_fix(r"against the\s+same reanalysis levels as the action leg, at the window's return period capped at",
     "against GloFAS's own reanalysis levels at those points, at the window's return period capped at", "against GloFAS's own reanalysis levels at those points,")
_fix(r"period capped at 1-in-5, against the same reanalysis levels as the action leg\.", "period capped at 1-in-5, against GloFAS's own reanalysis levels.",
     "period capped at 1-in-5, against GloFAS's own reanalysis levels.")
# an earlier wording of the note on the review box may still be there
t = t.replace(" They were written on the model Google served until 30 November 2026.", "")

# the review notes were written on the same record
RV = "Twelve notes are open on this document."
RV_NOTE = " They were written on the Google model in use until 30 November 2026."
t = t.replace(RV + RV_NOTE, RV)
assert t.count(RV) == 1
t = t.replace(RV, RV + RV_NOTE)

PAGE.write_text(t, encoding="utf-8")
print(f"envelope {n_env} activations in {N} years (1-in-{rp(n_env)}), {len(env)} different years: {yl(env)} | outside {outside} | severe {len(env & severe_all)} of {len(severe_all)}")
print("rivers", {r: yl(v) for r, v in river.items()}, "| shared", shared, "| first", first)
print("readiness covered", n_cov, "of", n_act, "| Gu", gu_cov, "of", gu_act, "| Deyr", de_cov, "of", de_act)
print("Gu 2024: Google record", G24T["juba"][:2], "| Google forecast issue", gi["juba"], "| v4", v4[:3])
