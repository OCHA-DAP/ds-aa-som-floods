"""Wording pass on the analysis page (2026-12-08): no "caught"/"catch", no first person, no em or
en dashes in the visible text. Idempotent: run after any script that rewrites a block of the page
and before toc_inject.py (heading ids follow the heading text)."""
import re
import sys
from pathlib import Path

PAGE = Path(__file__).resolve().parents[2] / "pages" / "trigger-single-model" / "index.html"
t = PAGE.read_text(encoding="utf-8")

EN = r"(?:&ndash;|&#8211;|–)"
EM = r"(?:&mdash;|&#8212;|—)"

# literal phrases: (old, new). White space in old matches any run of white space.
PAIRS = [
    ("Does the trigger catch the inundation? (FloodScan)", "The trigger against inundation (FloodScan)"),
    ("Does the trigger catch the inundation ahead of time?", "Does the trigger activate before the inundation?"),
    ("and this configuration catches <strong>7 of 7</strong>", "and this configuration reaches <strong>7 of 7</strong>"),
    ("every severe year caught, the 2013 false alarm", "every severe year reached, the 2013 false alarm"),
    ("<th>caught</th>", "<th>hits</th>"),
    ("That is the event the trigger has to catch.", "That is the event the trigger is scored against."),
    ("the share of observed events the model caught.", "the share of observed events matched by a model crossing."),
    ("so the window did not activate, which is the behaviour we want.", "so the window did not activate."),
    ("(Mar–Jun → Gu, Sep–Dec → Deyr)", "(March to June → Gu, September to December → Deyr)"),
]


def flex(old):
    return re.compile(r"\s+".join(re.escape(p) for p in old.split()))


n = 0
for old, new in PAIRS:
    t, k = flex(old).subn(lambda m: new, t)
    n += k

# the title: a pipe, not an em dash
t, k = re.subn(r"(<title>[^<]*?)\s*" + EM + r"\s*([^<]*</title>)", r"\1 | \2", t)
n += k
# ranges between numbers: "1999 to 2023", "8 to 12 days", "0.85 to 0.91"
t, k = re.subn(r"(\d)" + EN + r"(\d)", r"\1 to \2", t)
n += k
# a dash standing alone in a table cell or as a script's empty value
t, k = re.subn(r">\s*(?:" + EN + "|" + EM + r")\s*</td>", ">n/a</td>", t)
n += k
t, k = re.subn(r'"(?:—|–)"', '"n/a"', t)
n += k

PAGE.write_text(t, encoding="utf-8", newline="\n")
print("wording pass: replacements", n)

# what a reader sees: text without tags, scripts and styles
vis = re.sub(r"<(script|style)\b.*?</\1>", " ", t, flags=re.S)
vis = re.sub(r"<[^>]+>", " ", vis)
left = {
    "caught/catch": re.findall(r"\b(?:caught|catch(?:es|ing)?)\b", vis, flags=re.I),
    "we/our": re.findall(r"\b(?:[Ww]e|[Oo]ur)\b", vis),
    "dash": re.findall(EN + "|" + EM, vis),
}
left = {k: len(v) for k, v in left.items() if v}
if left:
    print("STILL ON THE PAGE:", left)
    sys.exit(1)
