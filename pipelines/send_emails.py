"""Step 3 of the daily run: send the day's email through Listmonk.

Cadence: while at least one window is open, an informational email every
Monday and an immediate email the day a readiness or activation trigger is
reached. Activation is announced once per river and season (since 2026-12-14;
before that only the first river to reach it was announced): a second river
reaching its activation trigger later in the season gets its own email, which
also states when the first was reached. Readiness is announced once per
season, whichever river reaches it first, and not at all once an activation
has been announced for either river; on the day itself, an activation email
for one river and the readiness email for the other can both go out. When no
window is open nothing is sent. Campaigns render inside the Listmonk
instance's base_campaign template (branding, footer, unsubscribe); the Jinja
templates here are the content fragment, and the chart is hosted in the
Listmonk media library.

Flags (src/monitoring/flags.py): TEST_EMAIL routes the readiness and
activation emails to list 103 (Pauline only) and tags the campaign name [test] (the
template's red banner); without it they go to the live consolidated list
(Listmonk list 127, decision 2026-09-28). The Monday informational email always goes to
Listmonk list 103 ("Pauline"), whatever the flag (decision 2026-09-21: that
list holds only the framework owner). DRY_RUN renders but does not upload or send;
SIMULATE_TRIGGER forces an action activation on the first open window (or
Deyr Shabelle) and tags [SIM]. A simulation to a real list additionally needs
ALLOW_REAL_SIMULATION=true, and the live list (config.LIVE_LIST_IDS) never
receives a test or simulated campaign at all.
"""

import sys
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

import pandas as pd  # noqa: E402
from jinja2 import Environment, FileSystemLoader  # noqa: E402
from ocha_relay.listmonk import ListmonkClient  # noqa: E402

from src.monitoring import config as cfg  # noqa: E402
from src.monitoring import etl, evaluate, plot  # noqa: E402
from src.monitoring.flags import env_flag, mode  # noqa: E402

TEMPLATES = ROOT / "src" / "monitoring" / "email" / "templates"
DESIGN_URL = cfg.PAGES_URL + "trigger-single-model/summary.html"
DASHBOARD_URL = cfg.PAGES_URL + "monitoring/"
SOURCE_URL = {"glofas": "https://global-flood.emergency.copernicus.eu/", "google": "https://sites.research.google/floods/"}


def resolve_list_id(client, list_type):
    spec = cfg.LISTMONK_LISTS[list_type]
    if "id" in spec:                      # a list given by id (no project tag on it)
        return spec["id"]
    tag = spec["tag"]
    for lst in client.fetch_all_lists(tag=cfg.LISTMONK_PROJECT_TAG):
        if tag in lst.get("tags", []):
            return lst["id"]
    raise RuntimeError(f"No Listmonk list tagged {tag!r}; run pipelines/setup_som_listmonk_lists.py")


def simulate(result):
    key = result["open_windows"][0] if result["open_windows"] else "shabelle_deyr"
    w = result["windows"][key]
    w["open"] = True
    leg = w["action"]
    leg["activated"], leg["max_votes"] = True, leg["n_req"]
    leg["max_votes_date"] = leg["max_votes_date"] or result["monitoring_date"]
    # the simulated stations get a peak, ratio and date that agree with each other:
    # the real peak is below the threshold, so it cannot be shown next to "exceeds"
    for st in list(leg["stations"])[: leg["n_req"]]:
        v = leg["stations"][st]
        v.update({"exceeds": True, "max_value": v["threshold"] * 1.2,
                  "max_date": leg["max_votes_date"],
                  "pct_of_threshold": 120.0, "reporting": True})
    result.update({"open_windows": sorted(set(result["open_windows"]) | {key}),
                   "action": True, "action_windows": [key], "status": "ACTIVATION TRIGGER REACHED"})
    return result


def _long_date(x):
    """2026-09-17 -> 17 September 2026 (no platform-specific %-d)."""
    if not x:
        return None
    d = pd.Timestamp(str(x)[:10])
    return f"{d.day} {d:%B %Y}"


def _days_from(valid, issue):
    """'8 days' / '1 day' between a forecast issue and the day it describes."""
    if not valid or not issue:
        return None
    n = (pd.Timestamp(str(valid)[:10]) - pd.Timestamp(str(issue)[:10])).days
    return f"{n} day" + ("" if n == 1 else "s")


def announcements(result, notified, status_loader=None):
    """What is new today.

    action: the windows whose activation is reached and whose river has not had it announced this
    season. readiness: the windows whose readiness is reached, if neither readiness nor an
    activation (on either river) has been announced this season, leaving out a river whose
    activation is reached today: the activation email supersedes it.

    Returns {"action": [window keys], "readiness": [window keys]} and, for the email text,
    "announced": {"action": {river: day}, "readiness": day or None} as recorded before today."""
    done = etl.announced_rivers(notified, "action", status_loader)
    river = lambda k: result["windows"][k]["river"]  # noqa: E731
    action_today = {river(k) for k in result["action_windows"]}
    return {
        "action": [k for k in result["action_windows"] if river(k) not in done],
        "readiness": [] if (notified.get("readiness") or notified.get("action") or done) else
                     [k for k in result["readiness_windows"] if river(k) not in action_today],
        "announced": {"action": done, "readiness": notified.get("readiness")},
    }


def names_rivers(result, new, leg):
    """Whether a trigger email names its river in the opening sentence and the subject: when the
    other river's activation has been announced this season, or (readiness) is reached today.
    A season's first announcement keeps the wording it has always had."""
    mine = {result["windows"][k]["river"] for k in new[leg]}
    others = set(new["announced"]["action"])
    if leg == "readiness":
        others |= {result["windows"][k]["river"] for k in result["action_windows"]}
    return bool(others - mine)


def render(result, template_name, chart_url, new=None):
    """`new` (announcements()) names the windows a trigger email is about and what was announced
    before; without it the email is about every window reached today, as on a season's first."""
    new = new or {"action": result["action_windows"], "readiness": result["readiness_windows"],
                  "announced": {"action": {}, "readiness": None}}
    announced = new["announced"]
    # rivers whose activation has been reached this season, with the day: announced earlier, or today
    action_reached = dict(announced["action"])
    for k in result["action_windows"]:
        action_reached.setdefault(result["windows"][k]["river"], result["monitoring_date"])
    env = Environment(loader=FileSystemLoader(TEMPLATES))
    env.filters["longdate"] = _long_date
    env.filters["daysfrom"] = _days_from
    open_sources = []                      # the action source of each open window, then GloFAS (readiness)
    for k in result["open_windows"]:
        src = result["windows"][k]["action"]["source"]
        if src not in open_sources:
            open_sources.append(src)
    if "glofas" not in open_sources:
        open_sources.append("glofas")
    ctx = dict(
        pub_date=result["monitoring_date"], trigger_status=result["status"], chart_url=chart_url,
        glofas_issue=result.get("glofas_issue"),
        season_title={k: cfg.SEASON_TITLE[v["season"]].split(" (")[0] for k, v in result["windows"].items()},
        google_issue=(result.get("google_issue") or "")[:10] if any(result["windows"][k]["action"]["source"] == "google" for k in result["open_windows"]) else None,
        windows=result["windows"], open_windows=result["open_windows"],
        open_titles=[result["windows"][k]["title"] for k in result["open_windows"]],
        action_windows=result["action_windows"],
        action_titles=[result["windows"][k]["title"] for k in result["action_windows"]],
        readiness_windows=result["readiness_windows"],
        readiness_titles=[result["windows"][k]["title"] for k in result["readiness_windows"]],
        # the windows this email announces, and what was announced earlier in the season
        new_action_windows=new["action"], new_readiness_windows=new["readiness"],
        earlier_action=announced["action"],
        action_reached=action_reached,
        name_rivers=names_rivers(result, new, template_name) if template_name in etl.NOTIFIED_LEGS else False,
        source_title=cfg.SOURCE_TITLE, river_title=cfg.RIVER_TITLE, station_title=cfg.STATION_TITLE,
        open_sources=open_sources, source_url=SOURCE_URL,
        no_data_titles=[result["windows"][k]["title"] for k in result.get("no_data_windows", [])],
        no_data_lead=missing_lead(result) if result.get("no_data_windows") else None,
        no_data_sources=sorted({cfg.SOURCE_TITLE[result["windows"][k]["action"]["source"]] for k in result.get("no_data_windows", [])}),
        evaluated_titles=[result["windows"][k]["title"] for k in result["open_windows"]
                          if k not in result.get("no_data_windows", []) and result["windows"][k]["river"] not in action_reached],
        activation_pending=[cfg.RIVER_TITLE[result["windows"][k]["river"]] for k in result["open_windows"]
                            if result["windows"][k]["river"] not in action_reached],
        open_season=" and ".join(sorted({result["windows"][k]["season"].capitalize() for k in result["open_windows"]})) or "no season",
        contact_name=cfg.CONTACT_NAME, contact_email=cfg.CONTACT_EMAIL,
        dashboard_url=DASHBOARD_URL, repo_url=cfg.REPO_URL, design_url=DESIGN_URL,
    )
    return env.get_template(f"{template_name}.html").render(**ctx)


def missing_lead(result):
    """"No data" when none of the windows' stations has data, otherwise "Missing station data"."""
    none = all(result["windows"][k]["n_with_data"] == 0 for k in result["no_data_windows"])
    return "No data" if none else "Missing station data"


def render_nodata(result):
    """The owner's notice for a day an open window's activation source reported too few stations."""
    env = Environment(loader=FileSystemLoader(TEMPLATES))
    env.filters["longdate"] = _long_date
    rows = []
    for k in result["no_data_windows"]:
        w, a = result["windows"][k], result["windows"][k]["action"]
        rows.append({"title": w["title"], "source": cfg.SOURCE_TITLE[a["source"]], "n_with_data": w["n_with_data"],
                     "n_of": a["n_of"], "n_req": a["n_req"], "votes": a["max_votes"], "reason": w["no_data_reason"],
                     "missing": [cfg.STATION_TITLE[s] for s in a["missing_stations"]] if w["n_with_data"] else []})
    sources = " and ".join(sorted({r["source"] for r in rows}))
    lead = missing_lead(result)
    return env.get_template("nodata.html").render(
        pub_date=result["monitoring_date"], rows=rows, sources=sources, lead=lead,
        titles=" and ".join(r["title"] for r in rows), dashboard_url=DASHBOARD_URL,
        kept=result["status"] == "NO DATA"), f"{lead} from {sources}"


def send_nodata(result, flags, monitoring_date):
    """No data is not "trigger not reached": tell the framework owner (the test list holds only
    the owner) and send nothing that reports a reading for those windows."""
    body, what = render_nodata(result)
    tags = ("[TEST] " if flags["TEST_EMAIL"] else "") + ("[SIM] " if flags["SIMULATE_TRIGGER"] else "")
    subject = f"{tags}{cfg.EMAIL_SUBJECT_PREFIX} - {what} | {_long_date(datetime.now(timezone.utc).date())}"
    if flags["DRY_RUN"]:
        out = Path("temp"); out.mkdir(exist_ok=True)
        (out / f"email_nodata_{monitoring_date}.html").write_text(body, encoding="utf-8")
        print(f"DRY_RUN: no-data notice rendered to temp/, subject {subject!r}; not sent")
        return
    client = ListmonkClient.from_env()
    list_id = resolve_list_id(client, "test")
    if list_id in cfg.LIVE_LIST_IDS:
        raise SystemExit(f"Refusing to send the no-data notice to live list {list_id}")
    name = f"{cfg.LISTMONK_PROJECT_TAG} nodata {monitoring_date} {datetime.now(timezone.utc):%Y%m%dT%H%M}"
    campaign_id = client.create_campaign(name=name, subject=subject, body=body, list_ids=[list_id])
    client.send_campaign(campaign_id, skip_confirmation=True)
    print(f"sent no-data notice, campaign {campaign_id} ({name}), to list {list_id}")


def main():
    flags = mode()
    monitoring_date = etl.monitoring_date_from_env()
    df = etl.load_day(monitoring_date)
    result = evaluate.evaluate(df, monitoring_date)
    if flags["SIMULATE_TRIGGER"]:
        if not flags["TEST_EMAIL"] and not flags["DRY_RUN"] and not env_flag("ALLOW_REAL_SIMULATION", False):
            raise SystemExit("Refusing to send a simulated activation to a real list without ALLOW_REAL_SIMULATION=true")
        result = simulate(result)
    print(f"{monitoring_date}: {result['status']}; open {result['open_windows']}")

    if not result["open_windows"]:
        print("no window open: no email")
        return
    notice_error = None
    if result["no_data_windows"]:
        try:
            send_nodata(result, flags, monitoring_date)
        except Exception as exc:  # reported at the end: a trigger email below must still go out
            notice_error = exc
            print(f"WARNING: the no-data notice failed ({type(exc).__name__})")
        if not (result["action"] or result["readiness"]):
            if notice_error:
                raise notice_error
            print(f"no data for {result['no_data_windows']}: owner notified, no other email today")
            return
    send_regular(flags, monitoring_date, result)
    if notice_error:
        raise notice_error


HEADLINE = {"action": "Activation trigger reached", "readiness": "Readiness trigger reached"}


def _on_rivers(result, keys):
    return " and ".join(f"the {cfg.RIVER_TITLE[result['windows'][k]['river']]}" for k in keys)


def send_regular(flags, monitoring_date, result):
    """The activation, readiness and Monday informational emails."""
    is_monday = monitoring_date.weekday() == 0

    # activation is announced once per river and season, readiness once per season
    # (etl.notified_blob). No readiness email goes out once an activation has been announced for
    # either river, nor for a river whose activation is reached today. A day can carry an
    # activation email for one river and the readiness email for the other.
    season = result["windows"][result["open_windows"][0]]["season"]
    year = etl.season_year(monitoring_date, season)
    notified = etl.load_notified(season, year)
    new = announcements(result, notified)
    emails = [(leg, "trigger", leg) for leg in etl.NOTIFIED_LEGS if new[leg]]
    if not emails and is_monday:
        emails = [("informational", "info", None)]
    if not emails:
        for k in result["action_windows"]:
            river = result["windows"][k]["river"]
            print(f"activation on the {cfg.RIVER_TITLE[river]} already announced this {season} season "
                  f"on {new['announced']['action'][river]}: no email today")
        if result["readiness"] and new["announced"]["readiness"]:
            print(f"readiness already announced this {season} season on {new['announced']['readiness']}: no email today")
        elif result["readiness"]:
            print(f"activation already announced this {season} season: no readiness email")
        print("no new trigger and not Monday: no email today")
        return

    tags = ("[TEST] " if flags["TEST_EMAIL"] else "") + ("[SIM] " if flags["SIMULATE_TRIGGER"] else "")
    today = _long_date(datetime.now(timezone.utc).date())
    client = chart_url = None
    errors = []
    for template, email_type, leg in emails:
        try:
            client, chart_url = _send_one(flags, monitoring_date, result, new, season, year, tags, today,
                                          template, email_type, leg, client, chart_url)
        except Exception as exc:  # the day's other email must still go out; raised below
            errors.append(exc)
            print(f"ERROR: the {template} email failed ({type(exc).__name__})")
    if errors:
        raise errors[0]


def _send_one(flags, monitoring_date, result, new, season, year, tags, today, template, email_type, leg, client, chart_url):
    # a river that follows the other in the same season is named in the subject
    headline = (HEADLINE[leg] + (f" on {_on_rivers(result, new[leg])}" if names_rivers(result, new, leg) else "")) if leg \
        else result["status"].capitalize()
    # the subject carries the day the email goes out; the forecast issue date is in the body
    subject = f"{tags}{cfg.EMAIL_SUBJECT_PREFIX} - {headline} | {today}"
    name = (f"{cfg.LISTMONK_PROJECT_TAG} {template} {monitoring_date} "
            f"{datetime.now(timezone.utc):%Y%m%dT%H%M}"
            + (" [test]" if flags["TEST_EMAIL"] else "") + (" [sim]" if flags["SIMULATE_TRIGGER"] else ""))

    if flags["DRY_RUN"]:
        body = render(result, template, chart_url="chart.png", new=new)
        out = Path("temp"); out.mkdir(exist_ok=True)
        (out / f"email_{template}_{monitoring_date}.html").write_text(body, encoding="utf-8")
        print(f"DRY_RUN: {template} email rendered to temp/, subject {subject!r}; not sent")
        return client, chart_url

    if client is None:
        client = ListmonkClient.from_env()
        chart = plot.load_chart(monitoring_date)
        if chart is None:
            raise RuntimeError("chart not in blob; run save_plots.py first")
        chart_url = client.upload_media(chart, f"som_flood_monitoring_{monitoring_date}.png")
    body = render(result, template, chart_url, new=new)
    # the informational email goes to its own list in every mode (decision 2026-09-21);
    # the trigger emails follow TEST_EMAIL
    list_type = "info" if template == "informational" else ("test" if flags["TEST_EMAIL"] else email_type)
    list_id = resolve_list_id(client, list_type)
    if list_id in cfg.LIVE_LIST_IDS and (flags["TEST_EMAIL"] or flags["SIMULATE_TRIGGER"]):
        raise SystemExit(f"Refusing to send a test or simulated campaign to live list {list_id}")
    campaign_id = client.create_campaign(name=name, subject=subject, body=body, list_ids=[list_id])
    client.send_campaign(campaign_id, skip_confirmation=True)
    print(f"sent campaign {campaign_id} ({name}) to list {list_id}")
    if leg and not flags["TEST_EMAIL"] and not flags["SIMULATE_TRIGGER"]:
        rivers = [result["windows"][k]["river"] for k in new[leg]] if leg == "action" else []
        etl.record_notified(season, year, leg, monitoring_date, rivers)
        print(f"recorded {leg} as announced" + (f" for {', '.join(rivers)}" if rivers else "") + f", {season} {year} season")
    return client, chart_url


if __name__ == "__main__":
    main()
