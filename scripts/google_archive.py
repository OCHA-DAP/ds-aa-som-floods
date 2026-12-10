"""Google's forecast archive (reforecast_google_grrr_2026_11), read as its live feed serves it.

In the archive, lead k of issue I describes day I + k - 1: lead 0 equals the reanalysis of the day
before the issue. The processed table labels that row valid_time = I + k. as_live() relabels the rows
so that leadtime_days is the number of days after the day of issue and valid_time is that day, and
keeps the days the live feed serves ahead of the issue: 1 to 5 (src/monitoring reads the same days).
"""
import pandas as pd

GOOGLE_ARCHIVE = "google_grrr_2026_11"
LIVE_DAYS_AHEAD = (1, 5)


def as_live(rf):
    rf = rf.copy()
    rf["issued_time"] = pd.to_datetime(rf["issued_time"])
    rf["leadtime_days"] = rf["leadtime_days"] - 1
    rf["valid_time"] = rf["issued_time"] + pd.to_timedelta(rf["leadtime_days"], unit="D")
    return rf[rf["leadtime_days"].between(*LIVE_DAYS_AHEAD)].reset_index(drop=True)
