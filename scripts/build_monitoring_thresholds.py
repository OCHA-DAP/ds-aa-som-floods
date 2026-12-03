"""Freeze the per-station trigger thresholds to src/monitoring/thresholds.json.

Fits every candidate climatology (Google retrospective, GloFAS v4 and v5
reanalyses; GloFAS v4 readiness-band reforecast) at RP 3-6 for the seven
trigger points and both seasons, using the estimator from the trigger
analysis. Re-run after the processed parquets change; the monitoring
pipeline reads only the JSON.

    .venv/bin/python scripts/build_monitoring_thresholds.py

To refit one source and leave every other frozen row untouched:

    .venv/bin/python scripts/build_monitoring_thresholds.py --source google_grrr_2026_11 --note "..."
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.monitoring import thresholds  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source")
    ap.add_argument("--note")
    args = ap.parse_args()
    if args.source:
        n = thresholds.refit_source(args.source, args.note)
        print(f"replaced the {args.source} reanalysis rows in {thresholds.JSON_PATH} ({n} rows)")
        sys.exit(0)
    df = thresholds.build()
    thresholds.save(df)
    print(f"wrote {thresholds.JSON_PATH} ({len(df)} rows)")
    show = df[(df.rp.isin([4, 5])) & (df.season == "deyr") & (df.basis == "reanalysis")]
    print(show.pivot_table(index=["river", "station"], columns=["rp", "source"], values="threshold").round(0).to_string())
