#!/usr/bin/env python
"""XBOX3 Power Line 2 / Stand B - incremental TDMS -> HDF5 processing.

Per-line configuration for notebooks/xbox_proc_line2.ipynb's structure.
All the actual "what's missing, is it locked, append safely" logic lives in
xbox_proc.incremental - see that module's docstring for how it works.

Usage
-----
    python scripts/XBOX3B_process.py                  # bring both up to today
    python scripts/XBOX3B_process.py --dry-run         # preview, write nothing
    python scripts/XBOX3B_process.py --only trend
    python scripts/XBOX3B_process.py --skip-today      # stop at yesterday
    python scripts/XBOX3B_process.py --start 20260901 --end 20260915

Both --start and --end are YYYYMMDD and --end is INCLUSIVE here (unlike
xbox_proc.DateRange, whose own `end` is exclusive).
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

STRUCTURE = dict(
    name="Xbox3_TD31N2_L2_run2",
    data_dir="//cernbox-drive/winspaces/x/xboxes/Xbox3_TD31N2_L2_run2",
    xbox=3,
    stand=2,          # stand 2 -> EventDataB, "B" suffixed columns
    P_ref=36.1,       # [MW]
    G_ref=72,         # [MV/m]
    t_fill=55.75e-9,  # [s]
    BDR_ref=1.7e-6,
    PL_ref=180,       # [ns]
)

TREND_KEYS = [
    "Timestamp",
    "Pulse Count 2",
    "Klystron B Pressure",
    "Hybrid 2 Pressure",
    "Pulse Compressor 2 Pressure",
    "Line 2 Pressure",
    "DUT 2 Pressure",
    "Load 2 Pressure",
    "2PKIA_ampcursor Blue mean ",
    "2PKIB_ampcursor Blue mean ",
    "2PLIA_ampcursor Blue mean ",
    "2PLIB_ampcursor Blue mean ",
    "2PSI_ampcursor grey mean ",
    "Gauge Klystron A Pressure",
    "Gauge PC 2 Pressure",
    "Gauge Line 2 Pressure",
    "Gauge Load 2 Pressure",
    "Gauge Klystron B Pressure",
    "Gauge DUT 2 Pressure",
    "Repetition rate",
]

EVENT_H5 = REPO / "data" / "TD31N2_L2_run2_event_data.h5"
TREND_H5 = REPO / "data" / "TD31N2_L2_run2_trend_data.h5"


if __name__ == "__main__":
    from xbox_proc.incremental import run
    sys.exit(run(STRUCTURE, TREND_KEYS, EVENT_H5, TREND_H5, doc=__doc__))
