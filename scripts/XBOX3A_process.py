#!/usr/bin/env python
"""XBOX3 Power Line 1 / Stand A - incremental TDMS -> HDF5 processing.

Per-line configuration for notebooks/xbox_proc_testing.ipynb's structure.
All the actual "what's missing, is it locked, append safely" logic lives in
xbox_proc.incremental - see that module's docstring for how it works.

Usage
-----
    python scripts/XBOX3A_process.py                  # bring both up to today
    python scripts/XBOX3A_process.py --dry-run         # preview, write nothing
    python scripts/XBOX3A_process.py --only trend
    python scripts/XBOX3A_process.py --skip-today      # stop at yesterday
    python scripts/XBOX3A_process.py --start 20260929 --end 20261013

Both --start and --end are YYYYMMDD and --end is INCLUSIVE here (unlike
xbox_proc.DateRange, whose own `end` is exclusive).
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

STRUCTURE = dict(
    name="Xbox3_TD26CIEMAT_L1",
    data_dir="//cernbox-drive/winspaces/x/xboxes/Xbox3_TD26CIEMAT_L1",
    xbox=3,
    stand=1,          # stand 1 -> EventDataA, "A" suffixed columns
    P_ref=42.3,       # [MW]
    G_ref=100,        # [MV/m]
    t_fill=57.25e-9,  # [s]
    BDR_ref=1.7e-6,
    PL_ref=180,       # [ns]
)

TREND_KEYS = [
    "Timestamp",
    "Pulse Count",
    "Klystron A Pressure",
    "Hybrid 1 Pressure",
    "Pulse Compressor 1 Pressure",
    "Line 1 Pressure",
    "DUT 1 Pressure",
    "Load 1 Pressure",
    "1PKIA_ampcursor Blue mean ",
    "1PKIB_ampcursor Blue mean ",
    "1PLIA_ampcursor Blue mean ",
    "1PLIB_ampcursor Blue mean ",
    "1PSI_ampcursor grey mean ",
    "Gauge Klystron A Pressure",
    "Gauge PC 1 Pressure",
    "Gauge Line 1 Pressure",
    "Gauge Load 1 Pressure",
    "Gauge Klystron B Pressure",
    "Gauge DUT 1 Pressure",
    "Repetition rate",
]

EVENT_H5 = REPO / "data" / "TD26CIEMAT_L1_event_data.h5"
TREND_H5 = REPO / "data" / "TD26CIEMAT_L1_trend_data.h5"


if __name__ == "__main__":
    from xbox_proc.incremental import run
    sys.exit(run(STRUCTURE, TREND_KEYS, EVENT_H5, TREND_H5, doc=__doc__))
