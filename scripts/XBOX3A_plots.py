#!/usr/bin/env python
"""XBOX3 Power Line 1 / Stand A - biweekly "overall" figures.

Regenerates the aggregate plots from notebooks/xbox_proc_testing.ipynb
(sections 3 and 4): vacuum/peak-power vs time, the PSI + cumulative-BD +
BDR + BD-position summary, the BD_loc histogram, and the dark-current vs
power plot. Single-pulse waveform plots (section 1) are out of scope here.

All the plotting logic lives in xbox_proc.reporting - see that module's
docstring for how it works.

Usage
-----
    python scripts/XBOX3A_plots.py                 # all figures, up to today
    python scripts/XBOX3A_plots.py --only summary
    python scripts/XBOX3A_plots.py --window-days 14
    python scripts/XBOX3A_plots.py --end 20261013
    python scripts/XBOX3A_plots.py --out ../presentations/my_figures
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

CFG = dict(
    title="XBOX3 - Power Line 1",
    tag="L1",
    name="Xbox3_TD26CIEMAT_L1",
    data_dir="//cernbox-drive/winspaces/x/xboxes/Xbox3_TD26CIEMAT_L1",
    stand=1,
    P_ref=42.3, G_ref=100, t_fill=57.25e-9, BDR_ref=1.7e-6, PL_ref=180,
    event_h5=REPO / "data" / "TD26CIEMAT_L1_event_data.h5",
    trend_h5=REPO / "data" / "TD26CIEMAT_L1_trend_data.h5",
    run_start=20260601,   # start of this campaign, as used in the notebook
    has_dark_current=True,
    press=["Klystron A Pressure", "Hybrid 1 Pressure", "Pulse Compressor 1 Pressure",
           "Line 1 Pressure", "Load 1 Pressure", "DUT 1 Pressure"],
    press_lbl=["Klystron A", "Hybrid 1", "Pulse Compressor 1", "Line 1", "Load 1", "DUT 1"],
    power=["1PKIA_ampcursor Blue mean ", "1PKIB_ampcursor Blue mean ",
           "1PLIA_ampcursor Blue mean ", "1PLIB_ampcursor Blue mean ",
           "1PSI_ampcursor grey mean "],
    power_lbl=["PKIA", "PKIB", "PLIA", "PLIB", "PSI"],
    psi="1PSI_ampcursor grey mean ",
    doc=__doc__,
)


if __name__ == "__main__":
    from xbox_proc.reporting import run
    sys.exit(run(CFG))
