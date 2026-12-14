#!/usr/bin/env python
"""XBOX3 Power Line 2 / Stand B - biweekly "overall" figures.

Regenerates the aggregate plots from notebooks/xbox_proc_line2.ipynb
(sections 3 and 4): vacuum/peak-power vs time, the PSI + cumulative-BD +
BDR + BD-position summary, and the BD_loc histogram. There is no
dark-current section in this notebook, so that figure is skipped for this
line. Single-pulse waveform plots (section 1) are out of scope here.

All the plotting logic lives in xbox_proc.reporting - see that module's
docstring for how it works.

Usage
-----
    python scripts/XBOX3B_plots.py                 # all figures, up to today
    python scripts/XBOX3B_plots.py --only summary
    python scripts/XBOX3B_plots.py --window-days 14
    python scripts/XBOX3B_plots.py --end 20260930
    python scripts/XBOX3B_plots.py --out ../presentations/my_figures
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

CFG = dict(
    title="XBOX3 - Power Line 2",
    tag="L2",
    name="Xbox3_TD31N2_L2_run2",
    data_dir="//cernbox-drive/winspaces/x/xboxes/Xbox3_TD31N2_L2_run2",
    stand=2,
    P_ref=36.1, G_ref=72, t_fill=55.75e-9, BDR_ref=1.7e-6, PL_ref=180,
    event_h5=REPO / "data" / "TD31N2_L2_run2_event_data.h5",
    trend_h5=REPO / "data" / "TD31N2_L2_run2_trend_data.h5",
    run_start=20260609,   # start of this campaign, as used in the notebook
    has_dark_current=False,
    press=["Klystron B Pressure", "Hybrid 2 Pressure", "Pulse Compressor 2 Pressure",
           "Line 2 Pressure", "Load 2 Pressure", "DUT 2 Pressure"],
    press_lbl=["Klystron B", "Hybrid 2", "Pulse Compressor 2", "Line 2", "Load 2", "DUT 2"],
    power=["2PKIA_ampcursor Blue mean ", "2PKIB_ampcursor Blue mean ",
           "2PLIA_ampcursor Blue mean ", "2PLIB_ampcursor Blue mean ",
           "2PSI_ampcursor grey mean "],
    power_lbl=["PKIA", "PKIB", "PLIA", "PLIB", "PSI"],
    psi="2PSI_ampcursor grey mean ",
    doc=__doc__,
)


if __name__ == "__main__":
    from xbox_proc.reporting import run
    sys.exit(run(CFG))
