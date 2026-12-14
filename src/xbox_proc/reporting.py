"""Generic "overall" (non single-pulse) figure generation for the biweekly
XBOX update.

Shared by the per-line entry point scripts (scripts/XBOX3A_plots.py,
scripts/XBOX3B_plots.py, ...). Each of those only defines the line's
Structure() configuration, trace lists and h5 paths; the actual plotting
mirrors sections 3 and 4 of notebooks/xbox_proc_testing.ipynb /
xbox_proc_line2.ipynb:

    3. Vacuum spikes - Intensity correlation (pressure + peak power vs time)
    4. Summary plot (PSI + cumulative BDs, BDR, BD position density)
       + BD_loc distribution histogram
       + Dark current vs power (Line 1 / Stand A only - not in the Line 2
         notebook)

Single-pulse waveform plots (notebook section 1) are intentionally out of
scope here - see a separate script for those.

The trend store is read with HDFStore.select (optionally chunked), so the
~20M-row Line 1 trend store never has to be fully materialised.
"""

from __future__ import annotations

import argparse
import os
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib import colors as mcolors
from matplotlib.ticker import FuncFormatter


def log(msg: str = "") -> None:
    print("%s  %s" % (datetime.now().strftime("%H:%M:%S"), msg), flush=True)


# ----------------------------------------------------------------------------
# HDF5 helpers
# ----------------------------------------------------------------------------

def sel_trend(path: Path, cols: list, t0, t1, key: str = "trend_data",
             resample: str | None = None, chunksize: int = 500_000) -> pd.DataFrame:
    """Select only the needed columns/rows from the trend store.

    "Timestamp" is always included even if not asked for: HDFStore.select
    only returns exactly the requested columns, and every caller here plots
    against it.

    Always read chunk-wise (never a single un-chunked `select`): PyTables'
    `where`-filtered read materialises a full-row buffer for every matching
    row internally regardless of how few columns were requested, so an
    un-chunked select over a large time range can blow up memory even when
    asking for a single column. Pass `resample` (e.g. "1min") to also keep
    only the per-bin max of each chunk - needed for ranges spanning the
    full, multi-million-row run.
    """
    import gc

    with pd.HDFStore(path, mode="r") as st:
        have = list(st.select(key, start=0, stop=1).columns)
        use = ["Timestamp"] + [c for c in cols if c in have and c != "Timestamp"]
        parts = []
        for chunk in st.select(key, columns=use,
                               where="Timestamp >= '%s' and Timestamp < '%s'" % (t0, t1),
                               chunksize=chunksize):
            if chunk.empty:
                continue
            if resample:
                chunk = (chunk.set_index("Timestamp")
                        .resample(resample).max().dropna(how="all").reset_index())
            parts.append(chunk)
            del chunk
            gc.collect()

    if not parts:
        return pd.DataFrame(columns=use)
    return pd.concat(parts, ignore_index=True)


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------

def fig_vacuum_power(cfg: dict, t0, t1, suffix: str, out_dir: Path,
                     resample: str | None = None, chunksize: int = 500_000):
    """Pressures (log) + peak powers over a time range, read chunk-wise
    straight out of the HDF5 store.

    `resample`, if given (e.g. "1min"), takes the max of each column per
    time bin instead of plotting every row. Spikes survive (max, not mean),
    but memory use stops scaling with the size of the time range - needed
    for the full-run plot on a 20M-row store on a RAM-constrained machine.
    Without it, every row in the range is plotted (fine for the ~2-week
    reporting window, which is the figure that matters most).
    """
    import gc

    cols = cfg["press"] + cfg["power"]

    plt.rcParams.update({"font.size": 12, "axes.titlesize": 12,
                         "legend.fontsize": 10, "lines.linewidth": 1})
    fig, ax = plt.subplots(2, 1, figsize=(8, 5), sharex=True, dpi=300)

    n_rows, psi_max, first = 0, -np.inf, True
    parts = []
    with pd.HDFStore(cfg["trend_h5"], mode="r") as st:
        have = list(st.select("trend_data", start=0, stop=1).columns)
        use = ["Timestamp"] + [x for x in cols if x in have and x != "Timestamp"]
        numeric_cols = [c for c in use if c != "Timestamp"]

        for chunk in st.select("trend_data", columns=use,
                               where="Timestamp >= '%s' and Timestamp < '%s'" % (t0, t1),
                               chunksize=chunksize):
            if chunk.empty:
                continue
            n_rows += len(chunk)
            if cfg["psi"] in chunk:
                m = np.nanmax(chunk[cfg["psi"]].to_numpy()) if len(chunk) else np.nan
                if np.isfinite(m):
                    psi_max = max(psi_max, m)

            if resample:
                small = (chunk.set_index("Timestamp")[numeric_cols]
                        .resample(resample).max().dropna(how="all").reset_index())
                parts.append(small)
            else:
                for i, k in enumerate(cfg["press"]):
                    if k in chunk:
                        ax[0].scatter(chunk["Timestamp"], chunk[k],
                                      label=cfg["press_lbl"][i] if first else None,
                                      s=0.0001, alpha=0.55, color="C%d" % i)
                for i, k in enumerate(cfg["power"]):
                    if k in chunk:
                        ax[1].scatter(chunk["Timestamp"], chunk[k] / 1e6,
                                      label=cfg["power_lbl"][i] if first else None,
                                      s=0.0001, alpha=0.5, color="C%d" % i)
                first = False
            del chunk
            gc.collect()

    log("  vacuum/power [%s]: %d trend rows in [%s, %s)%s"
        % (suffix, n_rows, t0, t1, "  (resampled %s)" % resample if resample else ""))
    if n_rows == 0:
        log("  !! no trend rows in range, skipping")
        plt.close(fig)
        return

    if resample:
        small_df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=use)
        del parts
        gc.collect()
        log("  resampled to %d points for plotting" % len(small_df))
        for i, k in enumerate(cfg["press"]):
            if k in small_df:
                ax[0].scatter(small_df["Timestamp"], small_df[k],
                              label=cfg["press_lbl"][i], s=2, alpha=0.6, color="C%d" % i)
        for i, k in enumerate(cfg["power"]):
            if k in small_df:
                ax[1].scatter(small_df["Timestamp"], small_df[k] / 1e6,
                              label=cfg["power_lbl"][i], s=2, alpha=0.6, color="C%d" % i)

    ax[0].set_yscale("log")
    ax[0].axhline(y=1e-5, color="r", linestyle="--")
    ax[1].set_ylim(-0.2, 40)

    markerscale = 3 if resample else 300   # points are already visible-sized
                                           # once resampled (s=2 vs s=0.0001)
    for axs in ax:
        axs.set_xlim(pd.Timestamp(t0), pd.Timestamp(t1))
        axs.grid(True, which="both", linestyle="--", alpha=0.5)
        axs.legend(loc="center left", bbox_to_anchor=(1.02, 0.5),
                   borderaxespad=0.0, markerscale=markerscale)

    ax[-1].xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
    plt.setp(ax[-1].get_xticklabels(), rotation=90)
    ax[0].set_ylabel("Pressure [mbar]")
    ax[1].set_ylabel("Peak Power [MW]")
    ax[1].set_yticks([0, 10, 20, 30])
    ax[1].set_xlabel("Time [mm/dd]")
    ax[0].set_title("%s - Vacuum/Peak Power   %s to %s"
                    % (cfg["title"], pd.Timestamp(t0).date(), pd.Timestamp(t1).date()))
    fig.subplots_adjust(right=0.6, bottom=0.3)
    p = out_dir / ("%s_vacuum_power_%s.png" % (cfg["tag"], suffix))
    fig.savefig(p, bbox_inches="tight", dpi=150)
    plt.close(fig)
    log("  saved %s" % p.name)
    if np.isfinite(psi_max):
        log("     max PSI in range = %.2f MW" % (psi_max / 1e6))


def fig_summary(cfg: dict, df_event: pd.DataFrame, t0, t1, out_dir: Path,
                kde_grid=(3000, 500)):
    """PSI + cumulative BDs, BDR, BD position density, over `t0`..`t1`
    (the full run, as in the notebooks)."""
    st_, en_ = pd.Timestamp(t0), pd.Timestamp(t1)
    sfx = "A" if cfg["stand"] == 1 else "B"

    tr = sel_trend(cfg["trend_h5"], [cfg["psi"]], t0, t1, resample="1min")
    ev = df_event.query("timestamp >= @st_ and timestamp < @en_")
    log("  summary: %d trend rows, %d event rows" % (len(tr), len(ev)))
    if ev.empty:
        log("  !! no event rows, skipping")
        return

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 10,
                         "legend.fontsize": 8, "lines.linewidth": 1})
    fig, ax = plt.subplots(3, 1, figsize=(6, 6), dpi=150)

    # --- panel 0: PSI mean + cumulative BDs ---------------------------------
    ax[0].plot(tr["Timestamp"], tr[cfg["psi"]] / 1e6, "o", label="PSI%s, mean" % sfx,
              color="tab:blue", markersize=0.005)
    ax[0].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax[0].xaxis.set_major_locator(mdates.AutoDateLocator())
    ax[0].tick_params(axis="x", rotation=45)
    ax[0].set_ylim([-0.2, 35])
    ax[0].set_ylabel("PSI%s [MW]" % sfx)
    ax[0].legend(markerscale=200, loc="upper left")

    ax2 = ax[0].twinx()
    ax2.plot(ev["timestamp"],
             ev["cum_BD_DUT_withDC_%s" % sfx] + ev["cum_BD_DUT_withoutDC_%s" % sfx],
             "orange", lw=2, label="DUT")
    ax2.plot(ev["timestamp"], ev["cum_BD_HyPC_%s" % sfx], "purple", lw=2, label="HyPC")
    ax2.plot(ev["timestamp"], ev["cum_BD_Load_%s" % sfx], "g", lw=2, label="Load")
    ax2.set_ylabel("Cum. BDs")   # auto-scaled: the notebooks hardcode
                                 # ylim=[0,10000], which would silently clip
                                 # once the run total passes that
    ax2.legend(loc="lower right", fontsize=7)

    # --- panel 1: BDR --------------------------------------------------------
    ax[1].plot(ev["pulse_count"] / 1e6, ev["BDR_DUT_%s" % sfx], color="orange", marker=",")
    ax[1].plot(ev["pulse_count"] / 1e6, ev["BDR_HyPC_%s" % sfx], color="purple", marker=",")
    ax[1].plot(ev["pulse_count"] / 1e6, ev["BDR_Load_%s" % sfx], "g")
    ax[1].set_yscale("log")
    ax[1].set_ylim([1e-7, 5e-3])
    ax[1].set_ylabel("BDR [ns]")   # label kept as in the previous decks
    ax[1].set_xlabel("Pulse Count [x10^6]")
    ax[1].legend(["BDR DUT_%s" % sfx, "BDR HyPC", "BDR Load"],
                loc="center left", bbox_to_anchor=(1, 0.5))

    # --- panel 2: BD position density ----------------------------------------
    import xbox_proc
    s = xbox_proc.Structure(name=cfg["name"], data_dir=cfg["data_dir"], xbox=3,
        stand=cfg["stand"], P_ref=cfg["P_ref"], G_ref=cfg["G_ref"], t_fill=cfg["t_fill"],
        BDR_ref=cfg["BDR_ref"], PL_ref=cfg["PL_ref"])
    bd = df_event.query("log_type==2").dropna(subset=["pulse_count", "BD_time"])
    bd = bd[np.isfinite(bd["BD_time"])]
    log("  KDE on %d log_type==2 events, grid=%s" % (len(bd), kde_grid))
    if len(bd) > 10:
        s.df = bd
        t0k = time.time()
        xi, yi, zi, _ = s.gaussian_kde_calc(kernel_factor=20.,
                                            xbin=kde_grid[0], ybin=kde_grid[1],
                                            y_min=0, y_max=6e-8 * 1e9)
        log("  KDE took %.0fs" % (time.time() - t0k))
        ax[2].pcolormesh(xi / 1e6, yi, zi, cmap="Blues",
                         norm=mcolors.PowerNorm(0.5), alpha=1, shading="auto")
        ax[2].contour(xi / 1e6, yi, zi, cmap="gray", alpha=0.2, linewidths=0.5)
        ax[2].set_xlim(ev["pulse_count"].iloc[0] / 1e6, ev["pulse_count"].iloc[-1] / 1e6)
    else:
        ax[2].text(0.5, 0.5, "too few breakdowns for KDE", ha="center",
                  transform=ax[2].transAxes)
    ax[2].set_ylabel("BDpos [ns]")
    ax[2].set_xlabel(r"# pulses [$\times 10^6$]")

    for axs in ax:
        axs.grid(True, which="both", linestyle="--", alpha=0.5)
    fig.suptitle("%s - Summary   %s to %s"
                % (cfg["title"], st_.date(), en_.date()), fontsize=11)
    plt.tight_layout()
    p = out_dir / ("%s_summary.png" % cfg["tag"])
    fig.savefig(p, bbox_inches="tight", dpi=150)
    plt.close(fig)
    log("  saved %s" % p.name)

    for lbl, col in (("Load", "cum_BD_Load_%s" % sfx),
                     ("DUT w. BDC", "cum_BD_DUT_withDC_%s" % sfx),
                     ("DUT wo. BDC", "cum_BD_DUT_withoutDC_%s" % sfx),
                     ("HyPC", "cum_BD_HyPC_%s" % sfx)):
        log("     cum %-12s = %d  (run total %d)"
            % (lbl, int(ev[col].iloc[-1] - ev[col].iloc[0]), int(ev[col].iloc[-1])))


def fig_bdloc(cfg: dict, df_event: pd.DataFrame, t0, t1, out_dir: Path):
    """BD_loc distribution histogram, over `t0`..`t1` (the full run, as
    coded in the notebooks)."""
    st_, en_ = pd.Timestamp(t0), pd.Timestamp(t1)
    d = df_event.query("BD_loc > 0 and timestamp >= @st_ and timestamp < @en_")["BD_loc"]
    log("  bd_loc: %d events in [%s, %s)" % (len(d), t0, t1))
    if d.empty:
        log("  !! no BD_loc>0 events in range, skipping")
        return

    fig, ax = plt.subplots(figsize=(6, 4))
    bins = np.arange(-0.5, 15.5, 1)
    counts, _, _ = ax.hist(d, bins=bins, edgecolor="black", linewidth=0.8, alpha=0.85)
    ax.set_xticks(range(15))
    ax.set_xticklabels([format(i, "04b") for i in range(15)], fontsize=9)
    ax.set_xlabel("BD_loc (4-bit binary)", fontsize=11)
    ax.set_ylabel("Count", fontsize=11)
    ax.set_title("%s - BD_loc Distribution\n%s to %s"
                % (cfg["title"], st_.date(), en_.date()), fontsize=12)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.setp(ax.get_xticklabels(), rotation=45)
    for i, n in enumerate(counts):
        if n > 0:
            ax.text(i, n, int(n), ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    p = out_dir / ("%s_bdloc_hist.png" % cfg["tag"])
    fig.savefig(p, dpi=150)
    plt.close(fig)
    log("  saved %s" % p.name)
    for i, n in enumerate(counts):
        if n > 0:
            log("     %s : %d" % (format(i, "04b"), int(n)))


def fig_darkcurrent(cfg: dict, df_event: pd.DataFrame, out_dir: Path):
    """DC up/down and peak power vs pulses, for 50+-10 ns pulses. Only
    meaningful for lines that log DC_up/down_peak - Line 1 / Stand A only
    at the time of writing; not in the Line 2 notebook."""
    sfx = "A" if cfg["stand"] == 1 else "B"
    power_col = "PSI%s_peak" % sfx
    length_col = "PSI%s_peak_length" % sfx
    up = "DC_up_peak_%s" % sfx
    dn = "DC_down_peak_%s" % sfx
    target, tol, window_pulses = 50, 10, 50000

    d = df_event[(df_event["log_type"] == 3) &
                (df_event[length_col].between(target - tol, target + tol))]
    d = d[["pulse_count", power_col, length_col, up, dn]].dropna().sort_values("pulse_count")
    log("  dark current: %d selected events (%d+/-%d ns, log_type==3)"
        % (len(d), target, tol))
    if len(d) < 10:
        log("  !! too few events, skipping")
        return

    edges = np.arange(np.floor(d["pulse_count"].min() / window_pulses) * window_pulses,
                      np.ceil(d["pulse_count"].max() / window_pulses) * window_pulses
                      + window_pulses, window_pulses)
    d = d.assign(pulse_bin=pd.cut(d["pulse_count"], bins=edges, include_lowest=True))
    b = (d.groupby("pulse_bin", observed=True)
          .agg(pulse_mean=("pulse_count", "mean"), dc_up_mean=(up, "mean"),
               dc_down_mean=(dn, "mean"), power_mean=(power_col, "mean"))
          .dropna().reset_index())

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(6, 4), sharex=True, dpi=300,
                                 gridspec_kw={"height_ratios": [2.2, 1.2]})
    a1.scatter(b["pulse_mean"], -b["dc_down_mean"], s=2, alpha=0.8, label="DC Down avg")
    a1.scatter(b["pulse_mean"], -b["dc_up_mean"], s=2, alpha=0.8, label="DC Up avg")
    a1.set_ylabel("Dark Current (a.u.)")
    a1.grid(alpha=0.25)
    a1.legend()
    a2.scatter(b["pulse_mean"], b["power_mean"], s=2, alpha=0.8, color="black",
              label="Peak power avg")
    a2.set_ylabel("Power (MW)")
    a2.set_xlabel("Pulses")
    a2.grid(alpha=0.25)
    a2.legend()
    a2.xaxis.set_major_formatter(FuncFormatter(lambda x, _: "%.0fM" % (x / 1e6)))
    a1.set_title("%s - Dark current vs pulses (%d+/-%d ns)" % (cfg["title"], target, tol))
    plt.tight_layout()
    p = out_dir / ("%s_dark_current.png" % cfg["tag"])
    fig.savefig(p, dpi=150)
    plt.close(fig)
    log("  saved %s" % p.name)


# ----------------------------------------------------------------------------
# CLI entry point shared by every per-line script
# ----------------------------------------------------------------------------

def build_arg_parser(doc):
    ap = argparse.ArgumentParser(
        description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=["all", "vacuum", "summary", "bdloc", "dc"],
                    default="all", help="which figure(s) to (re)generate")
    ap.add_argument("--window-days", type=int, default=14,
                    help="length of the 'recent window' vacuum/power plot, "
                         "in days (default: 14, i.e. biweekly)")
    ap.add_argument("--end", type=int, default=None, metavar="YYYYMMDD",
                    help="last date to plot, inclusive (default: today)")
    ap.add_argument("--kde-x", type=int, default=3000, help="KDE grid points, x")
    ap.add_argument("--kde-y", type=int, default=500, help="KDE grid points, y")
    ap.add_argument("--out", type=Path, default=None,
                    help="output directory (default: "
                         "presentations/figures_<end date>/)")
    return ap


def run(cfg: dict, argv=None) -> int:
    """Entry point called by each per-line script's __main__ block.

    `cfg` must provide: title, tag, stand, name, data_dir, P_ref, G_ref,
    t_fill, BDR_ref, PL_ref, event_h5, trend_h5, press/press_lbl,
    power/power_lbl, psi, run_start (YYYYMMDD int, start of this
    line's campaign) and has_dark_current (bool).
    """
    args = build_arg_parser(cfg.get("doc")).parse_args(argv)
    os.environ.setdefault("TQDM_DISABLE", "1")

    end_date = (datetime.strptime(str(args.end), "%Y%m%d").date()
               if args.end is not None else date.today())
    run_start = datetime.strptime(str(cfg["run_start"]), "%Y%m%d").date()
    win_start = end_date - timedelta(days=args.window_days)
    run_t0, run_t1 = str(run_start), str(end_date + timedelta(days=1))
    win_t0, win_t1 = str(win_start), str(end_date + timedelta(days=1))

    out_dir = args.out or (Path(cfg["event_h5"]).resolve().parent.parent
                           / "presentations" / ("figures_%s" % end_date.strftime("%Y%m%d")))
    out_dir.mkdir(parents=True, exist_ok=True)

    log("#" * 70)
    log("%s - %s" % (cfg["title"], cfg["name"]))
    log("  run range    : %s -> %s" % (run_t0, end_date))
    log("  window range : %s -> %s (last %d days)" % (win_t0, end_date, args.window_days))
    log("  output dir   : %s" % out_dir)

    if args.only in ("all", "vacuum"):
        fig_vacuum_power(cfg, win_t0, win_t1, "window", out_dir)
        fig_vacuum_power(cfg, run_t0, run_t1, "run", out_dir, resample="1min")

    if args.only in ("all", "summary", "bdloc", "dc"):
        import xbox_proc
        s = xbox_proc.Structure(name=cfg["name"], data_dir=cfg["data_dir"], xbox=3,
            stand=cfg["stand"], P_ref=cfg["P_ref"], G_ref=cfg["G_ref"],
            t_fill=cfg["t_fill"], BDR_ref=cfg["BDR_ref"], PL_ref=cfg["PL_ref"])
        t0 = time.time()
        s.load(path=cfg["event_h5"], key="event_data")
        log("  loaded %d event rows in %.0fs" % (len(s.df), time.time() - t0))
        t0 = time.time()
        s.post_process()
        log("  post_process in %.0fs" % (time.time() - t0))
        df_event = s.df
        log("  event range: %s -> %s" % (df_event["timestamp"].min(),
                                         df_event["timestamp"].max()))

        if args.only in ("all", "summary"):
            fig_summary(cfg, df_event, run_t0, run_t1, out_dir,
                       kde_grid=(args.kde_x, args.kde_y))
        if args.only in ("all", "bdloc"):
            fig_bdloc(cfg, df_event, run_t0, run_t1, out_dir)
        if args.only in ("all", "dc") and cfg.get("has_dark_current"):
            fig_darkcurrent(cfg, df_event, out_dir)
        elif args.only == "dc" and not cfg.get("has_dark_current"):
            log("  this line has no dark-current section - nothing to do")

    log("=" * 70)
    log("done")
    return 0
