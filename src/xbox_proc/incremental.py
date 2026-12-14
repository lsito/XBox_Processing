"""Generic incremental TDMS -> HDF5 updater.

Shared by the per-line entry point scripts (scripts/XBOX3A_process.py,
scripts/XBOX3B_process.py, ...). Each of those only defines the
Structure() configuration, the trend keys and the h5 paths for its line;
all the "what date range is missing, is the file locked, append safely"
logic lives here once.

The core idea mirrors the "2. Data Extraction from TDMS file to h5" section
of notebooks/xbox_proc_testing.ipynb:

    s  = xbox_proc.Structure(...)
    dr = xbox_proc.DateRange(start, end)
    s.extract_events(dr, out_h5=..., key="event_data", mode="a")
    s.extract_trends(dr, out_h5=..., key="trend_data", mode="a")

`start` is resolved automatically from the last timestamp already stored in
each h5 file instead of being hardcoded, and `end` defaults to today. The
append itself (mode="a") is handled by xbox_proc.storage.hdf.save_hdf,
which only reads/writes the new rows instead of reloading the whole store -
safe to run against a many-GB, multi-million-row store.
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import date, datetime, timedelta
from pathlib import Path


def log(msg: str = "") -> None:
    print("%s  %s" % (datetime.now().strftime("%H:%M:%S"), msg), flush=True)


def as_date(yyyymmdd: int):
    return datetime.strptime(str(yyyymmdd), "%Y%m%d").date()


def as_int(d) -> int:
    return int(d.strftime("%Y%m%d"))


# ----------------------------------------------------------------------------
# HDF5 store helpers - just enough to decide where to resume from and to
# fail fast if the file is locked. The actual read + append is delegated to
# Structure.extract_events / extract_trends + storage.hdf.save_hdf.
# ----------------------------------------------------------------------------

def store_info(path: Path, key: str, tcol: str):
    """Return (nrows, last_timestamp) for an existing store/key, else None."""
    import pandas as pd

    if not path.exists():
        return None

    with pd.HDFStore(path, mode="r") as st:
        key_norm = "/" + key.strip("/")
        if key_norm not in st.keys():
            return None
        storer = st.get_storer(key)
        if not storer.is_table:
            raise SystemExit(
                "%s key '%s' is stored in the fixed format and cannot be "
                "appended to. Rewrite it with format='table'." % (path.name, key)
            )
        if storer.nrows == 0:
            return (0, None)
        last = pd.Timestamp(st.select_column(key, tcol).max())
        return (storer.nrows, last)


def check_writable(path: Path) -> None:
    """Fail fast if the store is locked by another process.

    Without this, a Jupyter kernel that still has the .h5 open only
    surfaces as an error after the (slow) TDMS read has already finished.
    """
    import pandas as pd

    if not path.exists():
        return
    try:
        with pd.HDFStore(path, mode="a"):
            pass
    except Exception as exc:  # noqa: BLE001 - want the message, whatever it is
        first_line = str(exc).strip().splitlines()[0] if str(exc).strip() else exc
        raise SystemExit(
            "Cannot open %s for writing:\n    %s\n\n"
            "The file is almost certainly still open in another process - most\n"
            "often a Jupyter kernel that ran s.load() on it. Restart/stop that\n"
            "kernel (or close the notebook) and run this script again."
            % (path, first_line)
        )


def resolve_start(path: Path, key: str, tcol: str, override) -> int:
    """First TDMS date to read: --start if given, else the date of the last
    stored timestamp (that day is re-read on purpose: it may have been only
    partially written last time; save_hdf's timestamp filter drops whatever
    is already stored)."""
    if override is not None:
        return override

    info = store_info(path, key, tcol)
    if info is None or info[1] is None:
        raise SystemExit(
            "%s has no data yet - pass --start YYYYMMDD to say where to "
            "begin." % path.name
        )
    return as_int(info[1].date())


# ----------------------------------------------------------------------------
# One store, start to finish
# ----------------------------------------------------------------------------

def update_store(kind: str, s, args, end_date, cfg) -> int:
    """Bring one store (event or trend) up to `end_date`. Returns rows added."""
    import xbox_proc  # noqa: F401 - DateRange is pulled off the module below

    if kind == "event":
        path, key, tcol = cfg["event_h5"], cfg["event_key"], cfg["event_tcol"]
        extract = s.extract_events
    else:
        path, key, tcol = cfg["trend_h5"], cfg["trend_key"], cfg["trend_tcol"]
        extract = s.extract_trends

    log("=" * 70)
    log("%s store: %s" % (kind.upper(), path.name))

    before = store_info(path, key, tcol)
    n_before = 0 if before is None else before[0]
    last_before = None if before is None else before[1]
    log("  currently %d rows, last %s = %s" % (n_before, tcol, last_before))

    start = resolve_start(path, key, tcol, args.start)
    end_exclusive = as_int(end_date + timedelta(days=1))  # DateRange end is exclusive

    if start >= end_exclusive:
        log("  nothing to do - already up to date")
        return 0

    log("  reading %s from %s to %s (inclusive)" % (kind, as_date(start), end_date))

    if not args.dry_run:
        check_writable(path)

    import xbox_proc
    dr = xbox_proc.DateRange(start, end_exclusive)
    df = extract(dr, out_h5=None if args.dry_run else path, key=key, mode="a")

    if df is None or df.empty:
        log("  no rows read from TDMS for this range")
        return 0

    log("  read %d rows, %s range %s -> %s" % (len(df), tcol, df[tcol].min(), df[tcol].max()))

    if args.dry_run:
        log("  [dry run] nothing written")
        return len(df)

    after = store_info(path, key, tcol)
    added = after[0] - n_before
    log("  store now %d rows (+%d), last %s = %s" % (after[0], added, tcol, after[1]))
    return added


# ----------------------------------------------------------------------------
# CLI entry point shared by every per-line script
# ----------------------------------------------------------------------------

def build_arg_parser(doc: str | None) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=["event", "trend", "both"], default="both",
                    help="which store to update (default: both)")
    ap.add_argument("--start", type=int, default=None, metavar="YYYYMMDD",
                    help="force the first TDMS date instead of continuing "
                         "from the store")
    ap.add_argument("--end", type=int, default=None, metavar="YYYYMMDD",
                    help="last TDMS date, inclusive (default: today)")
    ap.add_argument("--skip-today", action="store_true",
                    help="stop at yesterday; today's file is still being "
                         "written to")
    ap.add_argument("--dry-run", action="store_true",
                    help="read from TDMS and report what would be appended, "
                         "but write nothing")
    ap.add_argument("--progress", action="store_true",
                    help="keep the per-group tqdm bars (very verbose in logs)")
    return ap


def run(structure_kwargs: dict, trend_keys: list,
        event_h5: Path, trend_h5: Path, *,
        event_key: str = "event_data", trend_key: str = "trend_data",
        event_tcol: str = "timestamp", trend_tcol: str = "Timestamp",
        argv=None, doc: str | None = None) -> int:
    """Entry point called by each per-line script's __main__ block.

    Parameters
    ----------
    structure_kwargs : dict
        Everything xbox_proc.Structure needs except `trend_keys`
        (name, data_dir, xbox, stand, P_ref, G_ref, t_fill, BDR_ref, PL_ref).
    trend_keys : list[str]
        Trend channel keys for this line (passed straight to Structure).
    event_h5, trend_h5 : Path
        Where this line's event/trend stores live.
    """
    args = build_arg_parser(doc).parse_args(argv)

    if not args.progress:
        os.environ["TQDM_DISABLE"] = "1"

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    import xbox_proc

    end_date = (as_date(args.end) if args.end is not None
               else date.today() - timedelta(days=1 if args.skip_today else 0))

    s = xbox_proc.Structure(trend_keys=trend_keys, **structure_kwargs)

    log("#" * 70)
    log("%s incremental processing" % s.name)
    log("  data_dir : %s" % s.data_dir)
    log("  today    : %s      end date: %s (inclusive)%s"
        % (date.today(), end_date, "  [DRY RUN]" if args.dry_run else ""))

    if not Path(s.data_dir).exists():
        raise SystemExit("data_dir is not reachable: %s\nIs the cernbox "
                         "share mounted?" % s.data_dir)

    cfg = dict(event_h5=Path(event_h5), trend_h5=Path(trend_h5),
              event_key=event_key, trend_key=trend_key,
              event_tcol=event_tcol, trend_tcol=trend_tcol)

    total = 0
    if args.only in ("event", "both"):
        total += update_store("event", s, args, end_date, cfg)
    if args.only in ("trend", "both"):
        total += update_store("trend", s, args, end_date, cfg)

    log("=" * 70)
    log("all done: %d rows %s" % (total, "read (dry run)" if args.dry_run else "appended"))
    return 0
