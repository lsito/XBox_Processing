# XBox Processing

## Scientific workflow

This project analyzes RF conditioning and breakdowns in CERN XBOX test stands. It combines daily event waveforms and operating trends to study peak RF power, vacuum pressure, dark current, breakdown rate and location, and accelerating gradient.

- `src/xbox_proc/structure.py` exposes `Structure` and `DateRange`. The `io/tdms_*.py` readers select daily `.tdms` files by the trailing `YYYYMMDD`. Event extraction uses waveform calibration and timing from `processing/` to compare each group with the preceding group. Trend extraction reads configured channels, fills missing channels with `NaN`, and converts LabVIEW seconds from the 1904 epoch.
- `incremental.py` coordinates TDMS extraction and delegates storage to `storage/hdf.py`. In table append mode it re-reads the last stored day and keeps rows strictly newer than the maximum stored timestamp. Use a separate store for historical backfills or corrections.
- `Structure.post_process()` converts units and calculates lost power, breakdown timing and rates, and gradient metrics in memory. It mutates the event DataFrame, so reload the extracted data before applying it again. `reporting.py` reads local stores and produces PNGs using Matplotlib's `Agg` backend. It reads trends in chunks and uses one-minute maxima for full-run vacuum and power plots.

## Inputs and outputs

The XBOX3 entry points configure daily TDMS input under `\\cernbox-drive\winspaces\x\xboxes`. Both stands scan `Trend` files.

| Entry points | Campaign directory | Event file token | Local `data/` store prefix |
| --- | --- | --- | --- |
| `XBOX3A_*` | `Xbox3_TD26CIEMAT_L1` | `EventDataA` | `TD26CIEMAT_L1` |
| `XBOX3B_*` | `Xbox3_TD31N2_L2_run2` | `EventDataB` | `TD31N2_L2_run2` |

Each prefix has `_event_data.h5` with key `event_data` and column `timestamp`, and `_trend_data.h5` with key `trend_data` and column `Timestamp`. Both are case-sensitive. The package also reads the XBOX2 Polarix event layout, demonstrated in `notebooks/dark_current_example.ipynb`.

Plot scripts write `L1_*` or `L2_*` PNGs under `presentations/figures_YYYYMMDD/` by default. Outputs include recent and full-run vacuum and power plots, a conditioning summary, a `BD_loc` histogram, and a dark-current plot for Line 1. `presentations/` also contains prior update decks. Git ignores `data/` and `*.h5`.

## Python and commands

`pyproject.toml` defines the setuptools `src/` package `xbox_proc` and declares Python `>=3.9`, NumPy, pandas, Matplotlib, npTDMS, and PyTables (`tables`). The source also imports SciPy and tqdm. Notebooks record the `xbox` kernel on Python 3.14.2. Their `%matplotlib widget` cells need `ipympl` and a Jupyter kernel. `requirements.txt` is a partially pinned snapshot and omits PyTables, tqdm, and ipympl. `environment.yml` is a historical Conda export with an absolute WSL prefix and only `pip` listed. VS Code is configured to use Conda.

Run the entry points from the repo root with an existing environment that has the dependencies. Use the configured Python interpreter if `python` resolves to a Windows app alias. If `xbox_proc` is unavailable as an installed package, set `$env:PYTHONPATH = (Resolve-Path .\src).Path` in the current PowerShell session.

```powershell
python scripts/XBOX3A_process.py --skip-today
python scripts/XBOX3B_process.py --skip-today
python scripts/XBOX3A_plots.py --end 20261013 --out presentations/figures_check
python scripts/XBOX3B_plots.py --end 20261013 --out presentations/figures_check
```

- Use `--help` for each script. Processing accepts `--only event|trend|both`, `--start YYYYMMDD`, and `--end YYYYMMDD`. Pass `--start` for an empty or missing store. CLI `--end` is inclusive. The `DateRange(start, end)` API uses an exclusive end. `--skip-today` applies when `--end` is omitted. `--dry-run` still reads the external TDMS files.
- Plotting accepts `--only all|vacuum|summary|bdloc|dc`, `--window-days`, and `--kde-x`/`--kde-y`. It can run from local HDF5 alone. Use an unused `--out` directory to preserve existing figures. Line 1 dark-current plotting uses the full event store even with `--end`.
- `notebooks/xbox_proc_testing.ipynb` (Line 1) and `notebooks/xbox_proc_line2.ipynb` (Line 2) are reference analyses. Run selected cells with `notebooks/` as the working directory for `../data/` paths. Waveform and extraction cells access TDMS, and some example extraction cells use `mode="w"`. Use the CLI for incremental work because `notebooks/XBOX3A_process.ipynb` calls retired script helpers. `scratch/` and `_backup_code_20261013/` contain legacy or backup code.

## Conventions and validation

- Keep line-specific settings in the entry scripts and shared behavior in `src/xbox_proc/`. Preserve TDMS channel strings exactly, including case and trailing spaces, and retain the `A`/`B` event suffixes and reference units (`P_ref` in MW, `G_ref` in MV/m, `t_fill` in s, `PL_ref` in ns).
- No automated test suite or CI was found. Use CLI help and small local checks for date boundaries, HDF5 keys and schema, row counts and timestamp ranges, and repeat-append behavior. Compare figures and derived metrics with the reference notebooks for the same date range. The campaign trend stores are multi-GB, so use bounded HDF5 selections for checks.
