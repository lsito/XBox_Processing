from numbers import Integral
from pathlib import Path

import pandas as pd


def save_hdf(df, path, key, mode="a", subset=None, tcol=None):
    """
    Save a DataFrame to HDF5.

    If mode == "w":
        overwrite the file/key.

    If mode == "a":
        append only rows that are not already present under the same key.

        If `tcol` is given, this is done the fast way: the existing store is
        NOT loaded into memory. Only the maximum of `tcol` already stored is
        read (via HDFStore.select_column, not a full table read), the new
        rows with `tcol` greater than that are kept, deduplicated among
        themselves, and appended with HDFStore.append. Cost is proportional
        to the size of the new data, not to the size of the existing store.

        If `tcol` is None (kept as the default for backward compatibility),
        the whole existing store is loaded, concatenated with `df` and
        deduplicated over `subset` (or every column), then the whole table
        is rewritten. This is O(existing store size) in both memory and
        time, which is fine for small stores but should be avoided for
        large ones (multi-GB / multi-million rows) - pass `tcol` instead.

    Parameters
    ----------
    df : pd.DataFrame
        Data to save.
    path : str or Path
        HDF5 file path.
    key : str
        HDF5 key, e.g. "event_data" or "trend_data".
    mode : str
        "w" to overwrite, "a" to append missing rows.
    subset : list[str] or None
        Columns used to detect duplicates.
        If None, the full row is compared.
    tcol : str or None
        Monotonically increasing timestamp column used to select only the
        new rows without reading the whole store (fast append path).
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if df is None or len(df) == 0:
        return

    key_norm = "/" + key.strip("/")

    if mode == "w" or not path.exists():
        df.to_hdf(
            path,
            key=key,
            mode="w",
            format="table",
            data_columns=True,
        )
        return

    if mode != "a":
        raise ValueError(f"Unsupported HDF mode: {mode!r}. Use 'a' or 'w'.")

    with pd.HDFStore(path, mode="a") as store:
        if key_norm not in store.keys():
            store.put(
                key,
                df,
                format="table",
                data_columns=True,
            )
            return

        storer = store.get_storer(key)

        if tcol is not None and storer.is_table:
            # Fast path: only touch the new rows.
            last = store.select_column(key, tcol).max()
            new = df[df[tcol] > last]
            new = new.drop_duplicates(subset=subset, keep="first")

            if len(new) == 0:
                return

            store.append(key, new, format="table", data_columns=True)
            return

        # Slow fallback: full reload + dedupe + rewrite of the whole store.
        old_df = store[key]

        combined = pd.concat([old_df, df], axis=0)

        combined = combined.drop_duplicates(
            subset=subset,
            keep="first",
        )

        store.put(
            key,
            combined,
            format="table",
            data_columns=True,
        )


def load_hdf(path, key=None, *, chunks=None):
    """Read an HDF5 object or yield table rows in batches of up to `chunks`."""
    if chunks is None:
        return pd.read_hdf(path, key=key)
    if isinstance(chunks, bool) or not isinstance(chunks, Integral) or chunks <= 0:
        raise ValueError("chunks must be a positive integer or None")
    return _iter_hdf_chunks(path, key, int(chunks))


def _iter_hdf_chunks(path, key, chunks):
    with pd.HDFStore(path, mode="r") as store:
        if key is None:
            keys = store.keys()
            if not keys:
                raise ValueError("No datasets found in HDF5 file")
            key = keys[0]
            # Pandas stores categorical metadata below the dataset's meta group.
            metadata = f"{key}/meta"
            if any(
                other != metadata and not other.startswith(f"{metadata}/")
                for other in keys[1:]
            ):
                raise ValueError("key must be provided when HDF5 file contains multiple datasets")

        storer = store.get_storer(key)
        if not storer.is_table:
            raise TypeError("Chunked HDF5 reads require table format")

        # Row ranges avoid building coordinates for the whole table before reading.
        nrows = storer.nrows
        for start in range(0, nrows, chunks):
            yield store.select(key, start=start, stop=min(start + chunks, nrows))
