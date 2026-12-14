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


def load_hdf(path, key=None):
    if key is None:
        return pd.read_hdf(path)
    return pd.read_hdf(path, key)
