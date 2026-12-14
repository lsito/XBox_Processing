import numpy as np


def post_process_td26cc_3(df, *, pulse_window, t_fill=None):
    """Calculate breakdown statistics and optional timing for TD26CC_3."""
    if not np.isfinite(pulse_window) or pulse_window <= 0 or pulse_window % 1:
        raise ValueError("The breakdown rate window must be a positive whole number of pulses")
    pulse_window = int(pulse_window)
    if t_fill is not None and (not np.isfinite(t_fill) or t_fill <= 0):
        raise ValueError("The filling time must be positive and given in seconds")

    if df.empty:
        return df.assign(pulse_counter_segment=0, cum_BD=0, BDR=np.nan, BD_time=np.nan)

    result = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
    if result[["timestamp", "pulse_count", "log_type"]].isna().any().any():
        raise ValueError("Breakdown statistics require a timestamp, pulse count, and log type for each event")

    pulses = result["pulse_count"].to_numpy(dtype=np.int64)
    breakdown = result["log_type"].eq(2).to_numpy()
    result["pulse_counter_segment"] = (np.diff(pulses, prepend=pulses[:1]) < 0).cumsum() + 1
    result["cum_BD"] = breakdown.cumsum()
    result["BDR"] = np.nan
    for _, segment in result.groupby("pulse_counter_segment", sort=False):
        indices = segment.index.to_numpy()
        count = pulses[indices]
        cumulative = np.r_[0, breakdown[indices].cumsum()]
        lower = np.searchsorted(count, count - pulse_window, side="right")
        rate = (cumulative[1:] - cumulative[lower]) / pulse_window
        # Report rates only where a full pulse window is observed after each reset.
        rate[count - count[0] < pulse_window] = np.nan
        result.loc[indices, "BDR"] = rate

    result["BD_time"] = np.nan
    if t_fill is not None:
        timed = breakdown & result["has_bd_reference"]
        result.loc[timed, "BD_time"] = (result.loc[timed, "PSR_t"] - result.loc[timed, "PEI_t"] + t_fill) / 2
    return result
