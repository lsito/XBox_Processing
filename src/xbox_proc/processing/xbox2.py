import numpy as np
from .signals import (
    get_PKI_info,
    get_PLR_info,
    get_signal_I_info,
    get_signal_R_info,
    get_DC_data,
    trapezoid,
)

from .scaling import get_scaled_channel_data

TD26CC_3_BREAKDOWN_FLAGS = {
    "bd_per": "BD_PER log",
    "bd_dc_up": "BD_DC Up",
    "bd_dc_down": "BD_DC Down",
    "bd_psr": "BD_PSR log",
    "bd_pkr": "BD_PKR log",
    "bd_blm": "BD_BLM",
    "bd_blm_tia": "BD_BLM TIA",
    "bd_collector": "BD_Col.",
}


def group_data_xbox2_td26cc_3(group, prev_group):
    """Extract a single TD26CC_3 pulse using its recorded channel layout."""
    properties = group.properties
    pulse_count = int(properties["Pulse Count"])
    log_type = int(properties["Log Type"])
    has_reference = (
        log_type == 2
        and prev_group is not None
        and prev_group.properties.get("Log Type") == 1
        and prev_group.properties.get("Pulse Count") == pulse_count - 1
    )
    row = {
        "pulse_count": pulse_count,
        "log_type": log_type,
        "timestamp": properties["Timestamp"],
        "has_bd_reference": has_reference,
    }

    pki = group["PKI Amplitude"]
    pki_fields = ("total_power", "length", "peak", "mean", "start")
    pki_features = get_PKI_info(pki) if len(pki) else [np.nan] * len(pki_fields)
    row.update({f"PKI_{field}": value for field, value in zip(pki_fields, pki_features)})
    _, pki_length, _, _, pki_start = pki_features
    has_pki_timing = np.isfinite(pki_start) and np.isfinite(pki_length) and pki_length > 0

    incident_fields = ("total_power", "peak", "peak_length", "mean_flat", "start", "t")
    reflected_fields = ("total_power", "total_power_including_offset", "t")
    for signal, fields in (("PSI", incident_fields), ("PEI", incident_fields), ("PSR", reflected_fields)):
        name = f"{signal} Amplitude"
        channel = group[name]
        if not len(channel) or not has_pki_timing:
            row.update({f"{signal}_{field}": np.nan for field in fields})
            continue

        reference = prev_group[name] if has_reference else channel
        can_compare = (
            has_reference
            and len(channel) == len(reference)
            and channel.properties["wf_increment"] == reference.properties["wf_increment"]
        )
        comparison_log_type = 2 if can_compare else 0
        if signal == "PSR":
            values = get_signal_R_info(channel, reference, comparison_log_type, pki_start, pki_length / 2)
        else:
            values = get_signal_I_info(
                channel, reference, comparison_log_type, pki_start, pki_length > 1e-6, pki_length / 2
            )
        row.update({f"{signal}_{field}": value for field, value in zip(fields, values)})
        if not can_compare:
            row[f"{signal}_t"] = np.nan

    channels = {channel.name: channel for channel in group.channels()}
    for direction in ("Up", "Down"):
        channel = channels.get(f"DC {direction}")
        data = get_scaled_channel_data(channel) if channel is not None else np.array([])
        row[f"DC_{direction.lower()}_peak"] = -np.min(data) if data.size else np.nan

    row.update({key: bool(properties.get(name, False)) for key, name in TD26CC_3_BREAKDOWN_FLAGS.items()})
    breakdown_mask = (
        int(row["bd_per"])
        | (int(row["bd_dc_up"] or row["bd_dc_down"]) << 1)
        | (int(row["bd_psr"]) << 2)
        | (int(row["bd_pkr"]) << 3)
    )
    row["BD_loc"] = breakdown_mask if log_type == 2 else 0
    return row


# Special signal configuration for Polarix Structure Conditioning
def group_data_xbox2_polarix(group, prev_group):
    try:
        data = {
            "pulse_count": group.properties["Pulse Count"],
            "log_type": group.properties["Log Type"],
            "timestamp": group.properties["Timestamp"],
        }
    except:
        print("Missing properties in group")
        data = {
            "pulse_count": np.nan,
            "log_type": np.nan, 
            "timestamp": np.nan,
        }

    channels_PK = ["PKI Amplitude"]
    channels_PK_nn = ["PKI_amp"]
    pk_fields = ["total_power", "length", "peak", "mean", "start"]

    for ch, nn in zip(channels_PK, channels_PK_nn):
        vals = get_PKI_info(group[ch])
        for i, name in enumerate(pk_fields):
            data[nn + "_" + name] = vals[i]

    # for ch in ["PLR"]:
        # data[ch + "_total_power"] = get_PLR_info(group[ch])[0]

    compression = data["PKI_amp_length"] > 1e-6
    mid_pulse = data["PKI_amp_length"] / 2
    PKI_start = data["PKI_amp_start"]
    log_type = data["log_type"]

    
    psi = get_signal_I_info(group["PSI Amplitude"], prev_group["PSI Amplitude"],
                                log_type, PKI_start, compression, mid_pulse)
    for i, k in enumerate(["total_power", "peak", "peak_length", "mean_flat", "start", "t"]):
        data["PSI" + "_" + k] = psi[i]

    psr = get_signal_R_info(group["PSR Amplitude"], prev_group["PSR Amplitude"],
                            log_type, PKI_start, mid_pulse)
    for i, k in enumerate(["total_power", "total_power_including_offset", "t"]):
        data["PSR" + "_" + k] = psr[i]

    pei1 = get_signal_I_info(group["PEI1 Amplitude"], prev_group["PEI1 Amplitude"],
                            log_type, PKI_start, compression, mid_pulse)
    for i, k in enumerate(["total_power", "peak", "peak_length", "mean_flat", "start", "t"]):
        data["PEI1" + "_" + k] = pei1[i]

    pei2 = get_signal_I_info(group["PEI2 Amplitude"], prev_group["PEI2 Amplitude"],
                            log_type, PKI_start, compression, mid_pulse)
    for i, k in enumerate(["total_power", "peak", "peak_length", "mean_flat", "start", "t"]):
        data["PEI2" + "_" + k] = pei2[i]


    def get_DC_data_polarix(group):
        try:
            up = get_scaled_channel_data(group["DC Up"])
            down = get_scaled_channel_data(group["DC Down"])
        except:
            up = np.array([0.0, 0.0])
            down = np.array([0.0, 0.0])
            
        try:
            dxu = group["DC Up"].properties["wf_increment"]
            dxd = group["DC Down"].properties["wf_increment"]
        except:
            return [
             np.nan, np.nan, np.nan, np.nan
        ]

        return [
            -trapezoid(up, dx=dxu),
            -np.min(up) if up.size else np.nan,
            -trapezoid(down, dx=dxd),
            -np.min(down) if down.size else np.nan,
        ]

    dc = get_DC_data_polarix(group)
    for i, k in enumerate(["DC_up_total", "DC_up_peak", "DC_down_total", "DC_down_peak"]):
        data[k] = dc[i]

    BD_loc = 0
    data["BD_struct"] = 0

    if log_type == 2:
        if group.properties.get("BD_PER log"):
            BD_loc |= 1
        if group.properties.get("BD_DC Up") or group.properties.get("BD_DC Down"):
            BD_loc |= 2
        if group.properties.get("BD_PSR"):
            BD_loc |= 4

    data["BD_loc"] = BD_loc

    return data

