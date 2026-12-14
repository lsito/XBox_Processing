from contextlib import ExitStack
from functools import partial

import pandas as pd
from tqdm import tqdm

from nptdms import TdmsFile

from .tdms_scan import list_tdms_files, filter_by_date
from ..processing.xbox3 import group_data_xbox3
from ..processing.xbox2 import group_data_xbox2_polarix, group_data_xbox2_td26cc_3



def read_event_df(data_dir, startdate, enddate, stand, xbox, *, event_layout=None):
    if event_layout == "td26cc_3":
        if xbox != 2 or stand not in (None, 0):
            raise ValueError("The td26cc_3 layout uses Xbox2 without a separate stand")
        token = "EventData_"
        process_group = group_data_xbox2_td26cc_3
    elif event_layout is not None:
        raise ValueError(f"Unknown event layout: {event_layout!r}")
    elif stand == 2:
        token = "EventDataB"
    elif stand == 1:
        token = "EventDataA"
    else:
        token = "EventData" # For XBOX2, which doesn't have separate stands

    if event_layout is None:
        process_group = (
            partial(group_data_xbox3, structure_stand=stand) if xbox == 3 else group_data_xbox2_polarix
        )

    files = list_tdms_files(data_dir, token)
    files = filter_by_date(files, startdate, enddate)

    columns = {}   # name -> list of scalars
    skipped_groups = 0
    skipped_files = 0

    for filename, _ in files:
        path = data_dir / filename

        with ExitStack() as stack:
            try:
                # The TD26CC_3 archive contains .tdms_index files that do not match the data.
                source = stack.enter_context(path.open("rb")) if event_layout == "td26cc_3" else path
                tdms = stack.enter_context(TdmsFile.open(source))
                groups = tdms.groups()
            except Exception as error:
                if event_layout != "td26cc_3":
                    raise
                skipped_files += 1
                tqdm.write(f"Skipping file {filename!r}: {error}")
                continue

            prev = None
            for group in tqdm(groups, desc=filename, leave=False):
                if prev is None and event_layout is None:
                    prev = group
                    continue
                try:
                    row = process_group(group, prev)
                except Exception as error:
                    if event_layout == "td26cc_3":
                        tqdm.write(f"Skipping group {group.name!r} in {filename!r}: {error}")
                        skipped_groups += 1
                        # A later breakdown needs a reference from the next readable group.
                        prev = None
                    else:
                        print(f"Error processing group {group.name} in file {filename}. Skipping this group.")
                    continue
                for name, value in row.items():
                    columns.setdefault(name, []).append(value)
                prev = group

    if skipped_groups or skipped_files:
        tqdm.write(f"TD26CC_3 extraction skipped {skipped_groups} group(s) and {skipped_files} file(s).")
    # build dataframe
    if not columns:
        return pd.DataFrame()

    return pd.DataFrame(columns)
