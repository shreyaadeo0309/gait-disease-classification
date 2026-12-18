"""Small helpers to find and read the dataset files.

Dataset layout (Voisard et al. 2025, figshare 10.6084/m9.figshare.28806086):

    healthy/ ortho/ neuro/  ->  cohort folder  ->  patient folder  ->  trial folder
    each trial folder has 7 files, for example:
        HS_1_3_raw_data_HE.txt   (and _LB, _LF, _RF)   raw sensor files
        HS_1_3_processed_data.txt                      all 4 sensors, cleaned  <- we use this
        HS_1_3_meta.json                               labels, age, sensor brand, steps
        HS_1_3_plot.png
"""
import json
from pathlib import Path

import pandas as pd


def find_trials(raw_dir: Path):
    """Return a list of (processed_file, meta_file) pairs, one per recording."""
    trials = []
    for processed in sorted(Path(raw_dir).rglob("*processed*.txt")):
        prefix = processed.name.split("_processed")[0]          # e.g. "HS_1_3"
        meta = processed.with_name(prefix + "_meta.json")
        if meta.exists():
            trials.append((processed, meta))
    return trials


def parse_name(processed_file: Path):
    """'HS_1_3_processed_data.txt' -> cohort 'HS', subject 'HS_1', recording 'HS_1_3'."""
    parts = processed_file.name.split("_")
    cohort, subject, trial = parts[0], parts[1], parts[2]
    return cohort, f"{cohort}_{subject}", f"{cohort}_{subject}_{trial}"


def read_signals(processed_file: Path) -> pd.DataFrame:
    """Read the processed signal table (tab-separated, as in the dataset's own quick_start loader)."""
    df = pd.read_csv(processed_file, sep="\t")
    df.columns = [c.strip() for c in df.columns]
    return df


def read_meta(meta_file: Path) -> dict:
    with open(meta_file, encoding="utf-8") as f:
        return json.load(f)


def gait_event_range(meta: dict):
    """First and last gait event (in samples) from the left and right foot events.

    Each event list holds [toe-off, heel-strike] pairs. Returns (None, None) if missing.
    """
    events = []
    for key in ("leftGaitEvents", "rightGaitEvents"):
        for pair in meta.get(key) or []:
            events.extend(int(v) for v in pair)
    if not events:
        return None, None
    return min(events), max(events)
