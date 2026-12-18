"""Steps 1-6 - turn the raw dataset into 2-second windows, ready for training.

  1. Remove missing values      (empty rows at the end of some recordings)
  2. Remove faulty recordings   (a whole sensor is empty)
  3. Crop to walking            (0.5 s before the first step -> 0.5 s after the last)
  4. Select channels            (gravity-free acceleration + angular velocity = 24 channels)
  5. Windowing                  (200 samples, 50 % overlap)
  6. Subject-wise 5-fold split  (people, not windows, are split; balanced by class)

Steps 7 (z-score) and 8 (augmentation) happen during training, per fold.

Output: data/processed/windows.npz and data/processed/recordings.csv
Run:    python src/preprocess.py
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

import config
from data_utils import find_trials, gait_event_range, parse_name, read_meta, read_signals


def cut_windows(signal: np.ndarray):
    """Cut a (time, channels) array into windows of config.WINDOW samples."""
    if len(signal) < config.WINDOW:  # very short walk: pad with zeros to one window
        pad = np.zeros((config.WINDOW - len(signal), signal.shape[1]), dtype=signal.dtype)
        return [np.vstack([signal, pad])]
    starts = range(0, len(signal) - config.WINDOW + 1, config.STRIDE)
    return [signal[s:s + config.WINDOW] for s in starts]


def main():
    trials = find_trials(config.RAW_DIR)
    if not trials:
        raise SystemExit(f"No recordings found in {config.RAW_DIR}. See docs/HOW_TO_RUN.md.")

    windows, labels, rec_index = [], [], []
    rows = []
    dropped = []

    for processed, meta_file in trials:
        cohort, subject, rec_id = parse_name(processed)
        if cohort not in config.CLASSES:
            continue
        meta = read_meta(meta_file)
        df = read_signals(processed)

        # Step 4 first (only keep the 24 channels we use), then step 1 and 2.
        df = df[config.CHANNELS]

        # Step 2: faulty recording = one whole sensor empty (all NaN or all zero)
        faulty = False
        for s in config.SENSORS:
            block = df[[c for c in config.CHANNELS if c.startswith(s + "_")]]
            if block.isna().all().all() or (block.fillna(0) == 0).all().all():
                faulty = True
        if faulty:
            dropped.append(rec_id)
            continue

        # Step 1: remove rows with missing values (they sit at the end of the file)
        df = df.dropna()

        # Step 3: crop to the walking part using the gait events
        first, last = gait_event_range(meta)
        if first is not None:
            start = max(0, first - config.CROP_MARGIN)
            end = min(len(df), last + config.CROP_MARGIN)
            df = df.iloc[start:end]

        # Step 5: windows
        rec_windows = cut_windows(df.to_numpy(dtype=np.float32))
        rec_number = len(rows)
        windows.extend(rec_windows)
        labels.extend([config.CLASSES.index(cohort)] * len(rec_windows))
        rec_index.extend([rec_number] * len(rec_windows))
        rows.append({
            "rec_id": rec_id,
            "subject": subject,
            "label": config.CLASSES.index(cohort),
            "class": cohort,
            "sensor_brand": meta.get("sensor", "unknown"),
            "age": meta.get("age"),
            "gender": meta.get("gender"),
            "affected_side": meta.get("clinicalDeficitSide"),
            "n_windows": len(rec_windows),
        })

    recs = pd.DataFrame(rows)

    # Step 6: subject-wise split. Every person lands in exactly one test fold.
    sgkf = StratifiedGroupKFold(n_splits=config.N_FOLDS, shuffle=True, random_state=config.SEED)
    recs["fold"] = -1
    for fold, (_, test_idx) in enumerate(sgkf.split(recs, recs["label"], groups=recs["subject"])):
        recs.loc[test_idx, "fold"] = fold

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        config.PROCESSED_DIR / "windows.npz",
        X=np.stack(windows).astype(np.float32),     # (n_windows, 200, 24)
        y=np.array(labels, dtype=np.int64),         # class of each window
        rec=np.array(rec_index, dtype=np.int64),    # which recording each window came from
    )
    recs.to_csv(config.PROCESSED_DIR / "recordings.csv", index=False)

    print(f"Dropped faulty recordings: {len(dropped)} {dropped}")
    print(f"Kept recordings: {len(recs)}   windows: {len(windows)}")
    print("Recordings per fold and class:")
    print(pd.crosstab(recs["fold"], recs["class"])[config.CLASSES])
    # sanity check: no person is in two folds
    assert recs.groupby("subject")["fold"].nunique().max() == 1


if __name__ == "__main__":
    main()
