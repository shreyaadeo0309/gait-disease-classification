"""Step 0 - look at the data before changing anything (read-only).

Prints: number of recordings, people and recordings per class, sensor brands,
column names, missing values and recordings with a dead (empty) sensor.

Run:  python src/inspect_data.py
"""
from collections import Counter, defaultdict

import config
from data_utils import find_trials, parse_name, read_meta, read_signals


def main():
    trials = find_trials(config.RAW_DIR)
    if not trials:
        print(f"No recordings found in {config.RAW_DIR}. See docs/HOW_TO_RUN.md (download step).")
        return
    print(f"Recordings found: {len(trials)}\n")

    people = defaultdict(set)
    recs = Counter()
    brands = Counter()
    rows_with_nan = 0
    dead = []
    first_columns = None

    for processed, meta_file in trials:
        cohort, subject, rec_id = parse_name(processed)
        meta = read_meta(meta_file)
        df = read_signals(processed)
        if first_columns is None:
            first_columns = list(df.columns)

        people[cohort].add(subject)
        recs[cohort] += 1
        brands[(cohort, meta.get("sensor", "?"))] += 1
        if df.isna().any(axis=1).any():
            rows_with_nan += 1
        for s in config.SENSORS:
            cols = [f"{s}_{sig}" for sig in config.SIGNALS]
            block = df[cols]
            if block.isna().all().all() or (block.fillna(0) == 0).all().all():
                dead.append((rec_id, s))

    print("Columns in a processed file:", first_columns, "\n")
    print(f"{'Class':6} {'People':>6} {'Recordings':>10}")
    for c in config.CLASSES:
        print(f"{c:6} {len(people[c]):>6} {recs[c]:>10}")
    print(f"{'Total':6} {sum(len(v) for v in people.values()):>6} {sum(recs.values()):>10}\n")

    print("Sensor brand per class:")
    for (c, b), n in sorted(brands.items()):
        print(f"  {c:6} {b:15} {n}")
    print(f"\nRecordings with some missing (NaN) rows: {rows_with_nan}")
    print(f"Recordings with an empty sensor: {len(dead)} -> {dead}")


if __name__ == "__main__":
    main()
