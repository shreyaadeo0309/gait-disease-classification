"""Create a tiny FAKE dataset with the same file layout as the real one.

Only for testing that the code runs from start to end. The numbers are random,
so results on it mean nothing.

Run:  python tests/make_fake_data.py <output_folder>
"""
import json
import sys
from pathlib import Path

import numpy as np

SENSORS = ["HE", "LB", "LF", "RF"]
CLASSES = ["HS", "CVA", "PD", "CIPN", "RIL", "KOA", "HOA", "ACL"]


def main(out):
    rng = np.random.default_rng(0)
    out = Path(out)
    for c_idx, cohort in enumerate(CLASSES):
        for subject in range(1, 7):               # 6 people per class
            for trial in range(1, 3):             # 2 recordings each
                folder = out / "fake_group" / cohort / f"{cohort}_{subject}" / f"{cohort}_{subject}_{trial}"
                folder.mkdir(parents=True, exist_ok=True)
                n = int(rng.integers(600, 1200))
                cols = ["PacketCounter"]
                data = [np.arange(n)]
                for s in SENSORS:
                    for kind in ("Acc", "FreeAcc", "Gyr"):
                        for axis in "XYZ":
                            cols.append(f"{s}_{kind}_{axis}")
                            # class-dependent sine so a model can learn something
                            t = np.arange(n) / 100
                            data.append(np.sin(2 * np.pi * (1 + 0.2 * c_idx) * t) + rng.normal(0, 0.5, n))
                table = np.column_stack(data).astype(float)
                table[-5:, 1:] = np.nan               # empty rows at the end, like XSens files
                if cohort == "RIL" and subject == 1:  # one recording with a dead head sensor
                    table[:, 1:10] = np.nan
                header = "\t".join(cols)
                np.savetxt(folder / f"{cohort}_{subject}_{trial}_processed_data.txt", table,
                           delimiter="\t", header=header, comments="", fmt="%.5f")
                steps = list(range(150, n - 150, 100))
                meta = {
                    "subject": subject, "age": int(rng.integers(20, 80)), "gender": "female",
                    "pathologyKey": cohort, "sensor": "XSens" if trial == 1 else "TechnoConcept",
                    "freq": 100.0, "clinicalDeficitSide": "left",
                    "leftGaitEvents": [[s, s + 40] for s in steps[::2]],
                    "rightGaitEvents": [[s, s + 40] for s in steps[1::2]],
                }
                (folder / f"{cohort}_{subject}_{trial}_meta.json").write_text(json.dumps(meta))
    print(f"Fake dataset written to {out}")


if __name__ == "__main__":
    main(sys.argv[1])
