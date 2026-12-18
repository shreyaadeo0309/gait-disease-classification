"""All project settings in one place.

Change values here instead of inside the other files, so every model
uses exactly the same settings (a fair comparison).
"""
import os
from pathlib import Path

# ---------------------------------------------------------------- paths
# Default: folders inside the project. Can be changed with environment variables
# (used by the test, and handy on Colab with Google Drive).
ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_RAW = ROOT / "data" / "raw"
if not _DEFAULT_RAW.exists() and (ROOT / "src" / "dataset" / "dataset" / "data").exists():
    _DEFAULT_RAW = ROOT / "src" / "dataset" / "dataset" / "data"   # where we unzipped it locally
RAW_DIR = Path(os.environ.get("GAIT_RAW_DIR", _DEFAULT_RAW))       # downloaded dataset
PROCESSED_DIR = Path(os.environ.get("GAIT_PROCESSED_DIR", ROOT / "data" / "processed"))
RESULTS_DIR = Path(os.environ.get("GAIT_RESULTS_DIR", ROOT / "results"))

# ---------------------------------------------------------------- dataset
# The 8 classes, in a fixed order (index 0..7). The code is the "cohort ID"
# that starts every file name, e.g. "HS_1_3_processed_data.txt".
CLASSES = ["HS", "CVA", "PD", "CIPN", "RIL", "KOA", "HOA", "ACL"]
CLASS_NAMES = {
    "HS": "Healthy",
    "CVA": "Stroke",
    "PD": "Parkinson's disease",
    "CIPN": "Chemo-induced neuropathy",
    "RIL": "Radiation-induced leukoencephalopathy",
    "KOA": "Knee osteoarthritis",
    "HOA": "Hip osteoarthritis",
    "ACL": "ACL injury",
}

SENSORS = ["HE", "LB", "LF", "RF"]           # head, lower back, left foot, right foot
SIGNALS = ["FreeAcc_X", "FreeAcc_Y", "FreeAcc_Z", "Gyr_X", "Gyr_Y", "Gyr_Z"]
# 24 channels, grouped sensor by sensor: HE_FreeAcc_X ... RF_Gyr_Z
CHANNELS = [f"{s}_{sig}" for s in SENSORS for sig in SIGNALS]
N_CHANNELS = len(CHANNELS)                   # 24
N_SENSORS = len(SENSORS)                     # 4
SIGNALS_PER_SENSOR = len(SIGNALS)            # 6

SAMPLING_RATE = 100                          # Hz
CROP_MARGIN = 50                             # 0.5 s before first / after last step
WINDOW = 200                                 # 2 s windows
STRIDE = 100                                 # 50 % overlap

# Body graph for the proposed model (indexes into SENSORS).
# head - lower back, lower back - each foot, left foot - right foot
BODY_EDGES = [(0, 1), (1, 2), (1, 3), (2, 3)]

# ---------------------------------------------------------------- training
N_FOLDS = 5
SEED = 42
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-2
MAX_EPOCHS = 50
PATIENCE = 8              # stop if validation macro-F1 does not improve for this many epochs
VAL_FRACTION_FOLDS = 6    # ~1/6 of the training people are held back for validation

# Augmentation (training windows only)
AUG_SCALE = 0.1           # random scaling between 0.9 and 1.1
AUG_NOISE = 0.05          # Gaussian noise (on normalised data)

# Model size (kept small, similar to the base paper: 2 layers, 4 heads, size 64)
D_MODEL = 64
N_HEADS = 4
N_LAYERS = 2
DROPOUT = 0.1
