# How to run the project

There are two ways: **Google Colab** (free GPU, recommended for training) or **your own laptop**
(fine for looking at data and quick tests; training on CPU is slow).

---

## 1. Download the dataset (once)

1. Open <https://doi.org/10.6084/m9.figshare.28806086> (figshare).
2. Download the files and unzip them.
3. Put everything inside the folder `data/raw/` of this project, so that you have something like:

```
data/raw/healthy/...  data/raw/neuro/...  data/raw/ortho/...
```

The code searches all sub-folders for files ending in `processed_data.txt` and the matching
`_meta.json`, so the exact folder names do not matter.

On our laptop the dataset is unzipped at `src/dataset/dataset/data/`; if `data/raw/` does not
exist, the code uses that folder automatically.

> The data is **not** uploaded to GitHub (licence does not allow it, and `.gitignore` blocks `data/`).

---

## 2a. Run on Google Colab (recommended)

1. Upload the dataset **zip** to your Google Drive (anywhere). The notebook finds it and unzips it onto Colab's fast disk.
2. Open `notebooks/run_on_colab.ipynb` in Colab (File → Open notebook → GitHub tab → this repo).
3. Runtime → Change runtime type → **T4 GPU**.
4. Run the cells from top to bottom. Results are saved to your Drive.

## 2b. Run on your laptop

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

---

## 3. The commands, in order

| Step | Command | What it does |
|------|---------|--------------|
| 0 | `python src/inspect_data.py` | Prints class counts, brands, missing values. Changes nothing. |
| 1-6 | `python src/preprocess.py` | Creates `data/processed/windows.npz` and `recordings.csv`. |
| Train | `python src/train.py --model vanilla` | 5 folds, saves results in `results/vanilla/`. |
| Train | `python src/train.py --model itransformer` | |
| Train | `python src/train.py --model crossformer` | |
| Train | `python src/train.py --model proposed` | |
| Ablation | `python src/train.py --model ablation_graph_only` | |
| Ablation | `python src/train.py --model ablation_simple_fusion` | |
| Compare | `python src/compare.py` | Table + confusion matrices + shortcut checks in `results/`. |
| Explain | `python src/explain.py` | Graph attention and gate of the Proposed model per disease. |

Quick try (1 fold, 3 epochs): `python src/train.py --model proposed --folds 0 --epochs 3`

---

## 4. Check the code works without the real data

```powershell
python tests/test_models.py
```

and a full end-to-end run on a tiny fake dataset:

```powershell
python tests/make_fake_data.py fake_data/raw
$env:GAIT_RAW_DIR="fake_data/raw"; $env:GAIT_PROCESSED_DIR="fake_data/processed"; $env:GAIT_RESULTS_DIR="fake_data/results"
python src/preprocess.py
python src/train.py --model proposed --epochs 2
python src/compare.py
```
