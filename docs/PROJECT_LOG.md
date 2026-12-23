# Project log (diary)

> Unfamiliar word? See the [word list](GLOSSARY.md). Short version of the whole project: [one page](PROJECT_IN_SIMPLE_WORDS.md).

A simple record of what we did, why, and what we found. Newest entry at the bottom.

---

## 18 Dec 2026 — Project start

### What we read
- `finalyearproj_problemstat_obj_methodology.pdf` — problem, objectives, preprocessing, methodology.
- `finalyearproj_dataset_model_basepaper_doc.pdf` — dataset details, base paper, models, novelty.

### The project in one paragraph
4 motion sensors (head, lower back, left foot, right foot) record people walking 10 m, turning
and walking back. From these signals we want to tell which of 8 conditions a person has
(healthy, stroke, Parkinson's, 2 neuropathies, knee/hip arthritis, ACL injury). The best
published score is low (macro-F1 0.309), mainly because diseases look alike, some classes have
very few people, and existing models ignore how body parts move *together*. Our idea: model the
body as a small graph (GAT) and combine it with a channel-relation view (iTransformer).

### Research we did
- **Dataset file format** (from the dataset paper, PMC12546693):
  - Hosted on figshare: doi 10.6084/m9.figshare.28806086 (7 files per recording, 1,356 recordings).
  - Folders: `healthy / ortho / neuro` → cohort → patient → trial.
  - We use `COH_#_##_processed_data.txt` (all 4 sensors, already filtered and aligned) and
    `COH_#_##_meta.json` (labels).
  - Column names look like `HE_FreeAcc_X`, `LB_Gyr_Z` (sensor prefix HE/LB/LF/RF).
  - Useful metadata keys: `subject`, `age`, `sensor` (brand), `pathologyKey`,
    `leftGaitEvents` / `rightGaitEvents` (each step as [toe-off, heel-strike] in samples),
    `uturnBoundaries`.
  - The class code is also the start of every file name (HS, CVA, PD, CIPN, RIL, KOA, HOA, ACL),
    so we take the label from the file name.
  - Not stated in the paper: the column separator. Our loader detects it automatically.
- Crossformer was designed for forecasting; for classification we keep only its encoder
  (two-stage attention) and average the tokens.
- GAT is written by hand (about 30 lines) instead of installing PyTorch Geometric — our graph has
  only 4 nodes, so this is simpler and works on Colab with no extra installs.

### What we built
| File | Purpose |
|------|---------|
| `src/config.py` | All settings in one place (window 200, stride 100, 5 folds, lr 0.001 …) |
| `src/inspect_data.py` | Step 0: counts, brands, missing values, dead sensors |
| `src/preprocess.py` | Steps 1–6 → `windows.npz` + `recordings.csv` |
| `src/train.py` | 5-fold training/testing; steps 7–8 (z-score, augmentation) inside each fold |
| `src/compare.py` | Comparison table, confusion matrices, brand/age shortcut checks |
| `src/models/*` | Vanilla Transformer, iTransformer, Crossformer, Proposed (+ ablations) |
| `tests/*` | Model shape test + fake dataset for an end-to-end test |
| `notebooks/run_on_colab.ipynb` | Run everything on Colab's free GPU |

### Decisions (and why)
- **Label from file name** — every file starts with the class code; simple and reliable.
- **Order of cleaning** — first keep only the 24 channels, then check for a dead sensor, then drop
  empty rows. This way an empty *acceleration-with-gravity* column we don't use cannot
  wrongly remove a recording.
- **Very short recordings** (< 2 s after cropping) are padded with zeros to one window, so no
  person is lost.
- **Validation people** — about 1/6 of the training people of each fold, picked per class.
  Early stopping looks at their macro-F1.
- **Recording-level result** — the window probabilities of one recording are averaged, then the
  highest class is the prediction. All reported scores are per recording.
- **GitHub** — code and documents are on GitHub; the dataset is NOT (licence forbids sharing).

### Testing (before we have the real data)
- `tests/test_models.py`: all 6 models take a (batch, 200, 24) input and give 8 class scores.
  Sizes: Vanilla 115k, iTransformer 113k, Crossformer 257k, Proposed 281k parameters
  (all smaller than the base paper's 0.61 M).
- Full run on a fake dataset (96 random recordings in the real file format): inspect →
  preprocess → train all models → compare all worked. The dead-sensor recordings were dropped
  and no person appeared in two folds. (Scores on fake data mean nothing.)

### Real dataset added
- The dataset was unzipped at `src/dataset/dataset/` (with its own `README.md` and `quick_start/`
  loader). The code uses `src/dataset/dataset/data/` automatically when `data/raw/` does not exist.
- The dataset's own loader reads files with `sep='\t'`, so the separator is **tab** — our reader now
  uses tab directly.
- The signal files are never uploaded to GitHub (`.gitignore` blocks every folder named `data/`).

### Step 0 on the real data (`inspect_data.py`) — matches the PDFs exactly
- 1,356 recordings, 260 people; per class: HS 73/360, CVA 49/128, PD 24/160, CIPN 19/98,
  RIL 51/398, KOA 18/78, HOA 15/74, ACL 11/60 (people/recordings).
- 419 recordings have empty rows at the end. 5 recordings (RIL_12_1 … RIL_12_5) have an empty head sensor.
- Sensor brand names in the files: `MTw Awinda XSens` and `TechnoConcept`.
- Brand vs class: ACL, KOA, HOA = only XSens; CVA = only TechnoConcept; HS, PD, CIPN, RIL have both.
  So the brand shortcut check can only be done on HS, PD, CIPN and RIL.

### Steps 1–6 on the real data (`preprocess.py`)
- 5 faulty recordings dropped → **1,351 recordings, 32,975 windows** (PDF says 32,986: 11 windows
  difference, less than 0.1 %, probably a small difference in how the crop edges are rounded).
- Every recording gives at least 8 windows (median 21). No person appears in two folds.
- Each test fold has about 270 recordings with every class present (e.g. 12 ACL recordings per fold).

### First real training check (laptop CPU)
- Proposed model, fold 0 only, **1 epoch**: validation macro-F1 0.488, test macro-F1 0.419,
  accuracy 0.509 (base paper: 0.309 / 0.436).
- This was only a check that training works on the real data. One fold and one epoch is
  **not a result**. Real results need all 5 folds with full training (on Colab).

### Next steps
1. Train the Vanilla Transformer first and check it is close to the base paper (≈ 0.31).
2. Train the other models and ablations (Colab GPU), then `compare.py`.
3. Fill in `docs/RESULTS.md`.

### GitHub
- Private repository: https://github.com/shreyaadeo0309/gait-disease-classification
- Contains code, documents and the two project brief PDFs (24 files). No dataset files.
- To work on another computer or Colab: `git clone` the repo, then put the dataset in `data/raw/`.

## 21 Dec 2026 — Colab setup
- The dataset was uploaded to Google Drive as one zip (uploading thousands of small files is very slow).
- The notebook now finds the zip in Drive and unzips it onto Colab's own disk (fast). Preprocessed data and results are saved in Drive, so preprocessing runs only once.

## Vanilla Transformer result (model 1, Colab GPU, all 5 folds)
- **macro-F1 0.429 ± 0.051, accuracy 0.526 ± 0.045** (per recording, people never seen in training).
- Base paper: macro-F1 0.309, accuracy 0.436. Our reference model is about 0.12 macro-F1 higher.
- Why this matters: the plan was that the Vanilla Transformer should land *close to* the base paper,
  to show our pipeline is sound. It is higher instead, so we must explain the gap honestly.
- Things we checked that rule out data leakage: folds are split by person (the code stops with an
  error if any person is in two folds), z-score uses training people only, validation people come
  from the training folds only.
- Likely reasons for the gap (our setup differs from the base paper's):
  1. We give one answer per **recording** (averaging about 24 windows); the base paper may score
     single windows, which is harder.
  2. We crop away standing still and keep only gravity-free acceleration + rotation (24 channels).
  3. Class-weighted loss and early stopping on macro-F1.
  4. 5 folds instead of 10.
- Consequence: the fair comparison is between **our own models**, all run through this same
  pipeline. The base paper number stays in the table as background, not as the main competitor.
- Next: iTransformer, Crossformer, Proposed, then the ablations.

## Making the rest of the training easier
- **Resume:** `train.py` now skips folds that already finished (their predictions are in Drive).
  If Colab disconnects in the middle of a model, running it again only trains the missing folds.
- **One cell for everything:** the Colab notebook has a cell that trains every model that is not
  finished yet (iTransformer → Crossformer → Proposed → 2 ablations) and then runs the comparison.
- **Bigger comparison** (`compare.py`):
  - main table with accuracy, precision, recall, macro-F1, and the macro-F1 difference vs
    **Vanilla** and vs the **base paper**;
  - F1 for each disease (`per_class_f1.csv`), to see if the proposed model helps one-sided
    conditions like stroke, hip and knee arthritis, as we expect;
  - a bar chart `macro_f1_chart.png` with the base paper as a dashed line;
  - confusion matrices and the brand / age shortcut checks.
- Tested on the fake dataset: resuming, comparison and chart all work.

## iTransformer result (model 2, all 5 folds)
- **macro-F1 0.326 ± 0.066, accuracy 0.406 ± 0.087.**
- 0.10 lower than Vanilla (0.429) and close to the base paper (0.309). Its folds also vary more
  (± 0.066 / ± 0.087).
- Why it is lower: iTransformer squeezes each channel's whole 2 s signal into one token, so it loses
  the **timing inside a step** (when the heel strikes, when the foot swings). Our PDF predicted exactly
  this weakness ("iTransformer: learns timing within a step: No"). Gait diseases seem to show up
  strongly in that timing, which Vanilla keeps.
- What it means for our model: the channel branch on its own is weak. In the proposed model it is
  joined with the graph branch, which keeps timing (20 time pieces of 0.1 s). The learned gate can
  give the channel branch less weight if it helps less. The ablations will show whether adding it
  still helps.

## Crossformer result (model 3, all 5 folds)
- **macro-F1 0.457 ± 0.063, accuracy 0.568 ± 0.074** — best so far.
- vs Vanilla (0.429): +0.028. vs base paper (0.309): +0.148.
- Careful: +0.028 is **smaller than the fold-to-fold spread** (about ± 0.06), so Crossformer and
  Vanilla are "about the same, Crossformer slightly ahead", not clearly better.
- Why it does well: it keeps timing (0.2 s segments inside each channel) **and** lets channels talk
  to each other. That fits the pattern so far: models that keep timing (Vanilla, Crossformer) beat the
  one that loses it (iTransformer, 0.326).
- This is the score the proposed model has to beat (it is the "strongest rival" in our plan).

## Proposed model result (model 4, all 5 folds)
- **macro-F1 0.449 ± 0.060, accuracy 0.552 ± 0.024.**
- vs Crossformer (0.457): −0.008. vs Vanilla (0.429): +0.020. vs base paper (0.309): +0.140.
- Honest reading: the proposed model is **on par with Crossformer** (the best existing model), not
  better overall. The gap (−0.008) is far smaller than the fold spread (± 0.06), so the two are
  effectively tied. It is slightly ahead of Vanilla and well ahead of iTransformer and the base paper.
- One clear plus: its accuracy is the **most stable across folds** (± 0.024, vs ± 0.045 to ± 0.087 for
  the others). It behaves more consistently on different groups of unseen people.
- We do **not** tune the proposed model further on its own. That would be unfair, because the other
  models were not tuned either (same settings for all, as our methodology says).
- Still to check: F1 per disease (does it help stroke / hip / knee, as designed?), the ablations
  (does each part help?), and the gate / graph weights for explanation.

## Ablation: simple fusion (both branches, no cross-attention, no gate)
- **macro-F1 0.420 ± 0.079, accuracy 0.533 ± 0.060.**
- Full proposed model: 0.449 ± 0.060 / 0.552 ± 0.024 → removing cross-attention and the gate costs
  **−0.029 macro-F1** and makes results **less stable** (accuracy spread ± 0.060 vs ± 0.024).
- Honest reading: the direction supports our fusion design (the smart fusion beats simply gluing
  the branches together), but −0.029 is within the fold spread, so it is a hint, not proof.
- The clearer effect is on stability: the cross-attention + gate makes the model behave more
  consistently across different groups of unseen people.

## Ablation: graph branch only (GAT + temporal Transformer, no channel branch, no fusion)
- **macro-F1 0.430 ± 0.067, accuracy 0.536 ± 0.050.**

### All ablations together (parts of the proposed model)
| Version | Macro-F1 | Accuracy |
|---|---|---|
| Graph branch only | 0.430 ± 0.067 | 0.536 ± 0.050 |
| Channel branch only (= iTransformer) | 0.326 ± 0.066 | 0.406 ± 0.087 |
| Both, simply glued (no cross-attention, no gate) | 0.420 ± 0.079 | 0.533 ± 0.060 |
| **Full proposed (cross-attention + gate)** | **0.449 ± 0.060** | **0.552 ± 0.024** |

What we learn (in simple words):
1. **The body graph is the strong part.** Graph only (0.430) is far better than channel only (0.326).
2. **Just gluing the two branches together does not help** (0.420, about the same as graph only).
   The weak channel branch adds noise.
3. **The smart fusion is what makes the combination work:** with cross-attention and the gate the
   model is the best version (0.449) and by far the most stable (accuracy ± 0.024). The gate can
   lean on the graph branch and use the channel branch only where it helps.
4. Caution: the macro-F1 gaps (+0.019 to +0.029) are inside the fold spread, so they are hints; the
   stability gain is the clearest effect.

### What the training logs show (all models)
- **Overfitting:** training loss falls to about 0.02–0.05 within ~10 epochs, while validation
  macro-F1 stops improving after a few epochs. The models memorise the training people.
- **Noisy validation:** validation macro-F1 jumps by up to ±0.1 from one epoch to the next, and it
  often differs a lot from the test score (e.g. graph only, fold 3: validation 0.60, test 0.37).
  Reason: the validation group is small (about 1/6 of the training people, only 1–3 people for
  small classes like ACL or HOA), so early stopping picks the "best" epoch from a noisy signal.
- This affects **all models in the same way**, so the comparison stays fair. But it probably holds
  every model back (they all end near 0.43–0.46) and makes the ± spreads large.
- Possible improvement for later (must be applied to **all** models and all re-run): stronger
  regularisation (more dropout / augmentation) and a steadier stopping rule. Listed as a limitation.

## Comparison problem and fix
- The first comparison in Colab ran with an **old copy of the code** (commit e8d42e6), so it had no
  per-disease F1, no "vs Vanilla / vs base paper" columns and no bar chart. Training results were fine.
- Fix: `git pull` in Colab, then run `compare.py` again (no retraining needed: it only reads the saved
  predictions). The notebook's comparison cells now always `git pull` first.
- Precision and recall from that run (mean ± std over 5 folds):
  Vanilla 0.482 ± 0.043 / 0.479 ± 0.057, iTransformer 0.384 ± 0.079 / 0.357 ± 0.094,
  Crossformer 0.533 ± 0.022 / 0.480 ± 0.064, Proposed 0.460 ± 0.052 / 0.486 ± 0.085,
  Graph only 0.463 ± 0.060 / 0.444 ± 0.073, Simple fusion 0.447 ± 0.046 / 0.457 ± 0.090.
- Note: the proposed model has the **highest recall** (0.486): it finds the most of each disease's
  patients on average, while Crossformer has the highest precision (0.533).

## Full comparison done (with the newest code)
- Re-ran `compare.py` in Colab after `git pull`. No retraining.
- Main finding per disease: the Proposed model is clearly the **best on knee osteoarthritis (F1 0.651
  vs 0.441 for Crossformer)** and on ACL, and the best on the orthopedic group on average (0.510).
  Crossformer is the best on the neurological group (0.476).
- Our design guess was only partly right: the body graph helped knee osteoarthritis, but not stroke
  or hip osteoarthritis.
- CIPN is the hardest class for every model (F1 0.00–0.20).
- Full write-up in `docs/RESULTS.md`. Still missing: the shortcut checks (brand/age) and the figures.

## Shortcut checks (objective 5)
- First try printed an empty table: my cell filtered on long model names, but the file stores short
  names (`vanilla`, `proposed`). Fixed the cell; nothing was wrong with the results.
- **Brand:** all models partly use the sensor brand. Healthy people recorded with TechnoConcept (the
  brand of all stroke recordings) are recognised far less often (Proposed 0.485 vs 0.843 with XSens).
  Parkinson's patients recorded with XSens (the orthopedic brand) are almost never recognised.
  Dropping gravity channels was not enough. Our model is not better than the others here.
- **Age:** older healthy people and young ACL patients are harder (they look like other classes).
  Knee osteoarthritis shows no age problem for our model, which supports that its KOA result is real.
- Written up in `docs/RESULTS.md` section 4. Future fix: per-brand normalisation or adversarial
  training (would need all models re-trained).

## Figures and confusion matrices
- Copied the downloaded files (bar chart, 6 confusion matrices, per-disease F1, shortcut checks) from
  Downloads into `results/` and added them to GitHub (no model weights).
- Confusion matrices show two blocks: neurological diseases are confused with each other (RIL is the
  "magnet"), orthopedic diseases with each other and with healthy, and the two blocks almost never mix
  (partly real, partly the brand shortcut).
- ACL patients are mostly called healthy. CIPN is spread everywhere.
- Honest trade-off: our model's strong knee-OA score comes partly from predicting "knee" more often,
  so it calls 26 hip patients "knee" (HOA correct 27/74 vs 47/74 for Crossformer).
- Results summary and chart added to the README.

## Explanation script (methodology step 9)
- New `src/explain.py`: loads the 5 saved Proposed models (no training) and runs each on its own
  test people. It collects:
  - **graph attention**: for each body part, how much it listens to each connected body part,
    averaged per disease → 8 heat maps (`explain_graph_attention.png`, `explain_edges.csv`);
  - **gate**: per recording, 1 = trusts the body-graph branch, 0 = trusts the channel branch →
    average per disease (`explain_gate.csv`, `explain_gate.png`).
- `train.py` now shares its split + normalisation code (`split_and_normalise`) with `explain.py`, so the
  models see their test data exactly as in training. Training behaviour is unchanged.
- Tested on the fake dataset (works; values are flat there, as expected after 2 epochs on random data).
- Added a cell at the end of the Colab notebook.

## 23 Dec 2026 — Explanation results (methodology step 9)
- Ran the explanation cell in Colab; copied `explain_graph_attention.png` and `explain_gate.png` into `results/`.
- **Graph attention is almost perfectly even** for every disease (head 0.50/0.50, lower back ~0.25 each,
  feet ~0.33 each). Biggest differences are only 0.02–0.03 (e.g. knee OA: head → lower back 0.53).
  The model did not learn to prefer some body connections. The graph helps through its **structure**,
  not through attention weights. Likely reason: the merge step after the graph layer sees all 4 body parts
  directly, so the attention has no reason to change.
- **Gate is about 0.52–0.54 for every disease:** a fixed mix (slightly more graph), not a per-patient
  switch. The fusion benefit seen in the ablations probably comes from cross-attention.
- Honest outcome: the planned "explain decisions by body part" and "adapts to each patient (gate)"
  are weak in practice. Recorded as a limitation with ideas for future work.
- **All experiments in the methodology are now finished.** Next: paperwork (report, slides).

## Keeping the documents simple
- Checked the docs: sentences were simple, but technical words (fold, gate, macro-F1, ablation,
  cross-attention …) were used often without one place that explains them.
- Added `docs/GLOSSARY.md` (every technical word in plain language) and
  `docs/PROJECT_IN_SIMPLE_WORDS.md` (the whole project on one page). Linked from the README and the
  top of every document.
