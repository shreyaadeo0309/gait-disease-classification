# Results

All models were trained and tested the same way: same data, same 5 subject-wise folds, same
settings (Colab T4 GPU). Every number is measured on **recordings of people the model never saw**,
given as mean ± standard deviation over the 5 folds.

> **How to read the ± values:** scores move about ± 0.05–0.08 from one fold to another. A difference
> between two models that is smaller than that is **not clearly meaningful**, so we call such models
> "about the same".

---

## 1. Main comparison (all models, Vanilla and the base paper)

| Model | Parameters | Accuracy | Precision | Recall | **Macro-F1** | vs Vanilla | vs Base paper |
|-------|-----------:|----------|-----------|--------|----------|-----------:|-----------:|
| Vanilla Transformer (reference) | 115 k | 0.526 ± 0.045 | 0.482 ± 0.043 | 0.479 ± 0.057 | 0.429 ± 0.051 | – | +0.120 |
| iTransformer | 113 k | 0.406 ± 0.087 | 0.384 ± 0.079 | 0.357 ± 0.094 | 0.326 ± 0.066 | −0.103 | +0.017 |
| Crossformer | 257 k | **0.568** ± 0.074 | **0.533** ± 0.022 | 0.480 ± 0.064 | **0.457** ± 0.063 | +0.029 | +0.148 |
| **Proposed (GAT + fusion)** | 281 k | 0.552 ± **0.024** | 0.460 ± 0.052 | **0.486** ± 0.085 | 0.449 ± 0.060 | +0.020 | +0.140 |
| Ablation: graph only | 127 k | 0.536 ± 0.050 | 0.463 ± 0.060 | 0.444 ± 0.073 | 0.430 ± 0.067 | +0.001 | +0.121 |
| Ablation: simple fusion | 240 k | 0.533 ± 0.060 | 0.447 ± 0.046 | 0.457 ± 0.090 | 0.420 ± 0.079 | −0.008 | +0.111 |
| Base paper (Wu et al. 2026, H-MTL) | 610 k | 0.436 | – | – | 0.309 | −0.120 | – |

Random guessing among 8 classes would give about 0.125 accuracy.

**In simple words**
- **All our models except iTransformer beat the base paper** by 0.11–0.15 macro-F1, and they are smaller.
- **Crossformer and the Proposed model are the two best, and they are tied** (0.457 vs 0.449; the gap
  is far inside the ± range).
- **The Proposed model is the most stable:** its accuracy changes only ± 0.024 between folds (the
  others: ± 0.045 to ± 0.087). It also has the **highest recall**, so it finds the largest share of
  each disease's patients.
- **Crossformer has the highest accuracy and precision.**
- **iTransformer is clearly the weakest:** it loses the timing inside a step, which seems to matter a lot.
- **About the gap to the base paper:** even our simplest model (Vanilla) is +0.12 above it. Our setup
  differs (one answer per whole recording, cropping to the walking part, 24 gravity-free channels,
  class-weighted loss, 5 folds instead of 10). So the base paper is a background reference, and the
  fair comparison is between our own models.

---

## 2. F1 for each disease

| Model | HS (healthy) | CVA (stroke) | PD | CIPN | RIL | KOA (knee) | HOA (hip) | ACL |
|-------|----|-----|----|------|-----|-----|-----|-----|
| Vanilla Transformer | 0.689 | 0.516 | 0.404 | 0.000 | 0.570 | 0.542 | 0.460 | 0.375 |
| iTransformer | 0.644 | 0.521 | 0.247 | 0.141 | 0.368 | 0.235 | 0.436 | 0.075 |
| Crossformer | **0.725** | **0.613** | **0.497** | **0.196** | **0.597** | 0.441 | **0.599** | 0.263 |
| **Proposed** | 0.706 | 0.558 | 0.413 | 0.151 | 0.566 | **0.651** | 0.482 | **0.396** |
| Ablation: graph only | 0.713 | 0.554 | 0.394 | 0.050 | 0.583 | 0.469 | 0.507 | 0.365 |
| Ablation: simple fusion | 0.687 | 0.553 | 0.434 | 0.070 | 0.572 | 0.566 | 0.394 | 0.350 |

Average F1 per group of diseases (simple average of the classes above):

| Model | Neurological (CVA, PD, CIPN, RIL) | Orthopedic (KOA, HOA, ACL) |
|-------|------|------|
| Vanilla Transformer | 0.373 | 0.459 |
| Crossformer | **0.476** | 0.434 |
| **Proposed** | 0.422 | **0.510** |

**In simple words**
- **The Proposed model is the best on knee osteoarthritis (0.651)**, far above Crossformer (0.441) and
  Vanilla (0.542). It is also **the best on ACL injury (0.396)**, the smallest class. On average it is
  **the best model for the orthopedic diseases** (0.510). These conditions change how the legs and the
  two feet move relative to each other, which is exactly what the body graph (left foot ↔ right foot ↔
  lower back) is built to see.
- **Crossformer is the best on the neurological diseases** (stroke, Parkinson's, CIPN, RIL) and on hip
  osteoarthritis.
- **Our design expectation was only partly right.** We expected the body graph to help with one-sided
  conditions (stroke, hip and knee osteoarthritis). It clearly helped with **knee**, but **not with
  stroke** (0.558 vs Crossformer's 0.613) and **not with hip** (0.482 vs 0.599). We report this honestly.
- **CIPN (chemotherapy-induced neuropathy) is the hardest disease for every model** (F1 0.00–0.20).
  Its walking changes are probably mild and look like other neurological groups or like healthy
  walking. Vanilla never got it right.
- **The fusion helps where the two branches disagree:** on knee osteoarthritis the full model (0.651)
  beats both the graph branch alone (0.469) and the simple fusion (0.566).
- **Caution:** small classes (ACL 11 people, HOA 15, KOA 18) have only 2–4 people per test fold, so
  their F1 values move a lot. Treat single-disease differences as indications, not proof.

---

## 3. Ablation studies (does each part of the Proposed model help?)

| Version | Macro-F1 | Accuracy |
|---|---|---|
| Graph branch only | 0.430 ± 0.067 | 0.536 ± 0.050 |
| Channel branch only (= iTransformer) | 0.326 ± 0.066 | 0.406 ± 0.087 |
| Both branches, simply glued together | 0.420 ± 0.079 | 0.533 ± 0.060 |
| **Full Proposed (cross-attention + gate)** | **0.449 ± 0.060** | **0.552 ± 0.024** |

1. The **body-graph branch is the strong part** (0.430, against 0.326 for the channel branch).
2. **Simply gluing the two branches together does not help** (0.420).
3. **Cross-attention and the gate make the combination work:** they give the best macro-F1 of all the
   versions, by far the most stable results, and the best knee-osteoarthritis score.
4. The macro-F1 gains are within the ± range (hints, not proof). The stability gain is the clearest effect.

---

## 4. Shortcut checks (sensor brand and age)

*To be added from `results/shortcut_checks.csv`.*

Why it matters: all orthopedic recordings (KOA, HOA, ACL) were made with XSens sensors and all stroke
recordings with TechnoConcept sensors. Healthy and ACL people are also younger. So a model could partly
learn the **brand** or the **age** instead of the disease. We dropped the gravity channels to reduce
the brand effect. The check compares accuracy per brand inside the classes that have both brands (HS,
PD, CIPN, RIL), and younger vs older people inside each class. The Proposed model is strongest on the
orthopedic classes, so this check matters especially for it.

---

## 5. Conclusion (so far)

- We compared four attention-based models under the same honest, subject-wise testing. Three of them
  beat the published base paper on the 8-disease task.
- Our **Proposed body-graph fusion model is tied overall with the strongest existing model
  (Crossformer)**. It is the **most stable** across groups of unseen people, has the **highest
  recall**, and is **clearly the best on knee osteoarthritis and on the orthopedic group**. Crossformer
  is better on the neurological diseases.
- The ablations show that the body graph is the useful branch, and that cross-attention and the gate
  are needed to combine the two branches well.
- **Limitations:**
  - All models overfit the training people quickly.
  - The validation group used for early stopping is small, so its score is noisy.
  - Small classes make per-disease scores uncertain.
  - The brand and age links in the dataset still need the shortcut check.
  - Our setup is not identical to the base paper's.

Figures (bar chart, confusion matrices) will be added in `results/` once they are downloaded from Drive.
