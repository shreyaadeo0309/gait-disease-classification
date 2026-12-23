# Results

> Unfamiliar word? See the [word list](GLOSSARY.md). Short version of the whole project: [one page](PROJECT_IN_SIMPLE_WORDS.md).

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

## 2b. Which diseases get confused (confusion matrices)

Rows = the true disease, columns = what the model said. The diagonal shows the correct answers.
All 1,351 recordings, each tested once by a model that never saw that person.

| Proposed | Crossformer |
|---|---|
| ![Proposed](../results/confusion_proposed.png) | ![Crossformer](../results/confusion_crossformer.png) |

Other models: [Vanilla](../results/confusion_vanilla.png), [iTransformer](../results/confusion_itransformer.png),
[graph only](../results/confusion_ablation_graph_only.png), [simple fusion](../results/confusion_ablation_simple_fusion.png).

**What we see (both models show the same pattern):**
1. **Two separate "blocks".** The neurological diseases (CVA, PD, CIPN, RIL) are confused with *each other*, and the
   orthopedic ones (KOA, HOA, ACL) with *each other* and with healthy. But a neurological patient is almost **never**
   called orthopedic, and the other way round (the cells between the blocks are nearly all 0). Part of this is real (the
   groups walk differently), and part is the brand shortcut from section 4 (orthopedic = XSens only).
2. **Inside the neurological block, RIL is the "magnet".** It is the biggest class (398 recordings), so many PD (48),
   CIPN (36) and CVA (27) patients are called RIL. RIL itself is often called PD (67) or stroke (58).
3. **CIPN is spread everywhere:** only 13 of 98 are correct for the Proposed model; the rest go to RIL, PD and healthy.
4. **ACL patients are mostly called healthy** (Proposed 35 of 60, Crossformer 39 of 60). They are young and many walk
   almost normally (see the age check).
5. **Healthy people are recognised best** (Proposed 268 of 360, Crossformer 287 of 360), but errors spread over all
   diseases.
6. **Hip and knee osteoarthritis are mixed up.** This is where the two models differ:
   - Proposed: KOA 57 of 78 correct (best of all models), but it calls 26 hip patients "knee", so HOA drops to 27 of 74.
   - Crossformer: KOA only 28 of 78 correct, but HOA 47 of 74.
   - So part of our model's strong knee result comes from **predicting "knee" more often**, at the cost of hip.
     This is an honest trade-off, not a free gain. (Its KOA F1 is still clearly the best: 0.651 vs 0.441.)

**Overall comparison (macro-F1, red line = base paper):**

![Macro-F1 chart](../results/macro_f1_chart.png)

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

Why it matters: all orthopedic recordings (KOA, HOA, ACL) were made with XSens sensors and all stroke
recordings with TechnoConcept sensors. Healthy and ACL people are also younger. So a model could partly
learn the **brand** or the **age** instead of the disease. We dropped the gravity channels to reduce
the brand effect.

How the check works: inside one disease, we split the recordings into two groups (by brand, or by
younger / older than that class's median age) and compare how often the model is right in each group.
If a model only learned the disease, both groups should score about the same.

### 4a. Sensor brand (only classes recorded with both brands)

| Class | Brand | Recordings | Vanilla | Crossformer | Proposed |
|---|---|---:|---:|---:|---:|
| HS (healthy) | XSens | 261 | 0.759 | 0.854 | 0.843 |
| HS (healthy) | TechnoConcept | 99 | 0.485 | 0.646 | 0.485 |
| PD | XSens | 25 | 0.080 | 0.120 | 0.040 |
| PD | TechnoConcept | 135 | 0.489 | 0.519 | 0.548 |
| RIL | XSens | 66 | 0.697 | 0.682 | 0.697 |
| RIL | TechnoConcept | 327 | 0.520 | 0.529 | 0.502 |
| CIPN | XSens | 5 | 0.000 | 0.000 | 0.000 |
| CIPN | TechnoConcept | 93 | 0.000 | 0.226 | 0.140 |

**Result: there is a brand shortcut, in all models.**
- **Healthy people recorded with TechnoConcept** are recognised much less often (Proposed 0.485 vs
  0.843 with XSens). TechnoConcept is the brand of all stroke and most neurological recordings, so the
  models tend to call TechnoConcept-healthy people "sick".
- **Parkinson's patients recorded with XSens** are almost never recognised (0.04–0.12 vs about 0.5 with
  TechnoConcept). XSens is the brand of the orthopedic and most healthy recordings, so they get pushed
  towards those classes. This group is small (25 recordings, a few people), so the exact numbers are rough.
- RIL shows a smaller gap in the other direction (XSens slightly better).
- Dropping the gravity channels was **not enough** to remove the brand effect. The two brands probably
  differ in other ways too (noise level, internal filtering, how the sensor is fixed).
- **The Proposed model is not better than the others here.** On healthy people its brand gap (0.36) is the
  largest; Crossformer's is the smallest (0.21).

**What this means for the knee-osteoarthritis result:** KOA, HOA and ACL are all XSens, so brand cannot be
tested *inside* those classes. But brand alone cannot explain the KOA score: 261 healthy recordings and the
HOA and ACL recordings are XSens too, so the model still has to tell KOA apart from many other XSens
recordings. Brand may help it rule out stroke, though.

### 4b. Age (inside each class: younger vs older than the class median)

| Class (median age) | Group | Recordings | Vanilla | Crossformer | Proposed |
|---|---|---:|---:|---:|---:|
| HS (34) | younger | 189 | 0.778 | 0.857 | 0.857 |
| HS (34) | older | 171 | 0.579 | 0.731 | 0.620 |
| ACL (35) | younger | 31 | 0.290 | 0.161 | **0.000** |
| ACL (35) | older | 29 | 0.517 | 0.345 | 0.655 |
| KOA (68) | younger | 39 | 0.564 | 0.308 | 0.692 |
| KOA (68) | older | 39 | 0.590 | 0.410 | 0.769 |
| HOA (72) | younger | 38 | 0.447 | 0.605 | 0.316 |
| HOA (72) | older | 36 | 0.333 | 0.667 | 0.417 |
| PD (74) | younger | 85 | 0.529 | 0.682 | 0.565 |
| PD (74) | older | 75 | 0.307 | 0.200 | 0.360 |
| CVA (59) | younger | 66 | 0.682 | 0.652 | 0.576 |
| CVA (59) | older | 62 | 0.677 | 0.661 | 0.661 |
| RIL (62) | younger | 201 | 0.532 | 0.493 | 0.478 |
| RIL (62) | older | 187 | 0.561 | 0.631 | 0.610 |
| CIPN (63) | younger | 53 | 0.000 | 0.283 | 0.208 |
| CIPN (63) | older | 45 | 0.000 | 0.044 | 0.133 |

**Result: age has an effect too, but it is mixed.**
- **Older healthy people** are recognised less often in every model. Walking naturally changes with age,
  so older healthy walking looks more like a patient's. This is partly real biology, not only a shortcut.
- **Young ACL patients are never recognised by the Proposed model** (0.000), while older ACL patients are
  (0.655). Young ACL patients probably walk almost normally and look like the many young healthy people.
- **Older Parkinson's patients** are recognised less often by all models (they look like the other older
  neurological groups).
- **Knee osteoarthritis has no age problem for the Proposed model** (0.692 younger vs 0.769 older), which
  supports that its KOA result is real.
- Stroke (CVA) shows no age effect in any model.

### 4c. Summary of the shortcut checks
- All models partly rely on **sensor brand**, even after removing gravity. This is a property of the dataset
  (brand is mixed up with disease) that **no model in this study solves**, ours included. The base paper did not
  check this at all, so this check is one of our contributions.
- **Age** effects exist, but some are natural (older healthy walking) and some come from patients who walk
  almost normally (young ACL).
- A recording is easier to classify when it looks like the "typical" member of its class (typical brand,
  typical age), and harder when it looks like another class's typical member.
- Possible fixes for future work: normalise each brand separately, or train the model to ignore brand
  (adversarial training). Both need all models to be re-trained.
- Caution: some groups are small (PD-XSens 25 recordings, CIPN-XSens 5), and recordings of the same person
  are not independent, so exact values are rough.

---

## 5. Explaining the Proposed model (which body parts and which branch it uses)

We ran the 5 saved Proposed models on their own test people (no training) and recorded:
- **graph attention**: how much each body part "listens" to each body part it is connected to;
- **gate**: for each recording, 1 = trusts the body-graph branch, 0 = trusts the channel branch.

### 5a. Graph attention per disease

![Graph attention](../results/explain_graph_attention.png)

How to read it: each row is a body part, and its numbers show how it splits its attention over the parts
it is connected to (a row adds up to 1). The head is connected to itself and the lower back (2 parts),
the lower back to all 4, and each foot to the lower back, itself and the other foot (3 parts).

**Result: the attention is almost perfectly even.** Every body part splits its attention equally over its
neighbours: head 0.50 / 0.50, lower back about 0.25 each, feet about 0.33 each. This is the same for all
8 diseases. The largest differences are tiny:
- knee osteoarthritis: the head listens slightly more to the lower back (0.53 vs 0.47);
- ACL: the right foot listens slightly more to the lower back (0.35);
- ACL: the lower back listens slightly more to itself (0.27).

These are differences of 0.02–0.03, too small to call a real body-part pattern.

**What this means (in simple words):**
- The model did **not** learn to prefer some body connections over others. The graph attention behaves
  like a simple "average your neighbours" step.
- The graph branch still helps (graph only 0.430 vs channel only 0.326 macro-F1). So the useful part is
  the **body structure itself** (which sensors are linked, and knowing which sensor is which body part),
  not attention weights that change per disease.
- A likely reason: after the graph layer, our model joins all 4 body parts together into one vector
  (the "merge" step) and passes it to the time Transformer. That step can use every body part directly,
  so the model has no need to adjust the attention.

### 5b. Gate per disease

![Gate](../results/explain_gate.png)

**Result: the gate is about 0.52–0.54 for every disease** (spread about ± 0.03–0.04). The model uses both
branches almost equally, leaning very slightly towards the body-graph branch, and it does **not**
switch branches depending on the disease.

**What this means:** the gate acts like a fixed mix of about 53 % graph and 47 % channel, not as a
per-patient switch. The benefit of the full fusion seen in the ablations (better than simple gluing, much
more stable) is therefore more likely to come from the **cross-attention** step, where each branch reads
the other's findings, than from the gate.

### 5c. Honest comparison with what we planned
Our plan said the Proposed model "can explain decisions by body part (graph weights, gate values)" and
"adapts to each patient's recording (gate)". The experiment shows that **in practice it does neither in a
strong way**: the attention is even and the gate is nearly constant. We report this as a limitation.

Possible fixes for future work: start the attention with stronger initial values, add a small penalty that
pushes attention away from "perfectly even", remove the merge step so that the model must rely on the
graph attention, or explain the model with other tools (for example by hiding one sensor at a time and
measuring the drop in accuracy).

---

## 6. Conclusion

- We compared four attention-based models under the same honest, subject-wise testing. Three of them
  beat the published base paper on the 8-disease task.
- Our **Proposed body-graph fusion model is tied overall with the strongest existing model
  (Crossformer)**. It is the **most stable** across groups of unseen people, has the **highest
  recall**, and is **clearly the best on knee osteoarthritis and on the orthopedic group**. Crossformer
  is better on the neurological diseases. Part of its knee result comes from predicting "knee" more
  often, at the cost of hip osteoarthritis.
- The ablations show that the body graph is the useful branch, and that the full fusion (cross-attention
  + gate) is needed to combine the two branches well.
- The shortcut checks show that **all models partly use the sensor brand** (and some age effects), even
  after removing gravity. Our model is not immune. Its knee-osteoarthritis strength is not explained by
  brand or age alone.
- The explanation step shows that the graph attention stays **even** and the gate stays **nearly
  constant** (about 0.53) for every disease. So the benefit comes from the body structure and the
  cross-attention, not from disease-specific attention or branch switching. The promised "explanation
  by body part" is weak in practice.
- **Limitations:**
  - All models overfit the training people quickly.
  - The validation group used for early stopping is small, so its score is noisy.
  - Small classes make per-disease scores uncertain.
  - Sensor brand is mixed up with disease in the dataset, and the models partly use it.
  - Our setup is not identical to the base paper's.
  - The graph attention and gate do not give strong per-disease explanations.

Figures and result tables are in the `results/` folder (copied from Google Drive).
