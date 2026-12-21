# Results

> Filled in as each model finishes (Colab T4 GPU). Precision and recall: see `results/comparison.csv` after running `compare.py`.
> All numbers are mean ± standard deviation over the
> 5 folds, measured on recordings of people the model never saw.

| Model | Accuracy | Precision | Recall | Macro-F1 |
|-------|----------|-----------|--------|----------|
| Vanilla Transformer | 0.526 ± 0.045 | | | 0.429 ± 0.051 |
| iTransformer | 0.406 ± 0.087 | | | 0.326 ± 0.066 |
| Crossformer | 0.568 ± 0.074 | | | 0.457 ± 0.063 |
| **Proposed** | 0.552 ± 0.024 | | | 0.449 ± 0.060 |
| Ablation: graph only | 0.536 ± 0.050 | | | 0.430 ± 0.067 |
| Ablation: simple fusion | 0.533 ± 0.060 | | | 0.420 ± 0.079 |
| Base paper (Wu et al. 2026) | 0.436 | – | – | 0.309 |

## Shortcut checks
(from `results/shortcut_checks.csv`)

## What we learned
(write after the experiments)
