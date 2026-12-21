# Results

> Filled in as each model finishes (Colab T4 GPU). Precision and recall: see `results/comparison.csv` after running `compare.py`.
> `results/comparison.csv` here. All numbers are mean ± standard deviation over the
> 5 folds, measured on recordings of people the model never saw.

| Model | Accuracy | Precision | Recall | Macro-F1 |
|-------|----------|-----------|--------|----------|
| Vanilla Transformer | 0.526 ± 0.045 | | | 0.429 ± 0.051 |
| iTransformer | | | | |
| Crossformer | | | | |
| **Proposed** | | | | |
| Ablation: graph only | | | | |
| Ablation: simple fusion | | | | |
| Base paper (Wu et al. 2026) | 0.436 | – | – | 0.309 |

## Shortcut checks
(from `results/shortcut_checks.csv`)

## What we learned
(write after the experiments)
