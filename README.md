# Gait disease classification from wearable sensors

Final-year project. We look at how people walk (recorded by 4 small motion sensors on the
head, lower back and both feet) and try to tell **which of 8 conditions** they have:

| Code | Condition |
|------|-----------|
| HS   | Healthy |
| CVA  | Stroke |
| PD   | Parkinson's disease |
| CIPN | Chemotherapy-induced neuropathy |
| RIL  | Radiation-induced leukoencephalopathy |
| KOA  | Knee osteoarthritis |
| HOA  | Hip osteoarthritis |
| ACL  | ACL injury |

The published result on this task (base paper, Wu et al. 2026) is a macro-F1 of only **0.309**.
We compare four attention-based models, including our own **GAT + temporal Transformer
fused with iTransformer**, which knows how the body parts are connected.

## Models

1. **Vanilla Transformer** – reference, reads one time step at a time (like the base paper)
2. **iTransformer** – each sensor channel is one token
3. **Crossformer** – attention over time, then over sensors
4. **Proposed** – body-graph branch (GAT + Transformer) + channel branch (iTransformer),
   joined by cross-attention and a learned gate

Plus ablations: graph branch only, and both branches joined without cross-attention/gate.

## Results (5-fold, people never seen in training)

| Model | Accuracy | Macro-F1 |
|-------|----------|----------|
| Vanilla Transformer | 0.526 ± 0.045 | 0.429 ± 0.051 |
| iTransformer | 0.406 ± 0.087 | 0.326 ± 0.066 |
| Crossformer | 0.568 ± 0.074 | 0.457 ± 0.063 |
| **Proposed (GAT + fusion)** | 0.552 ± 0.024 | 0.449 ± 0.060 |
| Base paper (Wu et al. 2026) | 0.436 | 0.309 |

![Macro-F1 of all models](results/macro_f1_chart.png)

In short: the proposed model is tied with Crossformer overall, is the most stable, and is the best on
knee osteoarthritis and the orthopedic group. All models partly rely on sensor brand (a dataset issue).
Full analysis: [docs/RESULTS.md](docs/RESULTS.md).

## Project layout

```
src/
  config.py            all settings (one place, same for every model)
  data_utils.py        find and read dataset files
  inspect_data.py      step 0: look at the data
  preprocess.py        steps 1-6: clean, crop, 24 channels, 2 s windows, 5 folds
  train.py             train + test one model on 5 folds (steps 7-8 inside)
  metrics.py           accuracy, precision, recall, macro-F1
  compare.py           comparison table, confusion matrices, shortcut checks
  explain.py           which body connections / branch the proposed model uses per disease
  models/              the 4 models
tests/                 quick checks with fake data
notebooks/             Google Colab notebook to run everything on a free GPU
docs/                  simple-language project documents
```

## Quick start

See **[docs/HOW_TO_RUN.md](docs/HOW_TO_RUN.md)**. In short:

```bash
pip install -r requirements.txt
python src/inspect_data.py
python src/preprocess.py
python src/train.py --model vanilla      # then itransformer, crossformer, proposed, ...
python src/compare.py
```

## Documents

- **[docs/PROJECT_IN_SIMPLE_WORDS.md](docs/PROJECT_IN_SIMPLE_WORDS.md) – the whole project on one page (start here)**
- [docs/GLOSSARY.md](docs/GLOSSARY.md) – what every technical word means
- [docs/PROJECT_LOG.md](docs/PROJECT_LOG.md) – diary of everything we did, in simple words
- [docs/HOW_TO_RUN.md](docs/HOW_TO_RUN.md) – step-by-step instructions
- [docs/MODELS_EXPLAINED.md](docs/MODELS_EXPLAINED.md) – how each model works, simply
- [docs/RESULTS.md](docs/RESULTS.md) – results table (filled in after training)

## Data

Voisard C. et al. *A Dataset of Clinical Gait Signals with Wearable Sensors from Healthy,
Neurological, and Orthopedic Cohorts.* Scientific Data 12, 1674 (2025).
Data: [figshare 10.6084/m9.figshare.28806086](https://doi.org/10.6084/m9.figshare.28806086).
The licence (CC BY-NC-ND 4.0) does not allow re-sharing, so the data is **not** in this repository.

## Base paper

Wu P. et al. *Hierarchical multi-task learning for comprehensive gait assessment using wearable
inertial sensors.* npj Digital Medicine 9, 890 (2026). doi:10.1038/s41746-026-02988-6
