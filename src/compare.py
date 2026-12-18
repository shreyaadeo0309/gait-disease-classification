"""Collect results of all trained models into one table + confusion matrices.

Also runs simple shortcut checks (objective 5):
  * sensor brand : for classes recorded with BOTH brands, is accuracy very different
                   between brands? A big gap suggests the model uses the brand.
  * age          : inside each class, is accuracy very different for younger vs older
                   people? A big gap suggests the model uses age.

Run:  python src/compare.py
Output: results/comparison.csv, results/confusion_<model>.png, results/shortcut_checks.csv
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

import config
from models import MODEL_NAMES

BASE_PAPER = {"model": "Base paper (Wu et al. 2026, H-MTL)", "accuracy": "0.436",
              "macro_f1": "0.309", "precision": "-", "recall": "-"}


def load_predictions(name):
    files = sorted((config.RESULTS_DIR / name).glob("fold*_predictions.csv"))
    return pd.concat([pd.read_csv(f) for f in files]) if files else None


def shortcut_checks(name, preds):
    rows = []
    preds = preds.assign(correct=preds["label"] == preds["pred"])
    for cls, part in preds.groupby("class"):
        if part["sensor_brand"].nunique() > 1:
            for brand, p in part.groupby("sensor_brand"):
                rows.append({"model": name, "class": cls, "check": f"brand={brand}",
                             "n": len(p), "accuracy": round(p["correct"].mean(), 3)})
        if part["age"].notna().sum() > 4:
            median = part["age"].median()
            for label, p in (("younger", part[part["age"] <= median]),
                             ("older", part[part["age"] > median])):
                if len(p):
                    rows.append({"model": name, "class": cls, "check": f"age {label} (median {median:.0f})",
                                 "n": len(p), "accuracy": round(p["correct"].mean(), 3)})
    return rows


def main():
    table, checks = [], []
    for name in MODEL_NAMES:
        metrics_file = config.RESULTS_DIR / name / "metrics.json"
        if not metrics_file.exists():
            continue
        m = json.loads(metrics_file.read_text())
        table.append({"model": name, "parameters": m["parameters"],
                      **{k: f"{m[k + '_mean']:.3f} ± {m[k + '_std']:.3f}"
                         for k in ("accuracy", "precision", "recall", "macro_f1")}})

        preds = load_predictions(name)
        cm = confusion_matrix(preds["label"], preds["pred"], labels=range(len(config.CLASSES)))
        fig, ax = plt.subplots(figsize=(7, 6))
        ConfusionMatrixDisplay(cm, display_labels=config.CLASSES).plot(ax=ax, cmap="Blues",
                                                                        colorbar=False)
        ax.set_title(f"{name} - recordings of unseen people (all folds)")
        fig.tight_layout()
        fig.savefig(config.RESULTS_DIR / f"confusion_{name}.png", dpi=150)
        plt.close(fig)
        checks += shortcut_checks(name, preds)

    if not table:
        print("No results yet. Train a model first: python src/train.py --model vanilla")
        return
    table.append(BASE_PAPER)
    df = pd.DataFrame(table)
    df.to_csv(config.RESULTS_DIR / "comparison.csv", index=False)
    pd.DataFrame(checks).to_csv(config.RESULTS_DIR / "shortcut_checks.csv", index=False)
    print(df.to_string(index=False))
    print("\nSaved comparison.csv, shortcut_checks.csv and confusion matrices in results/")


if __name__ == "__main__":
    main()
