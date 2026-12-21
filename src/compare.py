"""Compare all trained models with each other, with the Vanilla Transformer and with the base paper.

Produces (in results/):
  comparison.csv        main table: accuracy, precision, recall, macro-F1 (mean ± std over 5 folds),
                        plus the difference in macro-F1 against Vanilla and against the base paper
  per_class_f1.csv      F1 for each disease, for each model (which diseases does a model help?)
  macro_f1_chart.png    bar chart of macro-F1 per model, with the base paper as a dashed line
  confusion_<model>.png which diseases get mixed up
  shortcut_checks.csv   simple checks that a model does not rely on sensor brand or age:
                          * brand: for classes recorded with BOTH brands, compare accuracy per brand
                          * age:   inside each class, compare accuracy for younger vs older people
                        a big gap suggests the model uses the shortcut

Run:  python src/compare.py
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, f1_score

import config
from models import MODEL_NAMES

PRETTY = {
    "vanilla": "Vanilla Transformer",
    "itransformer": "iTransformer",
    "crossformer": "Crossformer",
    "proposed": "Proposed (GAT + fusion)",
    "ablation_graph_only": "Ablation: graph only",
    "ablation_simple_fusion": "Ablation: simple fusion",
}
BASE_F1, BASE_ACC = 0.309, 0.436     # Wu et al. 2026, 8-class task, as reported in the paper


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
                    rows.append({"model": name, "class": cls,
                                 "check": f"age {label} (median {median:.0f})",
                                 "n": len(p), "accuracy": round(p["correct"].mean(), 3)})
    return rows


def main():
    table, per_class, checks, f1_means, f1_stds = [], [], [], [], []
    vanilla_f1 = None
    for name in MODEL_NAMES:
        metrics_file = config.RESULTS_DIR / name / "metrics.json"
        if not metrics_file.exists():
            continue
        m = json.loads(metrics_file.read_text())
        if name == "vanilla":
            vanilla_f1 = m["macro_f1_mean"]
        row = {"model": PRETTY[name], "parameters": m["parameters"]}
        for k in ("accuracy", "precision", "recall", "macro_f1"):
            row[k] = f"{m[k + '_mean']:.3f} ± {m[k + '_std']:.3f}"
        row["macro_f1_vs_vanilla"] = (f"{m['macro_f1_mean'] - vanilla_f1:+.3f}"
                                      if vanilla_f1 is not None else "-")
        row["macro_f1_vs_base_paper"] = f"{m['macro_f1_mean'] - BASE_F1:+.3f}"
        table.append(row)
        f1_means.append((PRETTY[name], m["macro_f1_mean"]))
        f1_stds.append(m["macro_f1_std"])

        preds = load_predictions(name)
        scores = f1_score(preds["label"], preds["pred"], labels=range(len(config.CLASSES)),
                          average=None, zero_division=0)
        per_class.append({"model": PRETTY[name], **{c: round(s, 3) for c, s in zip(config.CLASSES, scores)}})

        cm = confusion_matrix(preds["label"], preds["pred"], labels=range(len(config.CLASSES)))
        fig, ax = plt.subplots(figsize=(7, 6))
        ConfusionMatrixDisplay(cm, display_labels=config.CLASSES).plot(ax=ax, cmap="Blues",
                                                                        colorbar=False)
        ax.set_title(f"{PRETTY[name]} - unseen people, all folds")
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        fig.tight_layout()
        fig.savefig(config.RESULTS_DIR / f"confusion_{name}.png", dpi=150)
        plt.close(fig)
        checks += shortcut_checks(name, preds)

    if not table:
        print("No results yet. Train a model first: python src/train.py --model vanilla")
        return

    table.append({"model": "Base paper (Wu et al. 2026, H-MTL)", "parameters": 610000,
                  "accuracy": f"{BASE_ACC:.3f}", "precision": "-", "recall": "-",
                  "macro_f1": f"{BASE_F1:.3f}",
                  "macro_f1_vs_vanilla": f"{BASE_F1 - vanilla_f1:+.3f}" if vanilla_f1 else "-",
                  "macro_f1_vs_base_paper": "0"})
    df = pd.DataFrame(table)
    df.to_csv(config.RESULTS_DIR / "comparison.csv", index=False)
    pc = pd.DataFrame(per_class)
    pc.to_csv(config.RESULTS_DIR / "per_class_f1.csv", index=False)
    pd.DataFrame(checks).to_csv(config.RESULTS_DIR / "shortcut_checks.csv", index=False)

    # bar chart of macro-F1 with error bars, base paper as a dashed line
    fig, ax = plt.subplots(figsize=(8, 4.5))
    names = [n for n, _ in f1_means]
    ax.barh(names, [v for _, v in f1_means], xerr=f1_stds, color="#4C78A8", capsize=4)
    ax.axvline(BASE_F1, color="#E45756", linestyle="--", label=f"Base paper ({BASE_F1})")
    for i, (_, v) in enumerate(f1_means):
        ax.text(v + f1_stds[i] + 0.015, i, f"{v:.3f}", va="center")
    ax.invert_yaxis()
    ax.set_xlabel("Macro-F1 (mean ± std over 5 folds, unseen people)")
    ax.set_xlim(0, max(0.6, max(v for _, v in f1_means) + max(f1_stds) + 0.12))
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "macro_f1_chart.png", dpi=150)
    plt.close(fig)

    pd.set_option("display.width", 200)
    print("=== Main comparison ===")
    print(df.to_string(index=False))
    print("\n=== F1 per disease ===")
    print(pc.to_string(index=False))
    print("\nNote: differences smaller than the ± values (about 0.05) are not clearly meaningful.")
    print(f"Saved comparison.csv, per_class_f1.csv, shortcut_checks.csv, macro_f1_chart.png "
          f"and confusion matrices in {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
