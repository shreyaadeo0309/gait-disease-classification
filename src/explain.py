"""Explain the Proposed model: what does it look at for each disease?  (methodology step 9)

Uses the 5 saved Proposed models (results/proposed/fold*_weights.pt) - no training.
Each model is run on ITS OWN test people (people it never saw), and we collect:

  1. Graph attention (GAT): for every body part, how much it "listens" to each connected body part
     (head, lower back, left foot, right foot). Averaged over all test windows of each disease.
  2. Gate: a value between 0 and 1 for each recording.
       close to 1 = the model trusts the body-graph branch
       close to 0 = the model trusts the channel branch (iTransformer)

Output (results/):
  explain_graph_attention.png   one 4x4 heat map per disease
  explain_edges.csv             attention of each body connection, per disease
  explain_gate.csv / .png       average gate value per disease

Run:  python src/explain.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import config
from models import build_model
from train import split_and_normalise

BODY = ["Head", "Lower back", "Left foot", "Right foot"]


@torch.no_grad()
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = np.load(config.PROCESSED_DIR / "windows.npz")
    X, y, rec = data["X"], data["y"], data["rec"]
    recs = pd.read_csv(config.PROCESSED_DIR / "recordings.csv")
    n_cls = len(config.CLASSES)

    att_sum = np.zeros((n_cls, 4, 4))     # summed attention per disease
    att_count = np.zeros(n_cls)           # number of windows per disease
    gate_rows = []                        # one row per test recording

    for fold in range(config.N_FOLDS):
        weights = config.RESULTS_DIR / "proposed" / f"fold{fold}_weights.pt"
        if not weights.exists():
            print(f"Missing {weights} - train the proposed model first.")
            return
        model = build_model("proposed").to(device)
        model.load_state_dict(torch.load(weights, map_location=device))
        model.eval()

        _, _, te, Xn = split_and_normalise(fold, X, rec, recs)
        idx = np.where(te)[0]
        for start in range(0, len(idx), 256):
            batch = idx[start:start + 256]
            model(torch.from_numpy(Xn[batch]).to(device))

            # GAT attention: (windows * 20 time pieces, 4 nodes, 4 nodes, heads)
            alpha = model.graph.gat.last_attention.cpu().numpy()
            alpha = alpha.reshape(len(batch), -1, 4, 4, alpha.shape[-1]).mean(axis=(1, 4))  # (windows, 4, 4)
            gate = model.last_gate.cpu().numpy().mean(axis=1)                              # (windows,)
            for w, a, g in zip(batch, alpha, gate):
                att_sum[y[w]] += a
                att_count[y[w]] += 1
                gate_rows.append({"rec": rec[w], "label": y[w], "gate": g})
        print(f"fold {fold}: {len(idx)} test windows explained")

    att = att_sum / att_count[:, None, None]

    # 1. heat maps: row = body part that listens, column = body part it listens to
    fig, axes = plt.subplots(2, 4, figsize=(16, 8.5), gridspec_kw={"wspace": 0.08, "hspace": 0.45})
    for c, ax in enumerate(axes.flat):
        im = ax.imshow(att[c], cmap="Blues", vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                if att[c, i, j] > 0.001:
                    ax.text(j, i, f"{att[c, i, j]:.2f}", ha="center", va="center",
                            color="white" if att[c, i, j] > 0.5 else "black", fontsize=9)
        ax.set_xticks(range(4), BODY, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(4), BODY if c % 4 == 0 else [""] * 4, fontsize=8)
        ax.set_title(f"{config.CLASSES[c]} ({config.CLASS_NAMES[config.CLASSES[c]]})", fontsize=9)
    fig.suptitle("Graph attention of the Proposed model per disease\n"
                 "row = body part that listens, column = body part it listens to "
                 "(empty = not connected)")
    fig.colorbar(im, ax=axes, shrink=0.6)
    fig.savefig(config.RESULTS_DIR / "explain_graph_attention.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. table of the body connections (both directions + self) per disease
    rows = []
    for c in range(n_cls):
        row = {"class": config.CLASSES[c]}
        for i in range(4):
            for j in range(4):
                if att[c, i, j] > 0.001:
                    name = f"{BODY[i]} <- itself" if i == j else f"{BODY[i]} <- {BODY[j]}"
                    row[name] = round(float(att[c, i, j]), 3)
        rows.append(row)
    edges = pd.DataFrame(rows)
    edges.to_csv(config.RESULTS_DIR / "explain_edges.csv", index=False)

    # 3. gate per disease (average over recordings: first average windows of each recording)
    g = pd.DataFrame(gate_rows).groupby(["rec", "label"], as_index=False)["gate"].mean()
    gate = g.groupby("label")["gate"].agg(["mean", "std"]).reset_index()
    gate["class"] = [config.CLASSES[i] for i in gate["label"]]
    gate = gate[["class", "mean", "std"]].round(3)
    gate.to_csv(config.RESULTS_DIR / "explain_gate.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.bar(gate["class"], gate["mean"], yerr=gate["std"], color="#4C78A8", capsize=4)
    ax.axhline(0.5, color="grey", linestyle="--", linewidth=1)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Gate (1 = graph branch,\n0 = channel branch)")
    ax.set_title("Which branch the Proposed model trusts, per disease")
    fig.tight_layout()
    fig.savefig(config.RESULTS_DIR / "explain_gate.png", dpi=150)
    plt.close(fig)

    pd.set_option("display.width", 250)
    print("\n=== Graph attention per disease (row: body part <- the part it listens to) ===")
    print(edges.to_string(index=False))
    print("\n=== Gate per disease (1 = trusts body-graph branch, 0 = trusts channel branch) ===")
    print(gate.to_string(index=False))
    print(f"\nSaved explain_graph_attention.png, explain_edges.csv, explain_gate.csv/.png in {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
