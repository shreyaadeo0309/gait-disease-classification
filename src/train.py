"""Train and test one model with 5-fold subject-wise cross-validation.

For each fold:
  * test people  = people in this fold (never seen in training)
  * training people = the other 4 folds; about 1/6 of them are held back for validation
  * Step 7: z-score normalisation using training windows only
  * Step 8: light augmentation (random scaling + noise) on training windows only
  * class-weighted cross-entropy + AdamW, early stopping on validation macro-F1
  * window probabilities are averaged into one prediction per recording

Run:  python src/train.py --model vanilla
      python src/train.py --model proposed --epochs 5 --folds 0     (quick try)
Folds that already finished are skipped (useful when Colab disconnects); use --restart to redo them.
Output: results/<model>/  (predictions per fold, metrics.json, best weights)
"""
import argparse
import json
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, TensorDataset

import config
from metrics import compute_metrics
from models import MODEL_NAMES, build_model


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def augment(x):
    """Step 8: small random scaling per channel + Gaussian noise."""
    scale = 1 + (torch.rand(x.shape[0], 1, x.shape[2], device=x.device) * 2 - 1) * config.AUG_SCALE
    return x * scale + torch.randn_like(x) * config.AUG_NOISE


@torch.no_grad()
def predict(model, X, device, batch_size=256):
    """Class probabilities for every window."""
    model.eval()
    probs = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i:i + batch_size]).to(device)
        probs.append(torch.softmax(model(xb), dim=1).cpu().numpy())
    return np.concatenate(probs)


def per_recording(window_probs, window_rec):
    """Average window probabilities -> one probability vector per recording."""
    recs = np.unique(window_rec)
    return recs, np.stack([window_probs[window_rec == r].mean(axis=0) for r in recs])


def split_and_normalise(fold, X, rec, recs):
    """Which windows are train / validation / test in this fold, and the z-scored data.

    Shared with explain.py, so the saved models see their data exactly as in training.
    """
    test_recs = recs.index[recs["fold"] == fold].to_numpy()
    train_val = recs[recs["fold"] != fold]

    # hold back some training PEOPLE for validation (stratified by class, grouped by person)
    splitter = StratifiedGroupKFold(n_splits=config.VAL_FRACTION_FOLDS, shuffle=True,
                                    random_state=config.SEED)
    tr_pos, va_pos = next(splitter.split(train_val, train_val["label"], train_val["subject"]))
    train_recs, val_recs = train_val.index[tr_pos].to_numpy(), train_val.index[va_pos].to_numpy()

    tr, va, te = np.isin(rec, train_recs), np.isin(rec, val_recs), np.isin(rec, test_recs)

    # Step 7: z-score with training statistics only
    mean = X[tr].mean(axis=(0, 1), keepdims=True)
    std = X[tr].std(axis=(0, 1), keepdims=True) + 1e-6
    Xn = ((X - mean) / std).astype(np.float32)
    return tr, va, te, Xn


def run_fold(model_name, fold, X, y, rec, recs, device, max_epochs):
    set_seed(config.SEED + fold)
    tr, va, te, Xn = split_and_normalise(fold, X, rec, recs)

    # class weights: rare classes (e.g. ACL) count more in the loss
    counts = np.bincount(y[tr], minlength=len(config.CLASSES)).astype(np.float32)
    weights = counts.sum() / (len(counts) * np.maximum(counts, 1))
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device))

    model = build_model(model_name).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE,
                                  weight_decay=config.WEIGHT_DECAY)
    loader = DataLoader(TensorDataset(torch.from_numpy(Xn[tr]), torch.from_numpy(y[tr])),
                        batch_size=config.BATCH_SIZE, shuffle=True)

    best_f1, best_state, bad_epochs = -1.0, None, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            xb, yb = augment(xb.to(device)), yb.to(device)
            optimiser.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimiser.step()
            total += loss.item() * len(xb)

        # validation at recording level
        v_ids, v_probs = per_recording(predict(model, Xn[va], device), rec[va])
        val_f1 = compute_metrics(recs.loc[v_ids, "label"].to_numpy(), v_probs.argmax(1))["macro_f1"]
        print(f"  fold {fold} epoch {epoch:2d}  loss {total / tr.sum():.4f}  val macro-F1 {val_f1:.3f}")

        if val_f1 > best_f1:
            best_f1, bad_epochs = val_f1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= config.PATIENCE:
                print("  early stopping")
                break

    # test on unseen people with the best version
    model.load_state_dict(best_state)
    t_ids, t_probs = per_recording(predict(model, Xn[te], device), rec[te])
    out = recs.loc[t_ids, ["rec_id", "subject", "label", "class", "sensor_brand", "age"]].copy()
    out["pred"] = t_probs.argmax(1)
    for i, c in enumerate(config.CLASSES):
        out[f"prob_{c}"] = t_probs[:, i]
    out["fold"] = fold
    return out, best_state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=MODEL_NAMES)
    parser.add_argument("--epochs", type=int, default=config.MAX_EPOCHS)
    parser.add_argument("--folds", type=int, nargs="*", default=list(range(config.N_FOLDS)))
    parser.add_argument("--restart", action="store_true",
                        help="train all folds again, even those already finished")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = np.load(config.PROCESSED_DIR / "windows.npz")
    X, y, rec = data["X"], data["y"], data["rec"]
    recs = pd.read_csv(config.PROCESSED_DIR / "recordings.csv")

    out_dir = config.RESULTS_DIR / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    n_params = sum(p.numel() for p in build_model(args.model).parameters())
    print(f"Model {args.model}: {n_params:,} parameters, device {device}")

    fold_metrics = []
    for fold in args.folds:
        start = time.time()
        pred_file = out_dir / f"fold{fold}_predictions.csv"
        if pred_file.exists() and not args.restart:
            # finished in an earlier session (e.g. Colab disconnected later) -> reuse it
            print(f"Fold {fold}: already done, loading saved predictions")
            preds = pd.read_csv(pred_file)
        else:
            preds, state = run_fold(args.model, fold, X, y, rec, recs, device, args.epochs)
            preds.to_csv(pred_file, index=False)
            torch.save(state, out_dir / f"fold{fold}_weights.pt")
        m = compute_metrics(preds["label"].to_numpy(), preds["pred"].to_numpy())
        m["fold"], m["minutes"] = fold, round((time.time() - start) / 60, 1)
        fold_metrics.append(m)
        print(f"Fold {fold}: accuracy {m['accuracy']:.3f}  macro-F1 {m['macro_f1']:.3f}")

    summary = {"model": args.model, "parameters": n_params, "folds": fold_metrics}
    for key in ("accuracy", "precision", "recall", "macro_f1"):
        vals = [m[key] for m in fold_metrics]
        summary[f"{key}_mean"], summary[f"{key}_std"] = float(np.mean(vals)), float(np.std(vals))
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n{args.model}: macro-F1 {summary['macro_f1_mean']:.3f} +/- {summary['macro_f1_std']:.3f}"
          f"   accuracy {summary['accuracy_mean']:.3f} +/- {summary['accuracy_std']:.3f}")


if __name__ == "__main__":
    main()
