"""How the decision threshold trades precision against recall.

    python threshold_analysis.py

Uses the VALIDATION split (where the threshold was chosen) and the saved
model; it does not retrain anything and does not touch the test labels.
Writes to results/:
  pr_curve_validation.png      precision-recall curve with the chosen threshold
  threshold_table.csv          precision / recall / F1 / FP / FN for several thresholds

This supports the moderation discussion in README section 5: a lower
threshold catches more profanity (fewer false negatives) at the cost of
more false alarms, and changing it needs no retraining.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

import config
from src.model import load_model, score

TABLE_THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def row(y, prob, t):
    pred = prob >= t
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return {"threshold": round(t, 3), "precision": round(p, 3), "recall": round(r, 3),
            "f1": round(f1, 3), "false_positives": fp, "false_negatives": fn}


def main():
    pipeline, threshold = load_model()
    val = pd.read_csv(f"{config.PROCESSED_DIR}/val.csv")
    y = val["label"].to_numpy()
    prob = score(pipeline, val["text"])

    table = pd.DataFrame([row(y, prob, t) for t in sorted(TABLE_THRESHOLDS + [threshold])])
    table["chosen"] = np.isclose(table["threshold"], round(threshold, 3))
    table.to_csv(f"{config.RESULTS_DIR}/threshold_table.csv", index=False)
    print(f"validation split: {len(val)} rows, {int(y.sum())} profane\n")
    print(table.to_string(index=False))

    precision, recall, _ = precision_recall_curve(y, prob)
    chosen = row(y, prob, threshold)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(recall, precision, lw=2)
    ax.scatter([chosen["recall"]], [chosen["precision"]], color="crimson", zorder=3,
               label=f"chosen threshold {threshold:.3f}\nP={chosen['precision']:.3f} R={chosen['recall']:.3f}")
    ax.set_xlabel("recall (share of profane comments caught)")
    ax.set_ylabel("precision (share of flags that are correct)")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_title(f"Validation precision-recall (n={len(val)})")
    ax.legend(loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{config.RESULTS_DIR}/pr_curve_validation.png", dpi=150)
    print(f"\nsaved {config.RESULTS_DIR}/pr_curve_validation.png and threshold_table.csv")


if __name__ == "__main__":
    main()
