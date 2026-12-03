"""Evaluate the saved model on the held-out TEST split (run once, after training).

    python evaluate.py

Writes to results/:
  test_metrics.json       precision / recall / F1 of the profanity class, confusion matrix
  confusion_matrix.png
  test_predictions.csv    id, true label, prediction, probability for every test row
  test_errors.csv         the misclassified rows with their text
  top_ngrams.txt          character n-grams with the largest positive / negative weights
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

import config
from src.model import load_model, score


def main():
    pipeline, threshold = load_model()
    test = pd.read_csv(f"{config.PROCESSED_DIR}/test.csv", dtype={"id": str})
    test["probability"] = score(pipeline, test["text"])
    test["prediction"] = (test["probability"] >= threshold).astype(int)

    y, pred = test["label"], test["prediction"]
    precision, recall, f1, _ = precision_recall_fscore_support(y, pred, average="binary", pos_label=1)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()

    ru_only = test[(test["has_ru_profanity"] == 1) & (test["label"] == 0)]
    gis = test[test["source"] == "2gis"]
    metrics = {
        "test_rows": int(len(test)),
        "test_profane_rows": int(y.sum()),
        "threshold": threshold,
        "precision_profanity": round(float(precision), 4),
        "recall_profanity": round(float(recall), 4),
        "f1_profanity": round(float(f1), 4),
        "accuracy": round(float((y == pred).mean()), 4),
        "confusion_matrix": {"true_negative": int(tn), "false_positive": int(fp),
                             "false_negative": int(fn), "true_positive": int(tp)},
        "subsets": {
            "russian_only_profanity_rows": int(len(ru_only)),
            "russian_only_profanity_flagged": int(ru_only["prediction"].sum()),
            "2gis_review_rows": int(len(gis)),
            "2gis_review_flagged": int(gis["prediction"].sum()),
        },
    }
    with open(f"{config.RESULTS_DIR}/test_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))

    # confusion matrix picture
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    cm = np.array([[tn, fp], [fn, tp]])
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center", fontsize=16,
                color="white" if v > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["0 clean", "1 profanity"])
    ax.set_yticks([0, 1], ["0 clean", "1 profanity"])
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"Test set (n={len(test)})")
    fig.tight_layout()
    fig.savefig(f"{config.RESULTS_DIR}/confusion_matrix.png", dpi=150)

    test[["id", "source", "label", "prediction", "probability"]].round(4).to_csv(
        f"{config.RESULTS_DIR}/test_predictions.csv", index=False)
    errors = test[y != pred].sort_values("probability", ascending=False)
    errors[["id", "label", "prediction", "probability", "text"]].round(3).to_csv(
        f"{config.RESULTS_DIR}/test_errors.csv", index=False)
    print(f"\n{len(errors)} errors:")
    for r in errors.itertuples():
        kind = "FALSE POSITIVE" if r.prediction == 1 else "FALSE NEGATIVE"
        print(f"  {kind} p={r.probability:.2f} | {r.text[:140]}")

    # which character n-grams drive the decision
    names = np.array(pipeline.named_steps["tfidf"].get_feature_names_out())
    coef = pipeline.named_steps["clf"].coef_[0]
    order = np.argsort(coef)
    with open(f"{config.RESULTS_DIR}/top_ngrams.txt", "w", encoding="utf-8") as f:
        f.write("n-grams pushing towards PROFANITY (weight):\n")
        f.writelines(f"  {names[i]!r:12} {coef[i]:+.2f}\n" for i in order[::-1][:40])
        f.write("\nn-grams pushing towards CLEAN (weight):\n")
        f.writelines(f"  {names[i]!r:12} {coef[i]:+.2f}\n" for i in order[:20])


if __name__ == "__main__":
    main()
