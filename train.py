"""Train the classifier: character n-gram TF-IDF + logistic regression.

    python train.py

* The TF-IDF vocabulary is fitted on the TRAINING split only.
* The regularisation strength C and the decision threshold are chosen on the
  VALIDATION split. The test split is not touched here.
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import Pipeline

import config
from src.model import score
from src.text_utils import preprocess


def build_pipeline(C: float) -> Pipeline:
    return Pipeline([
        # text -> sparse vector of character n-gram weights
        ("tfidf", TfidfVectorizer(
            preprocessor=preprocess,          # lowercase, NFKC, squeeze repeats
            analyzer="char_wb",               # n-grams inside word boundaries
            ngram_range=config.NGRAM_RANGE,   # 2..5 characters
            min_df=config.MIN_DF,             # drop n-grams seen in < 2 training comments
            sublinear_tf=True,                # 1 + log(tf): repeating a word 10x != 10x weight
        )),
        # vector -> probability of "contains Kazakh profanity"
        ("clf", LogisticRegression(
            C=C,
            class_weight="balanced",          # profanity is the minority class (~9%)
            max_iter=5000,
            random_state=config.SEED,
        )),
    ])


def best_f1_threshold(y_true, prob):
    """Threshold that maximises F1 of the profanity class."""
    precision, recall, thresholds = precision_recall_curve(y_true, prob)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    i = int(np.argmax(f1[:-1]))               # last point has no threshold
    return float(thresholds[i]), float(f1[i]), float(precision[i]), float(recall[i])


def main():
    train = pd.read_csv(f"{config.PROCESSED_DIR}/train.csv")
    val = pd.read_csv(f"{config.PROCESSED_DIR}/val.csv")

    runs = []
    for C in config.C_GRID:
        model = build_pipeline(C).fit(train["text"], train["label"])
        prob = score(model, val["text"])
        threshold, f1, p, r = best_f1_threshold(val["label"], prob)
        runs.append({"C": C, "val_average_precision": float(average_precision_score(val["label"], prob)),
                     "val_best_f1": f1, "val_precision": p, "val_recall": r, "threshold": threshold})
        print(runs[-1])

    # model selection: highest validation F1 (ties -> smaller C = stronger regularisation)
    best = max(runs, key=lambda r: (round(r["val_best_f1"], 4), -r["C"]))
    model = build_pipeline(best["C"]).fit(train["text"], train["label"])

    os.makedirs(os.path.dirname(config.MODEL_PATH), exist_ok=True)
    joblib.dump({"pipeline": model, "threshold": best["threshold"]}, config.MODEL_PATH)

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    summary = {
        "seed": config.SEED,
        "train_rows": int(len(train)), "val_rows": int(len(val)),
        "ngram_range": config.NGRAM_RANGE, "min_df": config.MIN_DF,
        "vocabulary_size": int(len(model.named_steps["tfidf"].vocabulary_)),
        "grid": runs, "selected": best,
    }
    with open(f"{config.RESULTS_DIR}/validation_selection.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nselected C={best['C']} threshold={best['threshold']:.3f} "
          f"(val F1={best['val_best_f1']:.3f}) -> {config.MODEL_PATH}")


if __name__ == "__main__":
    main()
