"""Trace one comment from raw text to prediction, step by step.

    python explain.py 'Мынау қотақ тауар екен'
    python explain.py                      # interactive

Prints every stage of the pipeline used by predict.py:
  1. raw text
  2. preprocessed text (src/text_utils.preprocess)
  3. windows (src/model.split_windows), for comments longer than 12 words
  4. for the highest-scoring window: the character n-grams that pushed the
     score up or down (TF-IDF value x logistic-regression weight)
  5. logit -> sigmoid probability -> comparison with the threshold -> label

Nothing here changes the model; it only reads the saved pipeline.
"""
import sys

import numpy as np

from src.model import load_model, split_windows


def explain(text: str, pipeline, threshold: float, top: int = 8):
    tfidf = pipeline.named_steps["tfidf"]
    clf = pipeline.named_steps["clf"]
    names = tfidf.get_feature_names_out()
    coef = clf.coef_[0]
    bias = float(clf.intercept_[0])

    print("=" * 70)
    print(f"1. raw text          : {text}")
    print(f"2. preprocessed      : {tfidf.preprocessor(text)}")

    windows = split_windows(text)
    probs = pipeline.predict_proba(windows)[:, 1]
    if len(windows) > 1:
        print(f"3. windows           : {len(windows)} (comment is longer than 12 words)")
        for i, (w, p) in enumerate(zip(windows, probs)):
            print(f"     [{i}] p={p:.3f} | {w}")
    else:
        print("3. windows           : 1 (short comment, scored as a whole)")

    best = int(np.argmax(probs))
    vec = tfidf.transform([windows[best]])            # sparse row, L2-normalised
    idx = vec.indices
    contrib = vec.data * coef[idx]                    # each n-gram's share of the logit
    order = np.argsort(contrib)
    n_known = len(idx)
    print(f"4. n-grams known from training in this window: {n_known}"
          " (n-grams never seen in training are ignored)")
    print("   strongest push towards PROFANITY:")
    for j in order[::-1][:top]:
        if contrib[j] <= 0:
            break
        print(f"     {names[idx[j]]!r:10} tfidf={vec.data[j]:.3f} x weight={coef[idx[j]]:+.2f} = {contrib[j]:+.3f}")
    print("   strongest push towards CLEAN:")
    for j in order[:top // 2]:
        if contrib[j] >= 0:
            break
        print(f"     {names[idx[j]]!r:10} tfidf={vec.data[j]:.3f} x weight={coef[idx[j]]:+.2f} = {contrib[j]:+.3f}")

    logit = float(contrib.sum() + bias)
    prob = 1 / (1 + np.exp(-logit))
    label = int(prob >= threshold)
    print(f"5. logit = sum of contributions {contrib.sum():+.3f} + bias {bias:+.3f} = {logit:+.3f}")
    print(f"   probability = sigmoid(logit) = {prob:.3f}  (max over windows)")
    print(f"   {prob:.3f} {'>=' if label else '<'} threshold {threshold:.3f}  ->  label = {label}"
          f"  ({'Kazakh profanity present' if label else 'no Kazakh profanity'})")


def main():
    pipeline, threshold = load_model()
    if len(sys.argv) > 1:
        for text in sys.argv[1:]:
            explain(text, pipeline, threshold)
        return
    print("Type a comment and press Enter (empty line to quit).")
    while True:
        try:
            text = input("> ").strip()
        except EOFError:
            break
        if not text:
            break
        explain(text, pipeline, threshold)


if __name__ == "__main__":
    main()
