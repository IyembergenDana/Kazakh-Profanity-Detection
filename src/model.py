"""Scoring helpers shared by training, evaluation and prediction."""
import joblib
import numpy as np

import config


def split_windows(text: str):
    """Split a long comment into overlapping windows of words.

    TF-IDF vectors are length-normalised, so one swear word inside a 300-word
    review would be diluted. Scoring windows and taking the maximum keeps a
    single profane word visible. Short comments (<= WINDOW_WORDS) stay whole.
    """
    words = str(text).split()
    if len(words) <= config.WINDOW_WORDS:
        return [str(text)]
    last_start = len(words) - config.WINDOW_WORDS
    starts = list(range(0, last_start, config.WINDOW_STEP)) + [last_start]
    return [" ".join(words[s:s + config.WINDOW_WORDS]) for s in starts]


def score(pipeline, texts) -> np.ndarray:
    """Probability of the profanity class for each text (max over its windows)."""
    windows, owner = [], []
    for i, text in enumerate(texts):
        for w in split_windows(text):
            windows.append(w)
            owner.append(i)
    prob = pipeline.predict_proba(windows)[:, 1]
    out = np.zeros(len(owner) and owner[-1] + 1)
    np.maximum.at(out, owner, prob)
    return out


def load_model(path: str = config.MODEL_PATH):
    saved = joblib.load(path)
    return saved["pipeline"], saved["threshold"]


def predict(text: str, pipeline=None, threshold=None):
    """Return (label, probability) for one comment. label 1 = Kazakh profanity present."""
    if pipeline is None:
        pipeline, threshold = load_model()
    prob = float(score(pipeline, [text])[0])
    return int(prob >= threshold), prob
