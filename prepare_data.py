"""Build the labelled dataset and the train / validation / test splits.

    python prepare_data.py            # build data/processed/*.csv and data/splits.csv
    python prepare_data.py --review   # also write data/labeling/review_queue.csv
                                      # (ambiguous rows that still need a manual label)
"""
import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer

import config
from src.labeling import fold, has_ru_profanity, lexicon_hits
from src.lang import is_kazakh
from src.text_utils import preprocess, scrub_pii


def text_id(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def load_sources() -> pd.DataFrame:
    rows = []
    # 1) Telegram corpus: one message per line, mostly Russian -> keep Kazakh ones
    with open(os.path.join(config.RAW_DIR, "telegram_data.txt"), encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not (config.MIN_CHARS <= len(line) <= config.MAX_CHARS):
                continue
            strong, _ = lexicon_hits(line)
            if is_kazakh(line) or strong:
                rows.append((line, "telegram"))
    # 2) 2GIS reviews: real Kazakh reviews of places (all expected to be clean)
    gis = pd.read_csv(os.path.join(config.RAW_DIR, "reviews_2gis.csv"))
    rows += [(str(t).strip(), "2gis") for t in gis["text"].dropna()]

    # 3) optional hand-written examples added by the author (always go to TRAIN)
    if os.path.exists(config.EXTRA_EXAMPLES):
        extra = pd.read_csv(config.EXTRA_EXAMPLES)
        rows += [(str(t).strip(), "author_written") for t in extra["text"].dropna()]

    df = pd.DataFrame(rows, columns=["text", "source"])
    df = df[~df["text"].str.contains(r"\]\(|tg://|\*\*|__")]      # markdown = bot-generated messages
    df["text"] = df["text"].map(scrub_pii)                       # remove links, @handles, phones
    df = df[df["text"].str.count(r"[^\W\d_]") >= 3]              # must contain some letters
    df = df[~df["text"].str.contains("<url>|<user>")]            # bot lists / mentions of users
    df["dedup_key"] = df["text"].map(lambda t: "".join(ch for ch in fold(t) if ch.isalnum()))
    df = df.drop_duplicates("dedup_key").reset_index(drop=True)  # exact + trivial duplicates
    df["id"] = df["text"].map(text_id)
    return df


def add_labels(df: pd.DataFrame) -> pd.DataFrame:
    hits = df["text"].map(lexicon_hits)
    df["strong_hits"] = hits.map(lambda h: " ".join(sorted(set(h[0]))))
    df["ambiguous_hits"] = hits.map(lambda h: " ".join(sorted(set(h[1]))))
    df["has_ru_profanity"] = df["text"].map(has_ru_profanity).astype(int)

    df["label"] = (df["strong_hits"] != "").astype(int)
    df["label_source"] = np.where(df["label"] == 1, "lexicon_strong", "default_clean")

    if os.path.exists(config.MANUAL_LABELS):
        manual = pd.read_csv(config.MANUAL_LABELS, dtype={"id": str}).set_index("id")["label"]
        known = df["id"].isin(manual.index)
        df.loc[known, "label"] = df.loc[known, "id"].map(manual).astype(int)
        df.loc[known, "label_source"] = "manual"

    if os.path.exists(config.EXTRA_EXAMPLES):                    # labels given by the author
        extra = pd.read_csv(config.EXTRA_EXAMPLES)
        given = dict(zip(extra["text"].map(lambda t: text_id(scrub_pii(str(t).strip()))), extra["label"]))
        own = df["source"] == "author_written"
        df.loc[own, "label"] = df.loc[own, "id"].map(given).astype(int)
        df.loc[own, "label_source"] = "author_written"
    return df


def near_duplicate_groups(texts: pd.Series) -> np.ndarray:
    """Connected components of the 'cosine similarity >= threshold' graph."""
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 3), preprocessor=fold)
    x = vec.fit_transform(texts)
    sim = (x @ x.T).tocsr()
    sim.data = (sim.data >= config.NEAR_DUP_THRESHOLD).astype(np.int8)
    sim.eliminate_zeros()
    _, groups = connected_components(sim, directed=False)
    return groups


def split(df: pd.DataFrame) -> pd.DataFrame:
    """Hash-based split by near-duplicate GROUP, so a group never crosses splits.

    Each group is named after its smallest row id; sha1(seed + name) gives a
    pseudo-random number in [0, 1) that decides the split. The assignment
    depends only on the text, so fixing a label never moves a row.
    """
    df["group"] = near_duplicate_groups(df["text"])
    df["group"] = df.groupby("group")["id"].transform("min")

    def bucket(group_name: str) -> str:
        h = hashlib.sha1(f"{config.SEED}:{group_name}".encode()).hexdigest()
        u = int(h[:8], 16) / 0xFFFFFFFF
        if u < config.TEST_FRACTION:
            return "test"
        if u < config.TEST_FRACTION + config.VAL_FRACTION:
            return "val"
        return "train"

    df["split"] = df["group"].map(bucket)
    # hand-written examples (and their near-duplicates) never enter validation / test
    own_groups = df.loc[df["source"] == "author_written", "group"]
    df.loc[df["group"].isin(own_groups), "split"] = "train"
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--review", action="store_true")
    args = parser.parse_args()

    df = add_labels(load_sources())

    if args.review:
        todo = df[(df["ambiguous_hits"] != "") & (df["label_source"] != "manual")]
        todo[["id", "label", "strong_hits", "ambiguous_hits", "text"]].to_csv(
            "data/labeling/review_queue.csv", index=False)
        print(f"review queue: {len(todo)} rows -> data/labeling/review_queue.csv")

    df = split(df)
    os.makedirs(config.PROCESSED_DIR, exist_ok=True)
    cols = ["id", "text", "label", "source", "label_source", "has_ru_profanity", "group"]
    for name in ("train", "val", "test"):
        df.loc[df["split"] == name, cols].to_csv(f"{config.PROCESSED_DIR}/{name}.csv", index=False)
    df[["id", "split", "label", "source", "label_source", "has_ru_profanity", "group"]].to_csv(
        config.SPLITS_FILE, index=False)

    stats = {
        "seed": config.SEED,
        "total": int(len(df)),
        "class_distribution": {str(k): int(v) for k, v in df["label"].value_counts().sort_index().items()},
        "by_source": {s: {str(k): int(v) for k, v in g["label"].value_counts().sort_index().items()}
                      for s, g in df.groupby("source")},
        "label_source": {k: int(v) for k, v in df["label_source"].value_counts().items()},
        "russian_only_profanity_labelled_0": int(((df["has_ru_profanity"] == 1) & (df["label"] == 0)).sum()),
        "near_duplicate_groups_with_more_than_one_row": int((df["group"].value_counts() > 1).sum()),
        "splits": {name: {"rows": int((df["split"] == name).sum()),
                          "profane": int(((df["split"] == name) & (df["label"] == 1)).sum())}
                   for name in ("train", "val", "test")},
    }
    with open("data/dataset_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
