"""All settings in one place."""
SEED = 42

# --- data sources (pinned to exact Hugging Face revisions) ---
TELEGRAM_URL = ("https://huggingface.co/datasets/kurumikz/telegram-corpus-russian-kazakh/"
                "resolve/87fc5537b54c2133981bb33c7d3b6279145736bb/telegram_data.txt")
TELEGRAM_SHA256 = "6b4b0e21a71fc9f1b360875a10c57437c73985f564aca7eb03aec1a62950334a"
GIS_URL = ("https://huggingface.co/datasets/kkenbbi/kazakh_reviews_2gis/"
           "resolve/7f56541fa4077aa99127dac746fa25e89f5bb7de/Reviews%20-%20Reviews.csv")
GIS_SHA256 = "fb7c70aa83eb17b6ecc9f36164e224c949dccff9a34d55db6f0d0471b452cdfd"

RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"          # full text, git-ignored, rebuilt by prepare_data.py
MANUAL_LABELS = "data/labeling/manual_labels.csv"
EXTRA_EXAMPLES = "data/extra_examples.csv"   # optional: your own rows (text,label), train only
SPLITS_FILE = "data/splits.csv"           # id, split, label ... (no text) - committed

# --- dataset building ---
MIN_CHARS, MAX_CHARS = 3, 1000
NEAR_DUP_THRESHOLD = 0.8                  # cosine similarity of char 3-gram TF-IDF
VAL_FRACTION, TEST_FRACTION = 0.15, 0.15

# --- model ---
MODEL_PATH = "models/profanity_model.joblib"
NGRAM_RANGE = (2, 5)
MIN_DF = 2
C_GRID = [1, 3, 10, 30, 100]
WINDOW_WORDS = 12        # long comments are scored in overlapping windows of 12 words
WINDOW_STEP = 6
RESULTS_DIR = "results"
