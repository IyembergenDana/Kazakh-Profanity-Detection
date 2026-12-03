"""Text preprocessing shared by training and inference.

The same `preprocess` function is applied to every comment before it reaches
the TF-IDF vectorizer, so a comment is treated identically at train and
prediction time. Nothing here is learned from data.
"""
import re
import unicodedata

URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
HANDLE_RE = re.compile(r"@\w{3,}")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d[\s\-()]?){10,12}(?!\d)")
REPEAT_RE = re.compile(r"(.)\1{2,}", re.DOTALL)
SPACE_RE = re.compile(r"\s+")

# Kazakh is written in both Cyrillic and Latin. Latin letters are mapped to
# Cyrillic so that "kotakbas" and "котакбас" produce the same character n-grams.
LATIN_DIGRAPHS = [("shch", "щ"), ("sh", "ш"), ("ch", "ч"), ("zh", "ж"), ("kh", "х"),
                  ("gh", "ғ"), ("ya", "я"), ("yu", "ю"), ("ts", "ц")]
LATIN_LETTERS = str.maketrans({
    "a": "а", "b": "б", "c": "с", "d": "д", "e": "е", "f": "ф", "g": "г", "h": "х", "i": "и",
    "j": "ж", "k": "к", "l": "л", "m": "м", "n": "н", "o": "о", "p": "п", "q": "к", "r": "р",
    "s": "с", "t": "т", "u": "у", "v": "в", "w": "у", "x": "х", "y": "ы", "z": "з"})


def latin_to_cyrillic(text: str) -> str:
    for latin, cyr in LATIN_DIGRAPHS:
        text = text.replace(latin, cyr)
    return text.translate(LATIN_LETTERS)


def scrub_pii(text: str) -> str:
    """Replace contact details with placeholders (used when building the dataset)."""
    text = URL_RE.sub("<url>", text)
    text = EMAIL_RE.sub("<email>", text)
    text = HANDLE_RE.sub("<user>", text)
    text = PHONE_RE.sub("<phone>", text)
    return text


def preprocess(text: str) -> str:
    """Light normalisation used as model input.

    1. Unicode NFKC  - unifies look-alike / full-width characters.
    2. Lowercase     - "ҚОТАҚ" and "қотақ" become the same string.
    3. Squeeze runs  - a character repeated 3+ times is cut to 2 ("бляяяя" -> "бляя").
    4. Latin -> Cyrillic transliteration ("qotaq" -> "котак").
    5. Collapse whitespace (newlines, tabs, multiple spaces) to one space.

    Punctuation, digits, emoji and masking symbols such as "*" are KEPT on
    purpose: "қ*тақ" or "с1г" carry signal for a character n-gram model.
    """
    text = unicodedata.normalize("NFKC", str(text))
    text = text.lower()
    text = REPEAT_RE.sub(r"\1\1", text)
    text = latin_to_cyrillic(text)
    text = SPACE_RE.sub(" ", text).strip()
    return text
