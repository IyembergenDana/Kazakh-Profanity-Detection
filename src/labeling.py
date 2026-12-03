"""Rule-based first pass of the labelling (see README, "Labelling rules").

Every comment gets one of three outcomes:
  * STRONG match     -> label 1 automatically (unambiguous Kazakh obscene stem)
  * AMBIGUOUS match  -> sent to manual review (data/labeling/manual_labels.csv)
  * no match         -> label 0 (unless corrected by manual review)

The lexicon is used ONLY to create labels. The classifier never sees it.
"""
import re

# --- folding used only for lexicon matching (heavier than model preprocessing) ---
LATIN_TO_CYR = str.maketrans("aeopcxyki", "аеорсхукі")
FOLD = str.maketrans({"қ": "к", "ғ": "г", "ң": "н", "ә": "а", "ө": "о",
                      "ұ": "у", "ү": "у", "і": "и", "һ": "х", "ё": "е"})
TOKEN_RE = re.compile(r"[^\W\d_]+(?:[*@#$]+[^\W\d_]*)*|[*]+[^\W\d_]+", re.UNICODE)


def fold(text: str) -> str:
    """Lowercase, squeeze repeated letters, map Kazakh letters to plain Cyrillic."""
    text = text.lower()
    # Latin look-alikes inside Cyrillic words ("кoтaк" typed with Latin o/a)
    text = re.sub(r"[^\W\d_]+", lambda m: m.group(0).translate(LATIN_TO_CYR)
                  if re.search(r"[а-яәіңғүұқөһ]", m.group(0)) else m.group(0), text)
    text = re.sub(r"(.)\1+", r"\1", text)
    return text.translate(FOLD)


# Patterns are written for FOLDED text (қ->к, ө->о, і->и ...).
STRONG = {
    # penis; also қотақбас, қотағым, kotak, qotaq, кутак
    "qotaq": r"\w*[кх][оу]та[кг]\w*|\w*qota[qkg]\w*|\bkota[kg]\w*",
    # obscene verb "сігу" in inflected forms (сігейін, сігіл, сіккен, сгиін, сіктір ...),
    # optionally glued to its object: шешеңсігейін, анаңсгин, амысігейін
    "sigu": (r"\b(?:(?:шеше|ана|ене|аке|апа|амы|кот)\w{0,6})?"
             r"си?г(?:е[йи]?[иы]?н|[еи]м\w{0,3}|[иы]л\w*|[иы]п|[иы]н|[иы][иы]н|[иы]с\w*|ет\w*|ед\w*|йн|еин|е[йи]ик|т[иы])\b"
             r"|\bсик(?:кен|ен|т[иы]\w*|[иы]с\w*|пе\w*|ил\w*|се|син)\b|\w+сикен\b|\bсыкт[ыи]р\w*"
             r"|\b(?:шеше|ана|ене|аке)\w{0,6}сыг\w+"
             r"|\bсиге\s?(?:сал|ал)\w*|\w+сиг[иы]лген\b"),
    # female genitals in unambiguous forms
    "am": (r"\bамш[иы][кг]\w*|\bамшелек\w*|\bамы[нң](?:ды|а|ан|нан|ди)?\b|\bамбас(?:тар|ты|ка)?\b"
           r"|\bам\s?(?:кот|котак|бас|жала\w*)\b"),
    # "your mother's ..." formulas
    "sheshen": (r"\bшеше\w*\s?(?:амы\w*|си?г\w+|сыг\w+|аузы\w*)|\bаке\w*\s(?:аузы\w*|котак\w*)"
                ),
    # whore
    "jalep": r"\bжалеп\w*|\bсалдак[ыи]\w*",
    # testicles
    "tasaq": r"\bта[сш]а[кг](?:ты|[ыи]м\w*|[ыи]н\w*|тар\w*|)\b",
}

AMBIGUOUS = {
    "kot": r"\bкот\b|\w+кот\b|\bкот[иы]\b|\bкот(?:[иыу]н|[иыу]н\w+|[иыу]м\w*|ке|ен\w*|ты|тен|тер\w*|ак|бас\w*|лек\w*)\b",
    "boq": r"\bбок\b|\bбок(?:ты|тын|ка|тан|пен|тар|ым|ын|ты\w+|мурын\w*|бас\w*)\b|\bboq\w*|\bbok\b",
    "am": r"\bам\b|\bамы\w*|\bамд\w*",
    "sheshen": r"\bшешен\w*|\bшеше[ий]н\w*",
    "sig_other": r"\bс[иы]?г\w*|\bс[иы]к\w*|\bsi[gk]\w*",
    "qanshyq": r"\w*канш[ыи]к\w*",
    "tysh": r"\bтыш\w*|\bси(?:ед[иы]|ип|иик|ген|ет[иы]н)\b|\bатек\w*",
    "latin": r"\bshes\w*|\bam\b|\bkot\w*|\bjalep\w*|\bzhalep\w*|\bsgi\w*",
    # a letter-run with a masking symbol inside it: қ*тақ, с*гейін, к@тақ
    "masked": r"[^\W\d_]+[*@#$]+[^\W\d_]+",
}

# Words that match AMBIGUOUS patterns but are known to be harmless.
SAFE = re.compile(
    r"^(?:сигнал\w*|сигма\w*|сигар\w*|сигарет\w*|сиквел\w*|сикл\w*|"
    r"бокс\w*|шешенд[иы]к\w*|шешенстан\w*|амд[иы]\w*|амал\w*|котлет\w*|"
    r"сигун\w*|сикыр\w*|сыкыр\w*|sign\w*|kotlin\w*|kotlet\w*|sigma\w*)$")

# Russian obscene vocabulary: NOT the target class; kept as an auxiliary flag
# so that "Russian-only profanity" comments can be studied as hard negatives.
RU_PROFANITY = re.compile(
    r"\bбл[яэ]\w*|\bсук[аи]\w*|\w*ху[йеяи]\w*|\w*п[иеі]зд\w*|\b[её]б\w*|\bнах\b|"
    r"\w*заеб\w*|\w*заиб\w*|\bу[её]б\w*|\w*д[оа]лб[оа][её]\w*|\bмуда[кч]\w*|\bг[оа]вн\w*|"
    r"\bсучк\w*|\bшлюх\w*|\bпид[оа]?р\w*|\bжоп\w*|\bсра[тн]\w*|\bдерьм\w*|\bгондон\w*")

# "щщс / шшс / щещес" = abbreviations of "шешеңді сігейін". Checked on the RAW lowercase
# text, because folding squeezes "щщс" to "щс", which is also Russian slang for "сейчас".
ABBREVIATION = re.compile(r"\b[шщ]{2,}с\b|\b[шщ]е[шщ]ес\b")

STRONG_RE = {k: re.compile(v) for k, v in STRONG.items()}
AMBIG_RE = {k: re.compile(v) for k, v in AMBIGUOUS.items()}


def lexicon_hits(text: str):
    """Return (strong_hits, ambiguous_hits) as lists of 'family:word'."""
    f = fold(text)
    strong = [f"{k}:{m.group(0)}" for k, r in STRONG_RE.items() for m in r.finditer(f)]
    strong += [f"abbr:{m.group(0)}" for m in ABBREVIATION.finditer(text.lower())]
    ambig = [f"{k}:{m.group(0)}" for k, r in AMBIG_RE.items() for m in r.finditer(f)
             if not SAFE.match(m.group(0))]
    return strong, ambig


def has_ru_profanity(text: str) -> bool:
    return bool(RU_PROFANITY.search(text.lower()))
