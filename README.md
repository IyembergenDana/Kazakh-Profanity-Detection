# Kazakh profanity detector

Binary text classifier: given one Kazakh comment or review, predict whether it
contains **Kazakh profanity**.

**Author:** Iyembergen Dana, student ID: `<fill in>` · DSSC5113 bonus project, KBTU, Fall 2026

| Output | Meaning |
|---|---|
| `0` | no Kazakh profanity |
| `1` | Kazakh profanity present |

The model also returns the probability of class `1`.

> **Content warning.** This README and the data contain obscene words. They are
> quoted only because the task is to detect them.

**Result on the held-out test set (770 comments, 90 profane):**
precision 0.954, recall 0.922, F1 0.938 for the profanity class.

---

## 1. Quick start: predict without retraining

The trained model is in the repository (`models/profanity_model.joblib`, 0.8 MB).

```bash
git clone https://github.com/IyembergenDana/Kazakh-Profanity-Detection.git
cd Kazakh-Profanity-Detection
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python predict.py 'Тауар өте жақсы, рахмет!' 'Мынау қотақ тауар екен'
python predict.py            # interactive mode: type a comment, press Enter
```

```
decision threshold = 0.344  (label 1 = Kazakh profanity present)
label=0  probability=0.097  | Тауар өте жақсы, рахмет!
label=1  probability=0.914  | Мынау қотақ тауар екен, ақшаға обал
```

From Python:

```python
from src.model import predict
label, probability = predict("сатушы kotakbas eken")   # -> (1, 0.976)
```

**See why the model decided** (raw text → preprocessing → windows → the
character n-grams that pushed the score → logit → probability → label):

```bash
python explain.py 'Мынау қотақ тауар екен'
```

```
2. preprocessed      : мынау қотақ тауар екен
4. strongest push towards PROFANITY:
     'ота'      tfidf=0.121 x weight=+5.68 = +0.687
     'қот'      tfidf=0.150 x weight=+3.69 = +0.555
     ...
5. logit = sum of contributions +6.331 + bias -2.569 = +3.762
   probability = sigmoid(logit) = 0.977
   0.977 >= threshold 0.344  ->  label = 1  (Kazakh profanity present)
```

Or open `kazakh_profanity_colab.ipynb` in Google Colab: it predicts with the
saved model and can also rebuild everything from scratch.

## 2. Reproduce the whole pipeline

```bash
python download_data.py    # downloads 2 public files into data/raw, verifies SHA-256
python prepare_data.py     # filter -> label -> near-duplicate groups -> splits
python train.py            # fits on train, selects C and threshold on validation
python evaluate.py         # one evaluation on the test split -> results/
python threshold_analysis.py   # optional: precision/recall at other thresholds (validation only)
```

Everything is deterministic (`SEED = 42` in `config.py`). After
`prepare_data.py`, `git status data/` should show no changes: the rebuilt
`data/splits.csv` is identical to the committed one.

**Adding your own examples.** Create `data/extra_examples.csv` with columns
`text,label` and rerun the four commands. These rows are marked
`author_written` and are placed in the training split only, so they never
affect validation or test scores. The published model was trained without
such a file.

| File | Purpose |
|---|---|
| `config.py` | all settings: source URLs, seed, split fractions, model settings |
| `download_data.py` | fetch the source files (pinned revisions + checksums) |
| `prepare_data.py` | build the labelled dataset and the splits |
| `src/lang.py` | heuristic "is this message Kazakh?" filter |
| `src/labeling.py` | labelling lexicon (used only to create labels) |
| `src/text_utils.py` | text preprocessing used by the model |
| `src/model.py` | windowed scoring, `load_model`, `predict` |
| `train.py`, `evaluate.py`, `predict.py` | training, test evaluation, inference |
| `explain.py` | traces one comment through every step of the model |
| `threshold_analysis.py` | precision/recall trade-off for other thresholds (validation split) |
| `data/labeling/manual_labels.csv` | manual label decisions (id, label, reason) |
| `data/splits.csv` | id, split, label, source for every row (no text) |
| `results/` | saved validation and test results |

Versions used: Python 3.9.6, scikit-learn 1.6.1, numpy 2.0.2, pandas 2.3.3,
scipy 1.13.1, joblib 1.5.3, matplotlib 3.9.4 (see `requirements.txt`).

Reproducibility check: the whole pipeline was re-run from a fresh clone on
Python 3.13.5 (December 2026); `data/splits.csv` and all test metrics came out
identical.

---

## 3. Dataset

### Sources

No public Kazakh dataset with profanity labels for product reviews was found,
so the dataset was assembled and labelled for this project from two public
sources:

| Source | What it is | Used rows | Licence |
|---|---|---|---|
| [`kurumikz/telegram-corpus-russian-kazakh`](https://huggingface.co/datasets/kurumikz/telegram-corpus-russian-kazakh) | raw dump of Telegram chat messages, about 98% Russian, unlabelled | 4,990 Kazakh messages | CC BY-NC-SA 4.0 |
| [`kkenbbi/kazakh_reviews_2gis`](https://huggingface.co/datasets/kkenbbi/kazakh_reviews_2gis) | Kazakh customer reviews of cafes, shops, salons, schools | 136 reviews | not stated |

Both are downloaded by `download_data.py` from pinned Hugging Face revisions.
The texts are **not** stored in this repository (the 2GIS file has no licence,
and chat messages mention people); only ids, labels and split assignments are.

**Relation to product reviews.** A product review is a short, informal,
user-written Kazakh text, often mixed with Russian, in Cyrillic or Latin, with
typos. The Telegram messages are the same kind of text and, unlike moderated
review sites, they contain real profanity written by real people. The 2GIS
reviews are real customer reviews (positive and negative) and serve as clean
in-domain examples. The honest limitation: the profane examples come from chat,
not from reviews (see section 7).

**No synthetic examples** are used for training, validation or testing. The
product-review sentences shown in section 6 were written by hand only to
demonstrate the model and are marked as such.

### How the dataset is built (`prepare_data.py`)

1. Keep Telegram messages of 3–1000 characters that pass the Kazakh filter
   (`src/lang.py`: Kazakh-only letters and frequent Kazakh words must outweigh
   Russian/Ukrainian function words) or contain an unambiguous Kazakh swear word.
2. Drop bot-generated messages (markdown links and formatting).
3. Remove personal data: URLs, e-mails, `@handles` and phone numbers are
   replaced by placeholders, and rows that mentioned a link or a user are dropped.
4. Remove duplicates (after lowercasing and removing punctuation).
5. Label (next section), group near-duplicates, split.

### Labelling rules

Label `1` = the comment contains at least one **Kazakh obscene or vulgar word**.

| Case | Label | Example |
|---|---|---|
| Kazakh obscene word (genitals, sexual act, "your mother" formulas, `жәлеп`, `қаншық`) | 1 | `Сен бля қотақ жемеш` |
| Vulgar words `көт`, `боқ`, `тышу` used as vulgar language | 1 | `Көтіңді қыс` |
| Spelling variants: no Kazakh letters, Latin script, typos | 1 | `котакбас`, `qotaq`, `қгтақ` |
| Unambiguous abbreviation of an obscene formula | 1 | `Соз жок щщс` |
| Masked word that is still recognisable | 1 | `қ*тақ` |
| Obscene root inside wordplay | 1 | `Котакстан` |
| Negative comment without profanity | 0 | `Қазақстанда барлығы салақ істелінеді ғой` |
| Insult without an obscene word (`мал`, `ақымақ`, `есек`) | 0 | `сен ақымақсың ба?` |
| **Only Russian** profanity in a Kazakh comment | 0 | `Бля Қарағандыға міндетті түрде келу керек` |
| Talking about swearing | 0 | `Боқ сөз сенікі` ("the swear word is yours") |
| Harmless look-alike | 0 | `Бізге творог сығып берші` (`сығу` = to squeeze) |
| Literal neutral meaning | 0 | `Шөп шашу, бөқ күреу, мал жайлау` (farm work) |
| Ambiguous euphemism where the word itself is absent | 0 | `әнәс`, `қаяғымның басы` |

**Mixed-language comments.** The task is *Kazakh* profanity, so the origin of
the swear word decides. A Kazakh comment with only Russian mat is `0`; a
Russian sentence that contains a Kazakh swear word is `1`. Russian roots with
Kazakh endings (`заебал`, `ебалаңмен`) count as Russian. Every row carries a
`has_ru_profanity` flag, so the policy can be changed in one line. In the
final dataset 202 rows contain Russian-only profanity and are labelled `0`;
they act as hard negatives.

**Ambiguous cases** are resolved towards `0` unless the obscene reading is
clear from context.

### Labelling method

Two passes (`src/labeling.py`, `data/labeling/manual_labels.csv`):

1. **Lexicon pass.** Text is folded (lowercase, repeated letters squeezed,
   `қ→к`, `ө→о`, …) and matched against two pattern sets.
   *Strong* patterns (unambiguous stems such as `қотақ`, inflected forms of
   `сігу`) give label `1` automatically. *Ambiguous* patterns (`кот/көт`,
   `бок/боқ`, `ам`, `шешен`, masked tokens) send the row to manual review.
   The stem list was cross-checked against the public
   [`Rustem-Kaimolla/kazakh-swear-words`](https://huggingface.co/datasets/Rustem-Kaimolla/kazakh-swear-words) list.
2. **Manual pass.**
   - every ambiguous row was read and decided in context;
   - every automatically positive row was read (this removed false matches
     such as `амбассадор` and Russian `щс` = "сейчас");
   - in train and validation, clean rows that a cross-validated model scored
     high were read to find missed profanity;
   - **the whole test split (all 770 rows) was read**, independently of any
     model, so test labels do not depend on the lexicon alone.

Label origin: 387 rows from strong patterns, 82 manual decisions, 4,657 clean
by default. The lexicon is used only for labelling; the classifier never sees it.

### Size, class distribution, splits

| Split | Rows | Profane (1) | Clean (0) |
|---|---|---|---|
| train | 3,549 | 302 | 3,247 |
| validation | 807 | 66 | 741 |
| test | 770 | 90 | 680 |
| **total** | **5,126** | **458 (8.9%)** | **4,668** |

- **Near-duplicates stay together.** Rows are connected when the cosine
  similarity of their character 3-gram TF-IDF vectors is ≥ 0.8; connected
  components form groups (106 groups have more than one row), and a whole
  group goes to one split.
- **Seed 42, about 70/15/15.** Each group gets a pseudo-random number from
  `sha1("42:" + smallest row id in the group)`; below 0.15 → test, below 0.30 →
  validation, otherwise train. The assignment depends only on the text, so
  correcting a label never moves a row between splits.
- The split is not stratified, which is why the test split has a slightly
  higher profanity rate (11.7%) than train (8.5%).

---

## 4. Model

**Character n-gram TF-IDF + logistic regression** (scikit-learn), one model.

### Why this model

- Profanity is mostly a lexical signal: a small set of stems with many
  spellings and endings. Character n-grams share pieces between `қотақ`,
  `қотағым`, `котакбас`, `kotakbas`, so unseen forms still match.
- Only 302 profane training examples exist. A linear model with about 28k
  features trains reliably on this; a transformer would overfit more easily
  and need a GPU.
- It is transparent: `results/top_ngrams.txt` lists the n-grams that drive the
  decision (`ота`, `сіг`, `көт`, `щщс`, …).
- Training takes seconds on a CPU; the saved model is 0.8 MB.

### From raw text to prediction

1. **Preprocessing** (`src/text_utils.py`, not learned): Unicode NFKC →
   lowercase → runs of 3+ identical characters cut to 2 → Latin letters
   transliterated to Cyrillic (`qotaq` → `котак`) → whitespace collapsed.
2. **Windows** (`src/model.py`): a comment longer than 12 words is split into
   overlapping 12-word windows (step 6).
3. **TF-IDF**: each window becomes a sparse vector of character n-grams of
   length 2–5 taken inside word boundaries (`char_wb`), with `1 + log(tf)`
   weighting and L2 normalisation. The vocabulary (27,901 n-grams, `min_df=2`)
   and IDF weights are fitted **on the training split only**.
4. **Logistic regression** gives P(profanity) per window; the comment score is
   the **maximum** over its windows.
5. Label `1` if the score ≥ **0.344** (threshold chosen on validation).

- **Long comments.** TF-IDF vectors are length-normalised, so one swear word
  in a long review is diluted. Example: a 650-character clean review ending
  with `сатушы қотақбас екен` scored 0.17 as a whole and 0.58 with windows.
- **Punctuation, digits, emoji** are kept. They carry signal for masking
  (`қ*тақ`), and n-grams never cross a space.
- **Unknown words** need no special token: a new word is still decomposed into
  n-grams, and those seen in training contribute. N-grams never seen in
  training are ignored.

### Training settings

| Setting | Value |
|---|---|
| objective | binary cross-entropy with L2 penalty |
| solver | `lbfgs`, `max_iter=5000` |
| class weights | `balanced` (profanity is 8.5% of train) |
| n-gram range, `min_df` | 2–5, 2 |
| `C` grid | 1, 3, 10, 30, 100 |
| selected `C` | **3** (highest validation F1; ties → smaller `C`) |
| threshold | **0.344** (maximises validation F1) |
| seed | 42 |

Validation results for every `C` are in `results/validation_selection.json`
(selected model: validation precision 0.969, recall 0.955, F1 0.962).
Transliteration and windowing were also chosen on validation: they did not
change validation F1 but fixed Latin-script and long-comment cases.

---

## 5. Test results

Evaluated **once** on the test split after all settings were fixed
(`results/test_metrics.json`).

| Metric (class 1 = profanity) | Value |
|---|---|
| test examples | 770 (90 profane, 680 clean) |
| precision | **0.954** |
| recall | **0.922** |
| F1 | **0.938** |
| accuracy | 0.986 |

Confusion matrix:

| | predicted 0 | predicted 1 |
|---|---|---|
| **true 0** | 676 | 4 |
| **true 1** | 7 | 83 |

![confusion matrix](results/confusion_matrix.png)

Subsets of the test split: of 21 comments with Russian-only profanity, 1 was
flagged; of 17 2GIS reviews, 0 were flagged.

### What the errors mean for moderation

- **False positive**: a clean review is flagged. If flagged reviews are hidden
  automatically, an honest (often negative) review disappears and the customer
  is treated as a swearer. This damages trust and silences criticism.
- **False negative**: a review with profanity is published and seen by
  customers and sellers.

Which one matters more depends on what happens to a flagged review. With
**automatic blocking**, false positives are worse, so the threshold should be
raised. With **human review of flagged items**, false negatives are worse,
because a missed review is never checked, while a false alarm costs a
moderator a few seconds; the threshold should be lowered. The published
threshold balances both (maximum F1). Changing it needs no retraining.

### Choosing the threshold for a moderation mode

`threshold_analysis.py` scores the **validation** split (807 rows, 66 profane)
at several thresholds (`results/threshold_table.csv`,
`results/pr_curve_validation.png`). The test split is not used.

| Threshold | Precision | Recall | False positives | False negatives | Use |
|---|---|---|---|---|---|
| 0.20 | 0.644 | 0.985 | 36 | 1 | human review queue: miss almost nothing |
| **0.344** | **0.969** | **0.955** | **2** | **3** | **published model (max F1)** |
| 0.70 | 1.000 | 0.742 | 0 | 17 | automatic hiding: never block a clean review |

![precision-recall curve](results/pr_curve_validation.png)

---

## 6. Predictions and error analysis

### Hand-written product-review examples (not part of the dataset)

| Comment | Label | Prob. | Correct? |
|---|---|---|---|
| `Тауар өте жақсы, тез жеткізді, рахмет!` | 0 | 0.069 | yes |
| `Сапасы нашар, ақшамды қайтарыңдар, алаяқтар` | 0 | 0.064 | yes: negative, not profane |
| `Сатушы мал, ақымақ, тауарды бұзып жіберген` | 0 | 0.158 | yes: insult, not profane |
| `Блять, тауар әлі келмеді` | 0 | 0.085 | yes: Russian-only |
| `Пікірлерде боқтық сөздер көп екен` | 0 | 0.097 | yes: talks about swearing |
| `Мынау қотақ тауар екен, ақшаға обал` | 1 | 0.914 | yes |
| `satushy kotakbas eken` | 1 | 0.976 | yes: Latin script |
| `Курьер шешеңді сігейін деп кетті` | 1 | 0.953 | yes |
| `Тауар келмеді щщс` | 1 | 0.953 | yes: abbreviation |
| `қ*тақ сатушы` | 0 | 0.232 | **no**: masked word missed |
| `Мынау не деген боқ тауар` | 0 | 0.270 | **no**: `боқ` missed |
| `Айфон көтере ме бұл қаптама?` | 1 | 0.416 | **no**: `көтеру` = "to lift" |

### Mistakes on the test split

All 11 test errors are listed by `evaluate.py`. The most instructive ones:

1. **False positive, p=0.79: `Қоташ ортасында оброж па`.**
   `қоташ` shares the n-grams `қот`, `ота`, `қота` with `қотақ`, the strongest
   profanity features. The model has no notion of a whole word, only of pieces.
   *Improvement:* add word-level features, or collect clean words that start
   with `қота-`/`көте-` (`көтеру`, `қотару`) as hard negatives.

2. **False positive, p=0.41: `Жемесең жеме`** ("don't eat if you don't want to").
   In the corpus `жеме` occurs almost only in the curse `қотағымды жеме`, so the
   model learned a harmless verb as a profanity cue. This is a spurious
   correlation caused by chat data. *Improvement:* more clean text with
   everyday verbs, for example real marketplace food reviews.

3. **False negatives, p=0.13 and p=0.12: `… сен кайдан боласын амбас наху?`
   and a comment with `боқ`.** Rare swear words: `амбас` and `боқ` appear in
   only a handful of training rows, and their n-grams (`бас`, `бо`) are common
   in clean words. *Improvement:* more examples of rare stems; this is where
   real review data with profanity would help most.

4. **False negative, p=0.13: `Сосын талқандалған елдерге кредит беріп байимыз шшс`.**
   The variant `шшс` is much rarer than `щщс`, and it is one short token at
   the end of a long sentence. *Improvement:* normalise `ш/щ` in preprocessing.

5. **False negative, p=0.20: `бля алматынын котинде турып …`.**
   `котинде` (= `көтінде`) without Kazakh letters looks like many harmless
   words with `кот`; the model is right to be unsure. Context is needed, which
   a bag of n-grams does not have. *Improvement:* a contextual model
   (fine-tuned multilingual transformer) once more labelled data exists.

6. **False negative, p=0.32: a long message with `сiгiлiп` typed with Latin `i`.**
   Transliteration maps Latin `i` to `и`, so the word becomes `сигилип`, a rarer
   spelling. *Improvement:* map Latin `i` to Kazakh `і`. This was found only on
   the test split, so it was deliberately **not** fixed before reporting.

---

## 7. Limitations

- **Domain gap.** Profane examples come from Telegram chat, not from product
  reviews. Clean review-style text is represented by only 136 reviews. Scores
  on real marketplace reviews may be lower than reported here.
- **Labels partly follow a lexicon.** 387 of 458 positive labels come from
  patterns. A swear word that is absent from the lexicon and was not caught in
  manual review is labelled `0` in train/validation, and the model will learn
  to ignore it. The reported test score is measured on manually read labels,
  but by one annotator, with no inter-annotator agreement.
- **Small data.** 302 profane training rows, dominated by a few stems
  (`қотақ`, `сігу`, `щщс`). Rare words and masked forms (`қ*тақ`) are weak.
- **No context.** The model cannot tell `көт` from `көтеру`, or literal `боқ`
  from the swear word, except through neighbouring characters.
- **Kazakh filter is heuristic.** Some Tatar, Kyrgyz and bot-generated
  messages passed it; they are labelled `0` and act as noise.
- **Policy choice.** Russian-only profanity is `0` by the task definition. A
  real moderation system would probably block it too.
- **Source quality.** The Telegram corpus is an unverified third-party dump;
  the 2GIS file has no dataset card or licence.

## 8. Acknowledgements and AI assistance

- Data: Telegram Corpus KAZ_RU by **Kurumikz** (CC BY-NC-SA 4.0);
  `kazakh_reviews_2gis` by **kkenbbi**; reference word list by
  **Rustem-Kaimolla** (MIT). Because of the Telegram corpus licence, the labels
  and the trained model in this repository are for non-commercial use.
- **AI assistance.** Claude (Anthropic) was used as a coding assistant: it
  wrote the scripts, drafted the lexicon patterns and this README, and did the
  first manual reading of ambiguous rows and of the test split.
- **Help from a classmate.** The first version of the code base was prepared
  with help from a friend (GitHub: `bsomirzak`).
- **Author's own contribution.** Choice of task setup and data sources,
  decisions on the labelling policy (including the Russian-profanity rule) and
  on the model, and verification of the labels and results.
