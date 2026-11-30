
"""
train_traditional.py
---------------------
Independent implementation (climate-stance-indic-nlp project), Phase 4.

Trains and evaluates the traditional ML baselines required by the official
assignment brief's "Expected Work" section: TF-IDF + Logistic Regression,
TF-IDF + Linear SVM, and a FastText classifier -- the reference repository
(climate-stance-fire2026) skipped these entirely and went straight to
transformers, so this phase is pure independent work, not adapted from it.

Trains on the Hindi+Bengali TRANSLATED data (data/processed/train_seed_hi_bn.csv,
4,438 rows: 2,219 English-seed rows x 2 languages), evaluates on the
translated DEV split (data/processed/dev_seed_hi_bn.csv, 784 rows). This is
still translated (not native) text -- the honest caveat already established
for this project: until the instructor's real Hindi/Bengali data or our own
hand-labeled YouTube-comment test set exists, every number here is a
translated-text number, reported as such, never presented as "real comment"
performance.

IMBALANCE HANDLING (locked in with the user, see conversation history):
- TF-IDF + Logistic Regression / Linear SVM: SMOTE applied to the TF-IDF
  vectors of the TRAINING split only (never on dev) -- a standard,
  well-established technique since TF-IDF vectors are a genuine numeric
  feature space SMOTE can validly interpolate within. This directly
  satisfies the instructor's suggestion to use SMOTE, applied where it is
  technically valid.
- FastText: SMOTE is not meaningfully applicable to FastText's own
  subword-embedding training process (no simple external feature vector
  to interpolate in). Per the locked-in plan, this uses a disclosed
  oversampling-via-duplication proxy for class weighting instead (FastText's
  command-line/python library has no native per-class loss weighting
  option) -- NOT silently; it is reported as what it is in the results file
  and this script's docstring.

The literal string label "None" is one of our three real classes --
every CSV read in this project uses keep_default_na=False, na_values=[""]
to stop pandas from silently nulling it out (a documented, recurring
pitfall first found auditing the reference repository).

Usage (plain Kaggle/Colab Python environment -- NOT the isolated
IndicTrans2 venv; this phase needs none of that venv's dependencies):
    pip install scikit-learn imbalanced-learn fasttext
    python3 train_traditional.py

Reads:  data/processed/{train_seed_hi_bn, dev_seed_hi_bn}.csv
Writes: experiments/traditional_results.json
        data/processed/fasttext_train.txt / fasttext_dev.txt (intermediate)
"""

import json
import os
import time
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    f1_score, precision_score, recall_score, accuracy_score,
    confusion_matrix, classification_report,
)
from imblearn.over_sampling import SMOTE

ROOT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "..")
DATA_DIR = os.path.join(ROOT_DIR, "data", "processed")
EXPERIMENTS_DIR = os.path.join(ROOT_DIR, "experiments")

TRAIN_PATH = os.path.join(DATA_DIR, "train_seed_hi_bn.csv")
DEV_PATH = os.path.join(DATA_DIR, "dev_seed_hi_bn.csv")

LABELS = ["Against", "Favour", "None"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for l, i in LABEL2ID.items()}

RANDOM_SEED = 42


def load_split(path):
    df = pd.read_csv(path, keep_default_na=False, na_values=[""])
    return df


def compute_metrics(y_true, y_pred, label_ids=None):
    label_ids = label_ids or list(range(len(LABELS)))
    macro_f1 = f1_score(y_true, y_pred, average="macro", labels=label_ids, zero_division=0)
    acc = accuracy_score(y_true, y_pred)
    per_class_f1 = f1_score(y_true, y_pred, average=None, labels=label_ids, zero_division=0)
    per_class_p = precision_score(y_true, y_pred, average=None, labels=label_ids, zero_division=0)
    per_class_r = recall_score(y_true, y_pred, average=None, labels=label_ids, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=label_ids).tolist()
    return {
        "macro_f1": float(macro_f1),
        "accuracy": float(acc),
        "per_class": {
            ID2LABEL[i]: {
                "f1": float(per_class_f1[idx]),
                "precision": float(per_class_p[idx]),
                "recall": float(per_class_r[idx]),
            }
            for idx, i in enumerate(label_ids)
        },
        "confusion_matrix": cm,
        "confusion_matrix_labels": [ID2LABEL[i] for i in label_ids],
    }


def per_language_metrics(dev_df, y_pred_all):
    results = {}
    for lang in dev_df["language"].dropna().unique():
        mask = (dev_df["language"] == lang).values
        if mask.sum() < 5:
            continue
        y_true_lang = dev_df.loc[mask, "label_id"].values
        y_pred_lang = np.array(y_pred_all)[mask]
        results[lang] = compute_metrics(y_true_lang, y_pred_lang)
    return results


def train_eval_sklearn_model(model_name, model, X_train, y_train, X_dev, dev_df, used_smote):
    start = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start

    y_pred = model.predict(X_dev)
    overall = compute_metrics(dev_df["label_id"].values, y_pred)
    overall["train_time_seconds"] = round(train_time, 2)
    overall["used_smote"] = used_smote
    overall["per_language"] = per_language_metrics(dev_df, y_pred)

    print(f"\n=== {model_name} ===")
    print(f"Dev Macro-F1: {overall['macro_f1']:.4f}  Accuracy: {overall['accuracy']:.4f}  (SMOTE: {used_smote})")
    print(classification_report(dev_df["label_id"].values, y_pred, target_names=LABELS, zero_division=0))
    return overall


def run_tfidf_baselines(train_df, dev_df):
    print("\n--- Building TF-IDF features ---")
    # Word-level unigrams+bigrams. Python's regex \w matches Unicode word
    # characters (Devanagari, Bengali) by default on str input, so the
    # default-ish token pattern works for Hindi/Bengali text without
    # needing a custom tokenizer for this baseline.
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2), min_df=2, sublinear_tf=True,
        token_pattern=r"(?u)\b\w\w+\b",
    )
    X_train = vectorizer.fit_transform(train_df["text"].astype(str))
    X_dev = vectorizer.transform(dev_df["text"].astype(str))
    y_train = train_df["label_id"].values
    print(f"TF-IDF vocab size: {len(vectorizer.vocabulary_)}")
    print(f"Train matrix shape: {X_train.shape}  Dev matrix shape: {X_dev.shape}")

    print("\n--- Class distribution before SMOTE ---")
    print(Counter(train_df["stance"]))

    # SMOTE on the TF-IDF vectors (a genuine numeric feature space) --
    # this is the technique the instructor suggested, applied where it is
    # technically valid (see module docstring). Applied to TRAIN only.
    smote = SMOTE(random_state=RANDOM_SEED, k_neighbors=5)
    X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
    print("\n--- Class distribution after SMOTE (train only) ---")
    print(Counter([ID2LABEL[i] for i in y_train_smote]))

    results = {}

    lr = LogisticRegression(max_iter=1000, random_state=RANDOM_SEED, class_weight=None)
    results["tfidf_logistic_regression_smote"] = train_eval_sklearn_model(
        "TF-IDF + Logistic Regression (SMOTE)", lr, X_train_smote, y_train_smote, X_dev, dev_df, used_smote=True
    )

    svm = LinearSVC(random_state=RANDOM_SEED, max_iter=5000)
    results["tfidf_linear_svm_smote"] = train_eval_sklearn_model(
        "TF-IDF + Linear SVM (SMOTE)", svm, X_train_smote, y_train_smote, X_dev, dev_df, used_smote=True
    )

    # Also train WITHOUT SMOTE, for an honest before/after comparison in
    # the report -- never claim SMOTE helped without showing the baseline
    # it is being compared against.
    lr_plain = LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)
    results["tfidf_logistic_regression_no_smote"] = train_eval_sklearn_model(
        "TF-IDF + Logistic Regression (no SMOTE)", lr_plain, X_train, y_train, X_dev, dev_df, used_smote=False
    )

    svm_plain = LinearSVC(random_state=RANDOM_SEED, max_iter=5000)
    results["tfidf_linear_svm_no_smote"] = train_eval_sklearn_model(
        "TF-IDF + Linear SVM (no SMOTE)", svm_plain, X_train, y_train, X_dev, dev_df, used_smote=False
    )

    return results


def write_fasttext_file(df, path, balance_via_duplication=False):
    lines = []
    if balance_via_duplication:
        # Disclosed proxy for class weighting: FastText's library has no
        # native per-class loss-weighting argument, so the minority
        # class's rows are duplicated up to roughly match the majority
        # class count. This is reported explicitly as a limitation, not
        # hidden as if it were SMOTE or true class-weighted loss.
        counts = df["stance"].value_counts()
        max_count = counts.max()
        for stance, group in df.groupby("stance"):
            multiplier = max(1, round(max_count / len(group)))
            for _ in range(multiplier):
                for _, row in group.iterrows():
                    text = str(row["text"]).replace("\n", " ").strip()
                    lines.append(f"__label__{stance.replace(' ', '_')} {text}")
    else:
        for _, row in df.iterrows():
            text = str(row["text"]).replace("\n", " ").strip()
            lines.append(f"__label__{row['stance'].replace(' ', '_')} {text}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return len(lines)


def run_fasttext_baseline(train_df, dev_df):
    try:
        import fasttext
    except ImportError:
        print("\nfasttext package not installed -- skipping FastText baseline. "
              "Install with: pip install fasttext")
        return None

    # Compatibility shim: the installed fasttext library's predict()
    # calls np.array(probs, copy=False) internally. numpy>=2.0 made
    # copy=False raise a ValueError when a copy is actually needed,
    # instead of numpy 1.x's old behavior of silently copying. This is
    # a known fasttext/numpy version-compatibility gap, not a bug in
    # this project's code. Patching np.array here (scoped to this
    # function's use of fasttext only) restores the old, safe behavior:
    # copy=False -> copy=None ("copy only if needed"), which numpy 2.x
    # accepts without error and behaves equivalently for our purposes.
    _original_np_array = np.array
    def _np_array_compat(*args, **kwargs):
        if kwargs.get("copy") is False:
            kwargs["copy"] = None
        return _original_np_array(*args, **kwargs)

    np.array = _np_array_compat

    print("\n--- FastText baseline ---")
    train_txt_path = os.path.join(DATA_DIR, "fasttext_train.txt")
    dev_txt_path = os.path.join(DATA_DIR, "fasttext_dev.txt")

    n_train_lines = write_fasttext_file(train_df, train_txt_path, balance_via_duplication=True)
    write_fasttext_file(dev_df, dev_txt_path, balance_via_duplication=False)
    print(f"Wrote {n_train_lines} training lines (duplication-balanced, see docstring) -> {train_txt_path}")

    start = time.time()
    model = fasttext.train_supervised(
        input=train_txt_path, lr=1.0, epoch=25, wordNgrams=2, dim=100, seed=RANDOM_SEED,
    )
    train_time = time.time() - start

    y_true, y_pred = [], []
    for _, row in dev_df.iterrows():
        text = str(row["text"]).replace("\n", " ").strip()
        pred_label = model.predict(text)[0][0].replace("__label__", "").replace("_", " ")
        y_true.append(row["label_id"])
        y_pred.append(LABEL2ID.get(pred_label, LABEL2ID["None"]))

    overall = compute_metrics(np.array(y_true), np.array(y_pred))
    overall["train_time_seconds"] = round(train_time, 2)
    overall["used_smote"] = False
    overall["imbalance_technique"] = "class-weighted loss not natively supported by fasttext library; used disclosed oversampling-via-duplication proxy instead (see script docstring)"
    overall["per_language"] = per_language_metrics(dev_df, y_pred)

    print(f"\nFastText Dev Macro-F1: {overall['macro_f1']:.4f}  Accuracy: {overall['accuracy']:.4f}")
    print(classification_report(y_true, y_pred, target_names=LABELS, zero_division=0))
    np.array = _original_np_array  # restore, don't leak the patch beyond this function
    return overall


def main():
    os.makedirs(EXPERIMENTS_DIR, exist_ok=True)

    print(f"Loading train -> {TRAIN_PATH}")
    train_df = load_split(TRAIN_PATH)
    print(f"Loading dev -> {DEV_PATH}")
    dev_df = load_split(DEV_PATH)

    train_df["label_id"] = train_df["stance"].map(LABEL2ID)
    dev_df["label_id"] = dev_df["stance"].map(LABEL2ID)

    print(f"\nTrain: {len(train_df)} rows | Dev: {len(dev_df)} rows")
    print("Train stance distribution:", Counter(train_df["stance"]))
    print("Dev stance distribution:", Counter(dev_df["stance"]))

    all_results = {}
    all_results.update(run_tfidf_baselines(train_df, dev_df))

    fasttext_result = run_fasttext_baseline(train_df, dev_df)
    if fasttext_result is not None:
        all_results["fasttext"] = fasttext_result

    out_path = os.path.join(EXPERIMENTS_DIR, "traditional_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nAll results saved -> {out_path}")

    print("\n=== SUMMARY (Dev Macro-F1) ===")
    for name, res in all_results.items():
        print(f"  {name}: {res['macro_f1']:.4f}")


if __name__ == "__main__":
    main()

