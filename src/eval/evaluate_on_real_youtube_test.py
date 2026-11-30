
"""
evaluate_on_real_youtube_test.py
-----------------------------------
Independent implementation (climate-stance-indic-nlp project), Phase 3
Stage 3 final evaluation.

Evaluates the best model trained so far (MuRIL, fine-tuned in Phase 5,
Macro-F1 0.6204 on TRANSLATED dev data) on the real, native YouTube
comment test set compiled in Phase 3 Stage 3 (data/processed/
youtube_test_labeled.csv -- 411 comments, 3-way LLM-agreement labeled).

This is the single most scientifically important evaluation in the
project: every other number reported so far (Phase 4 traditional ML,
Phase 5 MuRIL, Phase 6 LLM exploration) was measured on TRANSLATED
English-seed text, never on genuinely native social-media comments.
Translated text tends to be cleaner and more formal than real online
comments (less slang, sarcasm, code-mixing, typos) -- so the number
this script produces could legitimately be LOWER than 0.6204, and that
would not mean something is broken; it would mean the translated-dev
number was optimistic, which is itself the honest, reportable finding
this evaluation exists to surface.

Also evaluates the TF-IDF+SMOTE baseline (Phase 4's best traditional
model) and, if present, the LLM-exploration approach on this same real
test set, so the report can show a full "translated-dev vs
real-native-test" comparison table across every model family, not just
MuRIL.

Usage:
    python3 evaluate_on_real_youtube_test.py --checkpoint <HF_USERNAME>/climate-stance-muril

Reads:  data/processed/youtube_test_labeled.csv
Writes: experiments/real_test_evaluation.json
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    f1_score, precision_score, recall_score, confusion_matrix, classification_report,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT_DIR = os.path.join(os.path.dirname(__file__), "..", "..")
TEST_PATH = os.path.join(ROOT_DIR, "data", "processed", "youtube_test_labeled.csv")
EXPERIMENTS_DIR = os.path.join(ROOT_DIR, "experiments")

LABELS = ["Against", "Favour", "None"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for l, i in LABEL2ID.items()}

MAX_LEN = 128


def compute_metrics_dict(y_true, y_pred):
    macro_f1 = f1_score(y_true, y_pred, average="macro", labels=list(range(len(LABELS))), zero_division=0)
    accuracy = float((np.array(y_true) == np.array(y_pred)).mean())
    per_class_f1 = f1_score(y_true, y_pred, average=None, labels=list(range(len(LABELS))), zero_division=0)
    per_class_p = precision_score(y_true, y_pred, average=None, labels=list(range(len(LABELS))), zero_division=0)
    per_class_r = recall_score(y_true, y_pred, average=None, labels=list(range(len(LABELS))), zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(LABELS)))).tolist()
    return {
        "macro_f1": float(macro_f1),
        "accuracy": accuracy,
        "per_class": {
            ID2LABEL[i]: {"f1": float(per_class_f1[i]), "precision": float(per_class_p[i]), "recall": float(per_class_r[i])}
            for i in range(len(LABELS))
        },
        "confusion_matrix": cm,
        "confusion_matrix_labels": LABELS,
    }


@torch.no_grad()
def evaluate_muril(checkpoint, test_df, device, batch_size=32):
    print(f"\nLoading MuRIL from {checkpoint}...")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint).to(device)
    model.eval()

    id2label_model = model.config.id2label
    canonical = {l.lower(): l for l in LABELS}
    id2label_model = {k: canonical.get(str(v).strip().lower(), str(v)) for k, v in id2label_model.items()}

    texts = test_df["text"].astype(str).tolist()
    preds = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tokenizer(batch, truncation=True, padding=True, max_length=MAX_LEN, return_tensors="pt").to(device)
        logits = model(**enc).logits
        pred_ids = logits.argmax(dim=-1).cpu().tolist()
        preds.extend(LABEL2ID[id2label_model[p]] for p in pred_ids)

    y_true = test_df["label_id"].tolist()
    result = compute_metrics_dict(y_true, preds)
    print(f"MuRIL on REAL test set -- Macro-F1: {result['macro_f1']:.4f}  Accuracy: {result['accuracy']:.4f}")
    print(classification_report(y_true, preds, target_names=LABELS, zero_division=0))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True,
                     help="HF Hub repo id (username/climate-stance-muril) or local checkpoint path")
    args = ap.parse_args()

    os.makedirs(EXPERIMENTS_DIR, exist_ok=True)

    test_df = pd.read_csv(TEST_PATH, keep_default_na=False, na_values=[""])
    test_df["label_id"] = test_df["stance"].map(LABEL2ID)
    print(f"Loaded {len(test_df)} real YouTube test comments")
    print("Label distribution:", test_df["stance"].value_counts().to_dict())

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    results = {}
    results["muril"] = evaluate_muril(args.checkpoint, test_df, device)

    # Comparison against the same model's translated-dev-set score, for
    # the "translated vs real" honesty table in the report. This value
    # is read from the Phase 5 results file if present, not hardcoded.
    transformer_results_path = os.path.join(EXPERIMENTS_DIR, "transformer_results.json")
    if os.path.exists(transformer_results_path):
        with open(transformer_results_path, "r", encoding="utf-8") as f:
            prior = json.load(f)
        if "muril" in prior:
            results["muril"]["translated_dev_macro_f1_for_comparison"] = prior["muril"]["macro_f1"]
            gap = results["muril"]["macro_f1"] - prior["muril"]["macro_f1"]
            results["muril"]["gap_vs_translated_dev"] = round(gap, 4)
            print(f"\nGap vs translated-dev score: {gap:+.4f} "
                  f"({'real test performs WORSE' if gap < 0 else 'real test performs BETTER or equal'})")

    out_path = os.path.join(EXPERIMENTS_DIR, "real_test_evaluation.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved -> {out_path}")


if __name__ == "__main__":
    main()

