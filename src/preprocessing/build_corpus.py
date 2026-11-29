"""
build_corpus.py
----------------
Independent implementation (climate-stance-indic-nlp project).

Merges two public English climate-stance sources into one unified schema:
  1. GWSD (GWStance) - Luo, Card & Jurafsky, EMNLP Findings 2020
     Source: https://github.com/yiweiluo/GWStance
  2. SemEval-2016 Task 6 (climate subset, target "Climate Change is a Real
     Concern") - Mohammad et al., 2016
     Source: https://alt.qcri.org/semeval2016/task6/

The literal string label "None" is one of our THREE REAL CLASSES.
pandas treats "None"/"NaN"/"" as null by default on read_csv. Every
script in this project that reads/writes these CSVs MUST pass
keep_default_na=False, na_values=[""].
"""

import os
from collections import Counter
import pandas as pd

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "raw")
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed")
OUT_PATH = os.path.join(OUT_DIR, "unified_corpus.csv")

GWSD_PATH = os.path.join(RAW_DIR, "GWSD.tsv")
SEMEVAL_TRAIN_PATH = os.path.join(RAW_DIR, "SemEval2016-Task6-train.csv")
SEMEVAL_TEST_PATH = os.path.join(RAW_DIR, "SemEval2016-Task6-test.csv")

SEMEVAL_TARGET = "Climate Change is a Real Concern"
WORKER_TO_LABEL = {"agrees": "Favour", "disagrees": "Against", "neutral": "None"}
SEMEVAL_TO_LABEL = {"FAVOR": "Favour", "AGAINST": "Against", "NONE": "None"}
WORKER_COLS = [f"worker_{i}" for i in range(8)]
TARGET_CLAIM = "Climate change and global warming is a serious concern."


def load_gwsd(path):
    df = pd.read_csv(path, sep="\t", keep_default_na=False, na_values=[""])
    rows, dropped = [], 0
    for _, r in df.iterrows():
        votes = [WORKER_TO_LABEL.get(r[c]) for c in WORKER_COLS if r[c] not in ("", None)]
        votes = [v for v in votes if v is not None]
        if not votes:
            dropped += 1
            continue
        counts = Counter(votes)
        top_label, top_count = counts.most_common(1)[0]
        tied = [lbl for lbl, c in counts.items() if c == top_count]
        if len(tied) > 1:
            soft = {"Favour": r.get("agree"), "Against": r.get("disagree"), "None": r.get("neutral")}
            resolvable = all(soft.get(t) not in ("", None) and pd.notna(soft.get(t)) for t in tied)
            if resolvable:
                top_label = max(tied, key=lambda t: float(soft[t]))
            else:
                dropped += 1
                continue
        agreement = round(top_count / len(votes), 3)
        rows.append({
            "sample_id": f"gwsd_{r['guid']}", "text": r["sentence"], "language": "english",
            "script": "latin", "writing_style": "native", "stance": top_label,
            "source_dataset": "GWSD", "source_sample_id": r["guid"], "target_claim": TARGET_CLAIM,
            "is_translated": False, "is_synthetic": False, "annotation_status": "original_gold",
            "agreement": agreement,
            "split_hint": "test" if str(r["in_held_out_test"]).strip().lower() == "true" else "train",
        })
    print(f"[GWSD] usable rows: {len(rows)}  dropped: {dropped}")
    return pd.DataFrame(rows)


def load_semeval(path, split_hint):
    df = pd.read_csv(path, encoding="latin-1", lineterminator="\r", keep_default_na=False, na_values=[""])
    df.columns = [c.strip().lstrip("\n") for c in df.columns]
    climate = df[df["Target"].astype(str).str.strip() == SEMEVAL_TARGET].copy()
    rows = []
    for idx, r in climate.iterrows():
        label = SEMEVAL_TO_LABEL.get(str(r["Stance"]).strip())
        if label is None:
            continue
        rows.append({
            "sample_id": f"semeval_{split_hint}_{idx}", "text": r["Tweet"], "language": "english",
            "script": "latin", "writing_style": "native", "stance": label,
            "source_dataset": "SemEval2016", "source_sample_id": idx, "target_claim": TARGET_CLAIM,
            "is_translated": False, "is_synthetic": False, "annotation_status": "original_gold",
            "agreement": None, "split_hint": split_hint,
        })
    print(f"[SemEval-{split_hint}] climate-subset rows: {len(rows)}")
    return pd.DataFrame(rows)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    gwsd = load_gwsd(GWSD_PATH)
    sem_train = load_semeval(SEMEVAL_TRAIN_PATH, "train")
    sem_test = load_semeval(SEMEVAL_TEST_PATH, "test")
    corpus = pd.concat([gwsd, sem_train, sem_test], ignore_index=True)
    corpus.to_csv(OUT_PATH, index=False)
    print(f"\nTotal merged rows: {len(corpus)}")
    print(corpus["stance"].value_counts())
    print((corpus["stance"].value_counts(normalize=True) * 100).round(2))
    print(f"\nSaved -> {OUT_PATH}")


if __name__ == "__main__":
    main()
