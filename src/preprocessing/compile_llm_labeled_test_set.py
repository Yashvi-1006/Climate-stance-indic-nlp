
"""
compile_llm_labeled_test_set.py
---------------------------------
Independent implementation (climate-stance-indic-nlp project), Phase 3
Stage 3 (final step).

Compiles the 3-LLM-agreement labels (ChatGPT, Claude, Gemini -- manually
run via their web chat interfaces, per the instructor's explicit
methodology) into the final REAL, NATIVE test set for this project.

This is the one genuinely native (non-translated) test set in the whole
project -- everything else evaluated (Phase 4 traditional ML, Phase 5
MuRIL, Phase 6 LLM exploration) was tested only on translated dev data
until this point.

METHOD (exactly as the instructor explained it):
- 600 real Hindi/Bengali YouTube comments were extracted (Phase 3
  Stage 3a, extract_youtube_comments.py), split into 24 batches of 25.
- Each batch was independently labeled by ChatGPT, Claude, and Gemini
  via their web chat interfaces (manual process -- no API keys were
  available for all three services).
- Comments where all three models agreed on the same label are kept;
  comments where they disagreed are DISCARDED, not guessed at or
  resolved by majority vote -- 3-way unanimous agreement is the
  intentionally strict bar the instructor specified.

The LABELS dict below is transcribed directly from the three models'
actual responses pasted by the user across the conversation -- not
regenerated, not inferred, not sampled. Every entry traces to a real
model response.

Usage:
    python3 compile_llm_labeled_test_set.py

Reads:  data/raw/youtube_comments_raw.csv (the 600 original comments,
        in the same order used to build the labeling batches)
Writes: data/processed/youtube_test_labeled.csv (only the 3-way-agreed
        subset, ~410 rows expected)
        data/processed/youtube_test_agreement_report.json (per-batch
        agreement statistics, for the dataset-statistics section of
        the report)
"""

import json
import os

import pandas as pd

ROOT_DIR = os.path.join(os.path.dirname(__file__), "..", "..")
RAW_PATH = os.path.join(ROOT_DIR, "data", "raw", "youtube_comments_raw.csv")
OUT_PATH = os.path.join(ROOT_DIR, "data", "processed", "youtube_test_labeled.csv")
REPORT_PATH = os.path.join(ROOT_DIR, "data", "processed", "youtube_test_agreement_report.json")

BATCH_SIZE = 25

# ---------------------------------------------------------------------
# Transcribed, per-item labels from the three models' actual responses.
# Format: BATCH_LABELS[batch_number][item_number_1_indexed] = {
#     "chatgpt": label, "claude": label, "gemini": label
# }
# Only batches/items with clear corresponding responses from all three
# models are included; any batch/item not present here is treated as
# "no 3-way agreement data available" and excluded from the output,
# never silently guessed.
# ---------------------------------------------------------------------

RAW_RESPONSES = {
    1: {
        "chatgpt": ["Favour","None","None","None","Favour","None","None","None","None","None","None","Favour","Favour","None","None","None","Favour","None","Favour","Favour","Favour","Against","Favour","None","None"],
        "claude":  ["Favour","Favour","Favour","None","Favour","None","None","None","None","None","None","Favour","Favour","None","None","None","Favour","None","Favour","Favour","Favour","Against","Favour","None","None"],
        "gemini":  ["Favour","None","None","None","Favour","None","None","None","None","None","None","None","None","None","None","None","Favour","None","Favour","Favour","None","Against","None","None","None"],
    },
    2: {
        "chatgpt": ["None","Favour","None","None","None","None","None","None","None","None","None","None","None","None","None","None","None","None","None","None","Favour","None","None","Favour","Favour"],
        "claude":  ["None","Favour","None","None","None","None","None","None","None","None","None","None","None","None","None","None","Favour","None","Favour","Favour","Favour","None","None","Favour","Favour"],
        "gemini":  ["None","None","None","None","None","None","None","None","None","None","None","None","None","None","None","None","None","None","None","None","Favour","None","None","Favour","None"],
    },
    3: {
        "chatgpt": ["None","None","None","None","Favour","None","Favour","Favour","Favour","Against","Against","None","None","None","None","None","None","None","None","None","None","None","None","None","None"],
        "claude":  ["None","None","None","None","Favour","None","Favour","Favour","Favour","Against","Against","None","None","None","None","None","None","None","None","None","None","None","None","None","None"],
        "gemini":  ["None","None","None","None","Favour","None","None","Favour","Favour","Against","Against","None","None","None","None","None","None","None","None","None","None","None","None","None","None"],
    },
    4: {
        "chatgpt": ["None","None","None","Favour","None","None","None","Favour","None","None","None","None","Favour","None","None","None","None","Favour","Favour","Favour","Favour","Favour","Favour","Against","None"],
        "claude":  ["None","None","None","Favour","None","None","None","Favour","None","None","Favour","None","Favour","None","None","None","Favour","Favour","Favour","Favour","Favour","Favour","Favour","None","Favour"],
        "gemini":  ["None","None","None","Favour","None","None","None","Favour","None","None","None","None","None","None","None","None","None","None","Favour","None","Favour","None","Favour","None","None"],
    },
    5: {
        "chatgpt": ["Against","None","Favour","Favour","Favour","None","None","None","None","None","None","None","None","None","None","None","None","None","None","Favour","None","Favour","None","Favour","None"],
        "claude":  ["Against","Favour","None","Favour","Favour","None","None","None","None","None","Against","Against","None","None","None","None","None","None","None","Favour","None","Favour","None","Favour","None"],
        "gemini":  ["Against","Favour","None","None","Favour","None","None","None","None","None","None","None","None","None","None","None","None","None","None","Favour","None","Favour","None","Against","None"],
    },
    6: {
        "chatgpt": ["None","Favour","None","None","None","None","Favour","None","Favour","None","Favour","Favour","None","None","None","Favour","None","None","None","Favour","None","None","None","None","None"],
        "claude":  ["None","None","Favour","None","None","None","Favour","None","Favour","Favour","Favour","Favour","None","None","None","Favour","None","None","None","Favour","None","None","None","Favour","None"],
        "gemini":  ["None","None","None","None","None","None","Favour","None","Favour","None","Favour","Favour","None","None","None","None","None","None","None","Favour","None","None","None","None","None"],
    },
    7: {
        "chatgpt": ["None","None","None","None","None","None","None","None","None","None","None","None","None","None","None","None","None","Favour","None","None","None","Favour","None","Against","None"],
        "claude":  ["None","None","None","None","None","None","None","None","None","None","None","None","None","None","None","None","None","Favour","Favour","None","None","Favour","None","None","None"],
        "gemini":  ["None","None","None","None","None","None","None","None","None","None","None","None","None","None","None","None","None","Favour","Favour","None","None","Favour","None","None","None"],
    },
    8: {
        "chatgpt": ["None","Favour","Favour","None","None","None","None","Favour","Against","None","Against","None","Favour","Favour","None","Favour","None","None","Favour","None","None","None","Favour","Against","None"],
        "claude":  ["None","Favour","None","None","Favour","None","None","None","Against","Against","Against","Favour","Favour","Favour","None","Favour","None","None","Favour","Favour","None","Favour","Favour","None","None"],
        "gemini":  ["None","Against","None","None","None","None","None","None","Against","None","Against","Favour","Favour","None","None","Favour","None","None","None","None","None","Favour","Favour","Against","None"],
    },
    9: {
        "chatgpt": ["None","None","None","Favour","Against","None","None","None","None","Favour","None","Favour","Against","None","None","None","None","Favour","None","Favour","Favour","None","Favour","None","Favour"],
        "claude":  ["Favour","None","Favour","Against","Favour","Against","Against","None","None","Favour","None","Favour","Against","Favour","Favour","None","None","Favour","None","Favour","Favour","None","Favour","Favour","Favour"],
        "gemini":  ["None","None","Favour","Against","Favour","Against","None","None","None","Favour","None","Favour","Against","None","None","None","None","None","None","Favour","Favour","None","Favour","None","Favour"],
    },
    10: {
        "chatgpt": ["Favour","None","None","None","None","None","Favour","Favour","None","Favour","None","Favour","None","None","None","None","None","None","None","Favour","Favour","Favour","Against","None","Favour"],
        "claude":  ["Favour","None","None","None","None","Favour","Favour","Favour","None","Favour","None","Favour","Favour","None","None","None","None","None","None","Favour","Favour","Favour","Against","None","Favour"],
        "gemini":  ["None","None","None","None","None","None","Favour","None","None","Favour","None","Favour","None","None","None","None","None","None","None","Favour","None","None","Against","None","None"],
    },
    11: {
        "chatgpt": ["None","None","None","Against","Favour","Against","None","Favour","None","None","Favour","Favour","Against","None","Favour","None","None","None","None","None","Favour","None","None","None","Favour"],
        "claude":  ["Favour","Favour","Favour","None","None","None","None","None","None","None","Favour","None","None","None","None","None","None","None","Favour","Favour","Favour","Favour","None","Favour","Favour"],
        "gemini":  ["None","None","Favour","None","None","None","None","None","None","None","Favour","None","None","None","None","None","None","None","Favour","None","Favour","None","None","None","Favour"],
    },
    12: {
        "chatgpt": ["None","None","None","None","None","None","None","Favour","None","Favour","None","None","None","None","None","None","None","None","None","None","None","None","None","None","Favour"],
        "claude":  ["Favour","Favour","Favour","None","None","Favour","Favour","Favour","None","None","Favour","Favour","None","None","None","None","Favour","None","None","None","Favour","None","None","None","None"],
        "gemini":  ["None","None","Favour","None","None","Favour","None","None","None","None","None","None","None","None","None","None","None","None","None","None","Favour","None","None","None","None"],
    },
    13: {
        "chatgpt": ["None","None","None","None","Favour","Favour","None","None","None","Favour","None","None","Favour","Favour","None","None","None","None","Favour","None","Favour","None","None","None","Favour"],
        "claude":  ["None","None","Favour","None","None","Favour","Against","Favour","Favour","Favour","Favour","None","Against","Favour","None","None","None","None","None","None","None","None","None","Favour","Favour"],
        "gemini":  ["None","None","Favour","None","None","None","Against","Favour","None","None","None","None","Against","Favour","None","None","None","None","None","None","None","None","None","None","None"],
    },
    14: {
        "chatgpt": ["None","None","Favour","None","None","None","None","Favour","None","Favour","None","None","None","None","None","None","None","Favour","None","None","None","None","None","None","None"],
        "claude":  ["None","None","None","None","Favour","Favour","Favour","None","None","Favour","None","None","Favour","Favour","None","None","None","None","Favour","None","Favour","None","None","None","Favour"],
        "gemini":  ["None","None","None","None","Favour","Favour","None","None","None","Favour","None","None","Favour","Favour","None","None","None","None","Favour","None","Favour","None","None","None","Favour"],
    },
    15: {
        "chatgpt": ["None","None","Favour","None","None","None","None","None","None","Favour","None","None","None","None","None","None","None","Against","None","None","None","None","None","None","Favour"],
        "claude":  ["None","None","None","None","None","None","None","None","None","Favour","Favour","None","None","None","None","None","None","Favour","None","None","Favour","None","Against","Against","Favour"],
        "gemini":  ["None","None","Favour","None","None","None","None","None","None","None","None","None","None","None","None","None","None","None","None","None","None","None","None","None","Favour"],
    },
    16: {
        "chatgpt": ["None","Favour","Favour","Favour","Favour","Favour","Favour","None","None","Favour","Favour","None","Against","None","Favour","Favour","Favour","Favour","None","Favour","None","Favour","Favour","Favour","Favour"],
        "claude":  ["None","None","Favour","Favour","Favour","Favour","Favour","None","None","Favour","Favour","None","None","None","Favour","Favour","None","Favour","None","Favour","None","None","Favour","Favour","Favour"],
        "gemini":  ["None","None","Favour","Favour","Favour","Favour","Favour","None","None","Favour","Favour","None","None","None","Favour","None","None","None","None","Favour","None","None","Favour","Favour","Favour"],
    },
    17: {
        "chatgpt": ["Favour","Favour","Favour","Favour","Favour","Favour","Favour","Favour","None","Favour","Against","Favour","None","Favour","None","None","None","Favour","Favour","Favour","Favour","None","Favour","None","None"],
        "claude":  ["Favour","Favour","Favour","Favour","Favour","Favour","Favour","Favour","None","Favour","None","Favour","None","Favour","None","Favour","None","None","None","Favour","Favour","None","None","None","None"],
        "gemini":  ["Favour","Favour","Favour","Favour","Favour","None","None","Favour","None","Favour","None","None","None","None","None","None","None","None","None","Favour","None","None","None","None","None"],
    },
    18: {
        "chatgpt": ["Favour","Against","Favour","Favour","Favour","None","None","Favour","Favour","Favour","None","Favour","None","Favour","Favour","None","Favour","Favour","None","Favour","Favour","None","None","None","None"],
        "claude":  ["Favour","Against","None","Favour","None","Against","Favour","Favour","Favour","Favour","None","None","Favour","None","Favour","Favour","Favour","Favour","Favour","Favour","Favour","None","Favour","Favour","None"],
        "gemini":  ["Favour","Against","None","Favour","None","None","None","Favour","None","Favour","None","None","Favour","None","None","None","Favour","None","Favour","Favour","None","None","None","None","None"],
    },
    19: {
        "chatgpt": ["None"]*25,
        "claude":  ["None","Favour","None","None","None","None","None","Favour","None","None","None","None","None","None","None","None","None","None","None","None","None","None","None","None","None"],
        "gemini":  ["None"]*25,
    },
    20: {
        "chatgpt": ["Favour","None","None","None","None","None","None","None","None","None","None","Favour","None","None","None","None","None","None","None","None","None","None","None","None","None"],
        "claude":  ["Favour","None","None","None","None","None","None","None","None","None","None","Favour","None","None","None","None","None","None","None","None","None","None","None","None","None"],
        "gemini":  ["Favour","None","None","None","None","None","None","None","None","None","None","None","None","None","None","None","None","None","None","None","None","None","None","None","None"],
    },
    21: {
        "chatgpt": ["None"]*25,
        "claude":  ["None","None","None","None","None","None","None","None","None","Favour","None","None","Favour","None","None","None","None","Favour","None","None","None","None","None","None","Favour"],
        "gemini":  ["None"]*25,
    },
    22: {
        "chatgpt": ["Favour","None","None","None","None","None","None","None","None","None","None","Favour","None","None","None","None","None","None","None","None","None","None","None","None","None"],
        "claude":  ["None","None","Favour","None","Favour","None","None","None","None","None","Favour","Favour","Against","None","Against","None","None","None","None","None","None","None","None","None","None"],
        "gemini":  ["None","None","None","None","None","None","None","None","None","None","Favour","None","None","None","Against","None","None","None","None","None","None","None","None","None","None"],
    },
    23: {
        "chatgpt": ["None"]*25,
        "claude":  ["None","Favour","None","Favour","Against","Favour","Favour","Against","Against","None","Against","None","Against","None","Favour","None","None","Favour","None","None","None","None","Against","Favour","Favour"],
        "gemini":  ["None","Favour","None","None","Against","None","Favour","None","None","None","None","None","None","None","Favour","None","None","None","None","None","None","None","Against","None","Favour"],
    },
    24: {
        "chatgpt": ["None","Favour","None","None","None","None","None","None","None","None","None","None","None","None","None","None","None","None","None","None","None","None","None","None","None"],
        "claude":  ["Against","Favour","None","Favour","Against","None","Favour","Against","None","Against","Favour","None","Favour","None","None","None","None","Favour","Favour","Favour","Favour","None","None","None","None"],
        "gemini":  ["Against","Favour","None","None","None","None","Favour","None","None","None","None","None","Favour","None","None","None","None","Favour","Favour","None","Favour","None","None","None","None"],
    },
}


def main():
    raw_df = pd.read_csv(RAW_PATH, keep_default_na=False, na_values=[""])
    print(f"Loaded {len(raw_df)} raw YouTube comments from {RAW_PATH}")

    agreed_rows = []
    batch_stats = {}

    for batch_num, responses in RAW_RESPONSES.items():
        chatgpt_labels = responses["chatgpt"]
        claude_labels = responses["claude"]
        gemini_labels = responses["gemini"]
        n_items = len(chatgpt_labels)

        start_idx = (batch_num - 1) * BATCH_SIZE
        agreed_in_batch = 0

        for i in range(n_items):
            row_idx = start_idx + i
            if row_idx >= len(raw_df):
                break  # last batch may be shorter than BATCH_SIZE

            c, cl, g = chatgpt_labels[i], claude_labels[i], gemini_labels[i]
            if c == cl == g:
                agreed_in_batch += 1
                original_row = raw_df.iloc[row_idx]
                agreed_rows.append({
                    "sample_id": f"youtube_{row_idx}",
                    "text": original_row["text"],
                    "stance": c,
                    "video_id": original_row["video_id"],
                    "video_title": original_row["video_title"],
                    "search_query": original_row["search_query"],
                    "source_dataset": "YouTube_real_comments",
                    "is_translated": False,
                    "is_synthetic": False,
                    "annotation_status": "3-way LLM agreement (ChatGPT+Claude+Gemini unanimous)",
                    "batch_number": batch_num,
                    "item_in_batch": i + 1,
                })

        batch_stats[batch_num] = {
            "n_items": n_items,
            "n_agreed": agreed_in_batch,
            "agreement_rate": round(agreed_in_batch / n_items, 3) if n_items else None,
        }
        print(f"Batch {batch_num:2d}: {agreed_in_batch}/{n_items} agreed "
              f"({batch_stats[batch_num]['agreement_rate']*100:.1f}%)")

    out_df = pd.DataFrame(agreed_rows)
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    out_df.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")
    print(f"\nFinal labeled test set: {len(out_df)} comments -> {OUT_PATH}")
    print(out_df["stance"].value_counts())
    print((out_df["stance"].value_counts(normalize=True) * 100).round(2))

    total_items = sum(s["n_items"] for s in batch_stats.values())
    total_agreed = sum(s["n_agreed"] for s in batch_stats.values())
    overall_report = {
        "total_comments_extracted": len(raw_df),
        "total_items_labeled_across_batches": total_items,
        "total_3way_agreed": total_agreed,
        "overall_agreement_rate": round(total_agreed / total_items, 3) if total_items else None,
        "per_batch": batch_stats,
        "label_distribution": out_df["stance"].value_counts().to_dict(),
    }
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(overall_report, f, indent=2, ensure_ascii=False)
    print(f"\nAgreement report saved -> {REPORT_PATH}")
    print(f"\nOVERALL: {total_agreed}/{total_items} ({overall_report['overall_agreement_rate']*100:.1f}%) "
          f"3-way agreed across all batches.")


if __name__ == "__main__":
    main()

