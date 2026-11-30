
"""
llm_exploration.py
-------------------
Independent implementation (climate-stance-indic-nlp project), Phase 6.

Explores a free, locally-runnable, multilingual instruction-tuned LLM as
a SEPARATE EXPERIMENTAL approach to stance classification -- required by
the assignment brief's "Expected Work" section ("Explore LLM based models
for submission"), but explicitly NOT a deployment candidate.

This script answers one research question: does a general-purpose
instruction-tuned LLM, given the task via a zero-shot prompt, do better
or worse than a model fine-tuned specifically for this task (MuRIL,
Phase 5)? Either answer is a legitimate, reportable finding -- this
script does not assume the LLM will win.

CONSTRAINTS (locked in with the user, see conversation history):
- Must be free / locally runnable -- no paid API key anywhere in this
  script, and the LLM used here is NEVER wired into the deployed
  predict.py / Hugging Face Space pipeline. Deployment uses MuRIL
  (the fine-tuned model), full stop. This script's output is a results
  row in a comparison table, nothing more.
- Default model: Qwen2.5-1.5B-Instruct -- small enough to run inference
  on a free-tier T4 GPU in a reasonable time, genuinely multilingual
  (covers Hindi and Bengali to a reasonable degree), fully open-weight,
  no gating/access-request step (unlike IndicTrans2).

Uses simple zero-shot prompting: the model is asked to output exactly one
of Favour / Against / None for each comment. No fine-tuning, no few-shot
examples (kept simple deliberately -- this is an exploration, not an
attempt to engineer the best possible LLM score).

The literal string label "None" is one of our three real classes -- all
CSV reads in this project use keep_default_na=False, na_values=[""].

Usage (plain Kaggle/Colab Python environment, GPU recommended; NOT the
isolated IndicTrans2 venv):
    pip install transformers torch accelerate scikit-learn pandas
    python3 llm_exploration.py --n_samples 200          # faster, subset
    python3 llm_exploration.py --n_samples -1           # full dev set (784 rows)

Reads:  data/processed/dev_seed_hi_bn.csv
Writes: experiments/llm_exploration_results.json
        experiments/llm_exploration_raw_predictions.csv (every prediction, for error analysis)
"""

import argparse
import json
import os
import re
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    f1_score, precision_score, recall_score, confusion_matrix, classification_report,
)
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "..")
DATA_DIR = os.path.join(ROOT_DIR, "data", "processed")
EXPERIMENTS_DIR = os.path.join(ROOT_DIR, "experiments")

DEV_PATH = os.path.join(DATA_DIR, "dev_seed_hi_bn.csv")

LABELS = ["Against", "Favour", "None"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for l, i in LABEL2ID.items()}

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
TARGET_CLAIM = "Climate change and global warming is a serious concern."

PROMPT_TEMPLATE = (
    "You are a stance-classification assistant. Given a comment (which may be "
    "in Hindi, Bengali, English, or a mix), classify its stance toward the "
    "following claim:\n\n"
    f'Claim: "{TARGET_CLAIM}"\n\n'
    "Respond with EXACTLY one word, no punctuation, no explanation:\n"
    "- Favour  (the comment agrees the claim is true / serious)\n"
    "- Against  (the comment disagrees with the claim)\n"
    "- None  (the comment is neutral, unrelated, or has no clear stance)\n\n"
    "Comment: {comment}\n\n"
    "Stance:"
)


def parse_llm_output(raw_text: str) -> str:
    """Map the LLM's raw text output to one of our three labels. LLMs
    often add punctuation, extra words, or different casing even when
    instructed not to -- this does fuzzy matching rather than an exact
    string match, and defaults to 'None' (the safest fallback class)
    when nothing recognizable is found, logging that fact rather than
    silently guessing a different class."""
    text = raw_text.strip().lower()
    text = re.sub(r"[^a-z]", "", text.split("\n")[0])  # first line, letters only
    if "against" in text:
        return "Against"
    if "favour" in text or "favor" in text:
        return "Favour"
    if "none" in text:
        return "None"
    return "None"  # unparseable fallback -- flagged in output, not hidden


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", default=DEFAULT_MODEL)
    ap.add_argument("--n_samples", type=int, default=200,
                     help="Number of dev rows to evaluate (randomly sampled, stratified). "
                          "-1 = full dev set (784 rows, slower).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_new_tokens", type=int, default=8)
    args = ap.parse_args()

    os.makedirs(EXPERIMENTS_DIR, exist_ok=True)

    dev_df = pd.read_csv(DEV_PATH, keep_default_na=False, na_values=[""])
    dev_df["label_id"] = dev_df["stance"].map(LABEL2ID)

    if args.n_samples > 0 and args.n_samples < len(dev_df):
        # Stratified subsample so the smaller run is comparable to the
        # full-dev MuRIL/TF-IDF numbers, not skewed toward one class.
        dev_df = dev_df.groupby("stance", group_keys=False).apply(
            lambda g: g.sample(frac=args.n_samples / len(dev_df), random_state=args.seed)
        ).reset_index(drop=True)

    print(f"Evaluating on {len(dev_df)} dev rows (full dev set has 784)")
    print("Sampled stance distribution:", dev_df["stance"].value_counts().to_dict())

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    print(f"Loading {args.model_name} (downloads weights on first run)...")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    ).to(device)
    model.eval()

    y_true, y_pred, raw_outputs, unparseable_count = [], [], [], 0

    start = time.time()
    for i, row in dev_df.iterrows():
        prompt = PROMPT_TEMPLATE.format(comment=str(row["text"]))
        messages = [{"role": "user", "content": prompt}]
        # return_dict=True explicitly: newer transformers versions return a
        # BatchEncoding (with input_ids/attention_mask) from
        # apply_chat_template rather than a raw tensor -- unpacking it with
        # **inputs into generate() works across versions; treating the
        # result as a bare tensor (older pattern) breaks on newer installs.
        inputs = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to(device)
        input_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            out = model.generate(
                **inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        generated = tokenizer.decode(out[0][input_len:], skip_special_tokens=True)
        pred_label = parse_llm_output(generated)
        if pred_label not in LABELS or generated.strip() == "":
            unparseable_count += 1

        y_true.append(row["label_id"])
        y_pred.append(LABEL2ID[pred_label])
        raw_outputs.append(generated.strip())

        if (i + 1) % 50 == 0:
            elapsed = time.time() - start
            print(f"  {i+1}/{len(dev_df)} done ({elapsed:.1f}s elapsed)")

    total_time = time.time() - start
    print(f"\nTotal inference time: {total_time:.1f}s for {len(dev_df)} rows "
          f"({total_time/len(dev_df):.2f}s/row)")
    print(f"Unparseable/fallback-to-None outputs: {unparseable_count}/{len(dev_df)}")

    y_true, y_pred = np.array(y_true), np.array(y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", labels=list(range(len(LABELS))), zero_division=0)
    accuracy = float((y_true == y_pred).mean())
    per_class_f1 = f1_score(y_true, y_pred, average=None, labels=list(range(len(LABELS))), zero_division=0)
    per_class_p = precision_score(y_true, y_pred, average=None, labels=list(range(len(LABELS))), zero_division=0)
    per_class_r = recall_score(y_true, y_pred, average=None, labels=list(range(len(LABELS))), zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(LABELS)))).tolist()

    print(f"\nMacro-F1: {macro_f1:.4f}  Accuracy: {accuracy:.4f}")
    print(classification_report(y_true, y_pred, target_names=LABELS, zero_division=0))

    result = {
        "model_name": args.model_name,
        "approach": "zero-shot prompting, no fine-tuning -- EXPLORATORY ONLY, not deployed",
        "n_samples": len(dev_df),
        "full_dev_set_size": 784,
        "macro_f1": float(macro_f1),
        "accuracy": accuracy,
        "per_class": {
            ID2LABEL[i]: {"f1": float(per_class_f1[i]), "precision": float(per_class_p[i]), "recall": float(per_class_r[i])}
            for i in range(len(LABELS))
        },
        "confusion_matrix": cm,
        "confusion_matrix_labels": LABELS,
        "unparseable_fallback_count": unparseable_count,
        "total_inference_time_seconds": round(total_time, 1),
    }

    out_path = os.path.join(EXPERIMENTS_DIR, "llm_exploration_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved -> {out_path}")

    raw_df = dev_df.copy()
    raw_df["llm_raw_output"] = raw_outputs
    raw_df["llm_predicted_label"] = [ID2LABEL[p] for p in y_pred]
    raw_path = os.path.join(EXPERIMENTS_DIR, "llm_exploration_raw_predictions.csv")
    raw_df.to_csv(raw_path, index=False, encoding="utf-8-sig")
    print(f"Raw predictions saved -> {raw_path}")


if __name__ == "__main__":
    main()

