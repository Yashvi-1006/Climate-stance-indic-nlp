
"""
translate_corpus.py
--------------------
Independent implementation (climate-stance-indic-nlp project).

Translates the English seed splits (data/processed/{train_seed,dev_seed}.csv)
into Hindi and Bengali using IndicTrans2 (AI4Bharat, open-source, MIT-licensed
checkpoints, free, runs on a GPU -- no paid API).
  Model repo: https://github.com/AI4Bharat/IndicTrans2
  HF model: ai4bharat/indictrans2-en-indic-dist-200M

CORRECTNESS NOTE (confirmed bug found and fixed during development):
IndicTrans2's decoder uses a unified, Devanagari-based internal
representation for several target languages. Calling the model directly
and decoding its raw output (skipping IndicProcessor) produces Bengali
*vocabulary* rendered in Devanagari *script* -- a real correctness bug,
not a cosmetic one, confirmed by manual inspection of output (Bengali
column showed Devanagari letters, not Bengali Unicode U+0980-U+09FF) and
by AI4Bharat ecosystem documentation. IndicProcessor's postprocess_batch()
step is what performs the actual script conversion into genuine target-
script text and MUST be used -- it is not optional cosmetic
pre/post-processing. An earlier version of this script skipped it for
dependency-compatibility reasons; that version is a confirmed-wrong
approach and has been discarded.

DEPENDENCY NOTE: IndicTransToolkit (which provides IndicProcessor) pins
an old `transformers` version with APIs removed from modern transformers
releases (see github.com/VarunGumma/IndicTransToolkit/issues/29). This
conflicts with Kaggle/Colab's pre-installed package stack (built against
numpy>=2.x, modern transformers). The fix is to run this script inside an
ISOLATED virtual environment (numpy==1.26.4, transformers==4.38.2) that
does not touch the shared notebook environment -- see the accompanying
notebook setup cell. Run this script with that venv's python, e.g.:
  /kaggle/working/indictrans_env/bin/python3 translate_corpus.py ...

Why this translation step exists (ties to the project's locked-in dataset
plan): we have zero real labeled Hindi/Bengali training data, and the
instructor will never provide any -- the only training signal we can
build ourselves, honestly, is to translate the real, gold-labeled English
climate-stance corpus (GWSD + SemEval-2016) into Hindi/Bengali. Every
output row is tagged is_translated=True, source_dataset=<original>,
translation_model=IndicTrans2, per Requirement 9 (dataset disclosure).
We translate EVERY row (not a subsample) so Against -- the minority
class -- is not further thinned before imbalance mitigation (SMOTE /
class-weighted loss, already decided). We do NOT translate a test set
here -- per the locked-in plan, test data is a small set of REAL,
hand-labeled Hindi/Bengali YouTube comments, built separately, never
derived by translation.

Usage (inside the isolated venv, GPU recommended):
    python3 translate_corpus.py --split train_seed --batch_size 8
    python3 translate_corpus.py --split dev_seed --batch_size 8

Reads:  data/processed/{split}.csv
Writes: data/processed/{split}_hi_bn.csv  (long format: one row per
        original row per language)
        data/processed/{split}_spotcheck_sample.csv (human-review sample)
"""

import argparse
import os
import random

import pandas as pd
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

try:
    from IndicTransToolkit import IndicProcessor
except ImportError:
    from IndicTransToolkit.IndicTransToolkit import IndicProcessor

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed")

DEFAULT_MODEL = "ai4bharat/indictrans2-en-indic-dist-200M"
LANG_CODES = {"hindi": "hin_Deva", "bengali": "ben_Beng"}
SRC_LANG = "eng_Latn"
TRANSLATION_MODEL_NAME_FOR_DISCLOSURE = "IndicTrans2 (ai4bharat/indictrans2-en-indic-dist-200M), via IndicTransToolkit's IndicProcessor for pre/post-processing including target-script conversion"


def initialize_model_and_tokenizer(ckpt_dir: str, device: str, hf_token: str):
    print(f"Loading tokenizer + model: {ckpt_dir} (downloads weights on first run)")
    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir, trust_remote_code=True, token=hf_token)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        ckpt_dir, trust_remote_code=True, low_cpu_mem_usage=True, token=hf_token
    )
    model = model.to(device)
    model.eval()
    return tokenizer, model


def batch_translate(input_sentences, src_lang, tgt_lang, model, tokenizer, ip, device, batch_size, max_len=256):
    translations = []
    for i in range(0, len(input_sentences), batch_size):
        batch = input_sentences[i : i + batch_size]
        # preprocess_batch: numeral/punctuation normalization, entity
        # placeholder substitution, and the script-handling the model
        # needs on the INPUT side.
        batch = ip.preprocess_batch(batch, src_lang=src_lang, tgt_lang=tgt_lang)
        inputs = tokenizer(
            batch, truncation=True, padding="longest", max_length=max_len,
            return_tensors="pt", return_attention_mask=True,
        ).to(device)
        with torch.no_grad():
            generated_tokens = model.generate(
                **inputs, use_cache=True, min_length=0, max_length=max_len,
                num_beams=5, num_return_sequences=1,
            )
        generated_tokens = tokenizer.batch_decode(
            generated_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=True,
        )
        # postprocess_batch: THE critical step -- restores entity
        # placeholders AND converts the model's internal unified/
        # Devanagari-based representation into the genuine target
        # script (e.g. real Bengali Unicode for ben_Beng). Skipping
        # this produces Bengali words written in Devanagari letters --
        # a confirmed, real bug found during development of this script.
        translations += ip.postprocess_batch(generated_tokens, lang=tgt_lang)
        del inputs
        if device == "cuda":
            torch.cuda.empty_cache()
    return translations


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["train_seed", "dev_seed"])
    ap.add_argument("--model_name", default=DEFAULT_MODEL)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--spotcheck_n", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--hf_token", default=os.environ.get("HF_TOKEN", ""),
                     help="Hugging Face token with access to the gated IndicTrans2 repo. "
                          "Can also be set via the HF_TOKEN environment variable.")
    args = ap.parse_args()

    random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    if device == "cpu":
        print("WARNING: no GPU detected -- translation will be slow. "
              "Confirm the Colab/Kaggle runtime has a GPU accelerator enabled.")
    if not args.hf_token:
        print("WARNING: no HF token provided -- this will fail if the model repo is gated.")

    in_path = os.path.join(DATA_DIR, f"{args.split}.csv")
    df = pd.read_csv(in_path, keep_default_na=False, na_values=[""])
    print(f"Loaded {len(df)} rows from {in_path}")

    ip = IndicProcessor(inference=True)
    tokenizer, model = initialize_model_and_tokenizer(args.model_name, device, args.hf_token)

    all_rows = []
    texts = df["text"].astype(str).tolist()

    for lang_name, lang_code in LANG_CODES.items():
        print(f"\nTranslating to {lang_name} ({lang_code})...")
        translations = batch_translate(
            texts, SRC_LANG, lang_code, model, tokenizer, ip, device, args.batch_size
        )
        assert len(translations) == len(df)

        for (_, row), translated_text in zip(df.iterrows(), translations):
            all_rows.append({
                "sample_id": f"{row['sample_id']}_{lang_name}",
                "text": translated_text,
                "original_text": row["text"],
                "language": lang_name,
                "script": "devanagari" if lang_name == "hindi" else "bengali",
                "writing_style": "native",
                "stance": row["stance"],
                "source_dataset": row["source_dataset"],
                "source_sample_id": row["source_sample_id"],
                "target_claim": row["target_claim"],
                "is_translated": True,
                "is_synthetic": False,
                "annotation_status": "translated_from_gold",
                "translation_model": TRANSLATION_MODEL_NAME_FOR_DISCLOSURE,
                "agreement": row.get("agreement"),
            })
        print(f"  Done: {len(translations)} rows translated to {lang_name}")

    out_df = pd.DataFrame(all_rows)
    out_path = os.path.join(DATA_DIR, f"{args.split}_hi_bn.csv")
    # utf-8-sig adds a BOM so Excel on Windows opens Hindi/Bengali text
    # correctly instead of misinterpreting the encoding.
    out_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\nSaved -> {out_path}  ({len(out_df)} rows: {len(df)} original x 2 languages)")
    print(out_df["stance"].value_counts())
    print(out_df.groupby(["language", "stance"]).size())

    # Automated script-correctness check -- catches the exact bug found
    # during development (Bengali output rendered in Devanagari script)
    # before it can silently corrupt the dataset again.
    def script_of(text):
        scripts = set()
        for ch in str(text):
            if '\u0900' <= ch <= '\u097F':
                scripts.add('devanagari')
            elif '\u0980' <= ch <= '\u09FF':
                scripts.add('bengali')
        return scripts

    hindi_rows = out_df[out_df["language"] == "hindi"]
    bengali_rows = out_df[out_df["language"] == "bengali"]
    hindi_scripts = set().union(*hindi_rows["text"].apply(script_of)) if len(hindi_rows) else set()
    bengali_scripts = set().union(*bengali_rows["text"].apply(script_of)) if len(bengali_rows) else set()
    print(f"\nScript-correctness check -- hindi rows contain scripts: {hindi_scripts} (expect devanagari only)")
    print(f"Script-correctness check -- bengali rows contain scripts: {bengali_scripts} (expect bengali only)")
    if 'bengali' in hindi_scripts or 'devanagari' in bengali_scripts:
        print("WARNING: unexpected script mixing detected -- inspect output before trusting this file!")
    else:
        print("Script check PASSED: no cross-script contamination detected.")

    # Human-review spot-check sample -- stance preservation needs a human
    # judgment call, this script only makes spot-checking convenient.
    sample_ids = random.sample(range(len(df)), min(args.spotcheck_n, len(df)))
    spotcheck_rows = []
    for i in sample_ids:
        orig_row = df.iloc[i]
        hi_row = out_df[(out_df["source_sample_id"] == orig_row["source_sample_id"]) & (out_df["language"] == "hindi")]
        bn_row = out_df[(out_df["source_sample_id"] == orig_row["source_sample_id"]) & (out_df["language"] == "bengali")]
        spotcheck_rows.append({
            "stance_label": orig_row["stance"],
            "english_original": orig_row["text"],
            "hindi_translation": hi_row["text"].values[0] if len(hi_row) else "",
            "bengali_translation": bn_row["text"].values[0] if len(bn_row) else "",
        })
    spotcheck_df = pd.DataFrame(spotcheck_rows)
    spotcheck_path = os.path.join(DATA_DIR, f"{args.split}_spotcheck_sample.csv")
    spotcheck_df.to_csv(spotcheck_path, index=False, encoding="utf-8-sig")
    print(f"\nHuman-review spot-check sample ({len(spotcheck_df)} rows) saved -> {spotcheck_path}")
    print("ACTION REQUIRED: open this file and manually check that none of the translations flip the stance label.")


if __name__ == "__main__":
    main()

