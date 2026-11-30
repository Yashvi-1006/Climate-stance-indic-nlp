
"""
train_transformer.py
---------------------
Independent implementation (climate-stance-indic-nlp project), Phase 5.

Fine-tunes a multilingual transformer encoder (default: MuRIL,
google/muril-base-cased -- pretrained on 17 Indian languages including
Hindi and Bengali, purpose-built for this task) for 3-class stance
classification (Favour/Against/None).

This is an INDEPENDENT implementation. It is informed by engineering
lessons learned auditing the reference repository
(climate-stance-fire2026/phase3_baselines/train_baseline.py) during the
project's Part 3 audit, specifically two documented, real bugs the
reference project found and fixed -- both deliberately avoided here from
the start:
  1. Tokenizer-not-saved bug: Trainer's checkpoint can silently omit
     tokenizer files unless the tokenizer is explicitly re-saved after
     training, causing garbage predictions downstream with no error
     raised. Fixed here by explicitly calling tokenizer.save_pretrained()
     on the best checkpoint path.
  2. "None"-as-null bug: pandas' read_csv treats the literal string
     "None" (one of our three REAL class labels) as a missing-value
     sentinel by default. Every CSV read in this project uses
     keep_default_na=False, na_values=[""] to guard against this.

Trains on the Hindi+Bengali TRANSLATED data (train_seed_hi_bn.csv),
evaluates on the translated dev split (dev_seed_hi_bn.csv) -- same
honest caveat as Phase 4: these are translated-text numbers, not
native-comment numbers, and are reported as such.

IMBALANCE HANDLING (locked in with the user): class-weighted loss,
computed from the actual training-label distribution, NOT SMOTE --
SMOTE requires a numeric feature space to interpolate within; raw text
or a transformer's internal embeddings are not a scientifically
defensible space for that interpolation. This is the correct,
locked-in alternative for transformer fine-tuning specifically (SMOTE
was reserved for the TF-IDF traditional baselines in Phase 4, where it
is valid).

Usage (plain Kaggle/Colab Python environment with a GPU; NOT the
isolated IndicTrans2 venv -- this phase needs transformers + torch only,
no IndicTransToolkit):
    pip install transformers torch scikit-learn pandas
    python3 train_transformer.py --model muril
    python3 train_transformer.py --model indicbertv2   # optional, time permitting

Reads:  data/processed/{train_seed_hi_bn, dev_seed_hi_bn}.csv
Writes: experiments/transformer_results.json
        experiments/checkpoints/<model_key>/  (best checkpoint + tokenizer)
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.metrics import (
    f1_score, precision_score, recall_score, confusion_matrix, classification_report,
)
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    TrainingArguments, Trainer, EarlyStoppingCallback,
)

ROOT_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "..")
DATA_DIR = os.path.join(ROOT_DIR, "data", "processed")
EXPERIMENTS_DIR = os.path.join(ROOT_DIR, "experiments")
CHECKPOINT_ROOT = os.path.join(EXPERIMENTS_DIR, "checkpoints")

TRAIN_PATH = os.path.join(DATA_DIR, "train_seed_hi_bn.csv")
DEV_PATH = os.path.join(DATA_DIR, "dev_seed_hi_bn.csv")

LABELS = ["Against", "Favour", "None"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for l, i in LABEL2ID.items()}

MODELS = {
    "muril": "google/muril-base-cased",
    "indicbertv2": "ai4bharat/IndicBERTv2-MLM-only",
    "xlm-roberta-base": "xlm-roberta-base",
}

MAX_LEN = 128
RANDOM_SEED = 42


class StanceDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=MAX_LEN):
        self.texts = list(texts)
        self.labels = list(labels)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            str(self.texts[idx]), truncation=True, padding="max_length",
            max_length=self.max_len, return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def compute_class_weights(labels, num_classes):
    """Inverse-frequency class weights for the loss function -- the
    locked-in imbalance-handling technique for transformer fine-tuning
    (SMOTE is reserved for the TF-IDF traditional baselines, where it is
    a scientifically valid technique; it is not here)."""
    counts = np.bincount(labels, minlength=num_classes)
    counts = np.where(counts == 0, 1, counts)  # avoid div-by-zero
    weights = len(labels) / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float)


class WeightedTrainer(Trainer):
    def __init__(self, *args, class_weights=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        weight = self.class_weights.to(logits.device) if self.class_weights is not None else None
        loss_fct = torch.nn.CrossEntropyLoss(weight=weight)
        loss = loss_fct(logits.view(-1, len(LABELS)), labels.view(-1))
        return (loss, outputs) if return_outputs else loss


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    macro_f1 = f1_score(labels, preds, average="macro", labels=list(range(len(LABELS))), zero_division=0)
    metrics = {"macro_f1": macro_f1}
    per_class_f1 = f1_score(labels, preds, average=None, labels=list(range(len(LABELS))), zero_division=0)
    for i, lbl in enumerate(LABELS):
        metrics[f"f1_{lbl}"] = per_class_f1[i]
    return metrics


def full_eval_report(trainer, dataset, dev_df):
    preds_output = trainer.predict(dataset)
    preds = np.argmax(preds_output.predictions, axis=-1)
    labels = dev_df["label_id"].values

    macro_f1 = f1_score(labels, preds, average="macro", labels=list(range(len(LABELS))), zero_division=0)
    per_class_f1 = f1_score(labels, preds, average=None, labels=list(range(len(LABELS))), zero_division=0)
    per_class_p = precision_score(labels, preds, average=None, labels=list(range(len(LABELS))), zero_division=0)
    per_class_r = recall_score(labels, preds, average=None, labels=list(range(len(LABELS))), zero_division=0)
    cm = confusion_matrix(labels, preds, labels=list(range(len(LABELS)))).tolist()
    accuracy = float((preds == labels).mean())

    result = {
        "macro_f1": float(macro_f1),
        "accuracy": accuracy,
        "per_class": {
            ID2LABEL[i]: {"f1": float(per_class_f1[i]), "precision": float(per_class_p[i]), "recall": float(per_class_r[i])}
            for i in range(len(LABELS))
        },
        "confusion_matrix": cm,
        "confusion_matrix_labels": LABELS,
    }

    per_lang = {}
    for lang in dev_df["language"].dropna().unique():
        mask = (dev_df["language"] == lang).values
        if mask.sum() < 5:
            continue
        lang_labels = labels[mask]
        lang_preds = preds[mask]
        per_lang[lang] = {
            "macro_f1": float(f1_score(lang_labels, lang_preds, average="macro", labels=list(range(len(LABELS))), zero_division=0)),
            "n": int(mask.sum()),
        }
    result["per_language"] = per_lang

    print(f"\nMacro-F1: {macro_f1:.4f}  Accuracy: {accuracy:.4f}")
    print(classification_report(labels, preds, target_names=LABELS, zero_division=0))
    return result


def run_one(model_key, model_name, epochs, batch_size, lr, hf_token):
    print(f"\n{'='*70}\nTRAINING: {model_key} ({model_name})\n{'='*70}")

    train_df = pd.read_csv(TRAIN_PATH, keep_default_na=False, na_values=[""])
    dev_df = pd.read_csv(DEV_PATH, keep_default_na=False, na_values=[""])
    train_df["label_id"] = train_df["stance"].map(LABEL2ID)
    dev_df["label_id"] = dev_df["stance"].map(LABEL2ID)
    print(f"train: {len(train_df)} | dev: {len(dev_df)}")

    tokenizer = AutoTokenizer.from_pretrained(model_name, token=hf_token or None)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID,
        token=hf_token or None,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    print(f"Using device: {device}")

    train_ds = StanceDataset(train_df["text"], train_df["label_id"], tokenizer)
    dev_ds = StanceDataset(dev_df["text"], dev_df["label_id"], tokenizer)

    class_weights = compute_class_weights(train_df["label_id"].values, len(LABELS))
    print(f"Class weights (inverse frequency): {dict(zip(LABELS, class_weights.tolist()))}")

    output_dir = os.path.join(CHECKPOINT_ROOT, model_key)
    os.makedirs(output_dir, exist_ok=True)

    args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 2,
        learning_rate=lr,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=3,  # not 1 -- with load_best_model_at_end, limit=1
                              # risks the best checkpoint being pruned before load
                              # (documented lesson from the reference-repo audit)
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_steps=50,
        seed=RANDOM_SEED,
        report_to=[],
    )

    early_stop_cb = EarlyStoppingCallback(early_stopping_patience=2)
    trainer = WeightedTrainer(
        model=model, args=args, train_dataset=train_ds, eval_dataset=dev_ds,
        compute_metrics=compute_metrics, processing_class=tokenizer,
        callbacks=[early_stop_cb], class_weights=class_weights,
    )

    start = time.time()
    trainer.train()
    train_time = time.time() - start
    print(f"\nTraining time: {train_time:.1f}s")
    print(f"Best checkpoint: {trainer.state.best_model_checkpoint}")
    print(f"Best dev macro_f1 during training: {trainer.state.best_metric}")

    # Documented lesson from the reference-repo audit: explicitly re-save
    # the tokenizer to the best checkpoint. Without this, a checkpoint can
    # silently lack tokenizer files, causing garbage predictions downstream
    # with no error raised.
    if trainer.state.best_model_checkpoint:
        tokenizer.save_pretrained(trainer.state.best_model_checkpoint)
        print(f"Tokenizer explicitly saved to {trainer.state.best_model_checkpoint}")

    trainer.remove_callback(EarlyStoppingCallback)

    result = full_eval_report(trainer, dev_ds, dev_df)
    result["train_time_seconds"] = round(train_time, 1)
    result["model_name"] = model_name
    result["imbalance_technique"] = "class-weighted cross-entropy loss (inverse frequency)"
    result["best_checkpoint"] = trainer.state.best_model_checkpoint
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS.keys()), default="muril")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--hf_token", default=os.environ.get("HF_TOKEN", ""),
                     help="Only needed for gated models; MuRIL/XLM-R/IndicBERTv2 are not gated.")
    args = ap.parse_args()

    os.makedirs(EXPERIMENTS_DIR, exist_ok=True)
    results_path = os.path.join(EXPERIMENTS_DIR, "transformer_results.json")
    all_results = {}
    if os.path.exists(results_path):
        with open(results_path, "r", encoding="utf-8") as f:
            all_results = json.load(f)

    result = run_one(args.model, MODELS[args.model], args.epochs, args.batch_size, args.lr, args.hf_token)
    all_results[args.model] = result

    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved -> {results_path}")


if __name__ == "__main__":
    main()

