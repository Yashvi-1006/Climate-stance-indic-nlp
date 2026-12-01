# Model Architecture Diagram

This diagram represents the **actual implemented** pipeline for this project —
not a theoretical proposal, and not modeled on the instructor's sample diagram's
internal modules (that sample depicts an unrelated remote-sensing / multi-label
image-classification architecture — Feature Extraction → Context Processing →
GCN-based Dual Graph Network — none of which belong to a text stance-classification
task; its presentation style only is used for inspiration).

---

## 1. End-to-end system overview

```mermaid
flowchart TD
    A[Input: Hindi/Bengali/English comment] --> B[Text Normalization]
    B --> C[Tokenization<br/>MuRIL WordPiece tokenizer]
    C --> D[Multilingual Encoder<br/>MuRIL - google/muril-base-cased]
    D --> E[Classification Head<br/>Linear layer, 3 classes]
    E --> F{Softmax}
    F --> G1[Favour]
    F --> G2[Against]
    F --> G3[None]
    F --> H[Confidence score per class]
```

**Components:**

| Component | Description |
|---|---|
| **Text Normalization** | Whitespace collapsing, basic punctuation/quote normalization (see `src/translation/translate_corpus.py:basic_normalize` and `src/inference/predict.py`) |
| **Tokenization** | MuRIL's own WordPiece tokenizer (via Hugging Face `AutoTokenizer`), max sequence length 128 tokens |
| **Multilingual Encoder** | `google/muril-base-cased` — a BERT-based encoder pretrained on 17 Indian languages including Hindi and Bengali, fine-tuned end-to-end on our translated Hindi/Bengali training data |
| **Classification Head** | Single linear layer mapping the encoder's pooled `[CLS]` representation to 3 logits (Against / Favour / None) |
| **Output** | Argmax label + per-class softmax probability (confidence), as returned by `predict.py` and the deployed app |

---

## 2. Training architecture

```mermaid
flowchart TD
    subgraph Data Preparation
        A1[GWSD + SemEval-2016<br/>English seed corpus, 2852 rows] --> A2[Leakage-safe stratified split<br/>train_seed / dev_seed]
        A2 --> A3[IndicTrans2 translation<br/>English to Hindi + Bengali]
        A3 --> A4[train_seed_hi_bn.csv<br/>4438 rows]
        A3 --> A5[dev_seed_hi_bn.csv<br/>784 rows]
    end

    subgraph Training Loop
        A4 --> B1[MuRIL encoder + classification head]
        B1 --> B2[Class-weighted cross-entropy loss<br/>inverse frequency weighting]
        B2 --> B3[AdamW optimizer, lr=2e-5, 5 epochs]
        B3 --> B4[Early stopping on dev Macro-F1<br/>patience=2]
        A5 -.eval each epoch.-> B4
        B4 --> C1[Best checkpoint selected<br/>by dev Macro-F1]
    end

    C1 --> D1[Tokenizer explicitly re-saved<br/>to best checkpoint]
    D1 --> E1[Checkpoint pushed to<br/>Hugging Face Hub]
```

**Imbalance handling**: class-weighted loss (inverse frequency), not SMOTE —
SMOTE is reserved for the traditional TF-IDF baselines, where it operates on a
genuine numeric feature space; it is not scientifically valid on raw text or a
transformer's internal embeddings.

---

## 3. Inference architecture (`predict.py`)

```mermaid
flowchart TD
    A[input.csv<br/>columns: Id, text] --> B[Validate columns exist]
    B --> C[Load MuRIL checkpoint<br/>from Hugging Face Hub]
    C --> D[Batch tokenize all rows]
    D --> E[Model forward pass<br/>argmax per row]
    E --> F[Map label ids to exact spelling<br/>Favour / Against / None]
    F --> G[Validate: row count, ID match,<br/>label set, row order preserved]
    G --> H[output_14.csv<br/>columns: Id, label]
```

Every row receives a prediction — no row is silently dropped, even if its
text is empty (defaults safely rather than crashing). The script refuses to
write an invalid output file if any produced label falls outside the three
allowed values.

---

## 4. Deployment architecture

```mermaid
flowchart LR
    subgraph "Hugging Face Hub"
        M[MuRIL fine-tuned checkpoint]
    end

    subgraph "Streamlit Community Cloud"
        S1[streamlit_app.py] --> S2[Load model from HF Hub<br/>on app startup, cached]
        S2 --> S3{User interaction}
        S3 -->|Single comment| S4[Text box -> prediction + confidence]
        S3 -->|Batch CSV| S5[Upload input.csv -> download output_14.csv]
    end

    M -.loaded at runtime.-> S2
    U[User's browser] --> S1
```

The deployed app loads the same model, through the same tokenization/inference
logic as `predict.py` — there is one prediction code path, not two divergent
ones between the offline script and the web app.

---

## 5. Notes on design decisions

- **Relevance detection is not a separate task.** The three-class scheme
  (Favour/Against/None) already folds "unrelated/no clear stance" into
  `None`, per the official assignment's label definitions — a separate binary
  relevance-detection stage was considered and rejected as unnecessary
  complexity for this label scheme.
- **Shared encoder, not per-language models.** MuRIL's own multilingual
  pretraining already spans Hindi and Bengali, so one fine-tuned encoder
  handles both languages rather than training separate per-language models.
- **No GCN / image-processing components.** The instructor's sample diagram's
  internal modules belong to an unrelated computer-vision architecture and are
  not part of this text-classification pipeline.
