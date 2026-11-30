
"""
streamlit_app.py
------------------
Independent implementation (climate-stance-indic-nlp project), Phase 8.

Streamlit app for Streamlit Community Cloud -- the deployed web
interface/API required by the instructor's email Requirement 1. Switched
to this platform after discovering (verified against Hugging Face's own
current documentation) that Hugging Face Spaces now requires a PRO
subscription to create a Gradio/Docker Space on CPU hardware; only
Static Spaces remain free for personal accounts, and Static Spaces
cannot run PyTorch/Transformers at all (confirmed: "the regular
Transformers library is not compatible with browser environments" --
Gradio's own documentation). Streamlit Community Cloud remains free for
public apps and runs real server-side Python, so this is a direct,
disclosed platform substitution, not a reduced-functionality workaround
-- the underlying model-loading and prediction logic is unchanged from
app/app.py (the original Gradio version, kept in the repo as a reference
even though it can no longer be deployed on HF Spaces' free tier).

Loads the MuRIL checkpoint (Phase 5) directly from Hugging Face Hub --
the same model evaluated in Phase 3 Stage 3 (real YouTube test,
Macro-F1 0.5161) and Phase 5 (translated dev, Macro-F1 0.6204).

Two interaction modes, matching the original app.py spec:
1. Single-text box: paste one comment, get back {Favour, Against, None}
   + per-class confidence.
2. CSV upload: upload input.csv (Id, text columns), download
   output_14.csv (Id, label) in the exact Requirement 4 format.

GROUP_ID = 14, per the project's confirmed group assignment.

Usage:
    streamlit run streamlit_app.py          (local testing)
Deployment: push this file + requirements.txt to a GitHub repo, then
    connect that repo on share.streamlit.io (free, no paid tier).
"""

import os

import pandas as pd
import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_REPO = os.environ.get("MODEL_CHECKPOINT", "PASTE_YOUR_HF_USERNAME/climate-stance-muril")
GROUP_ID = "14"
LABELS = ["Against", "Favour", "None"]
MAX_LEN = 128

st.set_page_config(page_title="Climate Stance Detection (Hindi/Bengali)", layout="centered")


@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_REPO)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_REPO)
    model.eval()
    id2label_model = model.config.id2label
    canonical = {l.lower(): l for l in LABELS}
    id2label_model = {k: canonical.get(str(v).strip().lower(), str(v)) for k, v in id2label_model.items()}
    return tokenizer, model, id2label_model


tokenizer, model, id2label_model = load_model()


@torch.no_grad()
def predict_single(text: str):
    text = (text or "").strip()
    if not text:
        return "None", {"Favour": 0.0, "Against": 0.0, "None": 1.0}
    enc = tokenizer(text, truncation=True, padding=True, max_length=MAX_LEN, return_tensors="pt")
    logits = model(**enc).logits
    probs = torch.softmax(logits, dim=-1)[0].tolist()
    pred_id = int(torch.argmax(logits, dim=-1)[0])
    pred_label = id2label_model[pred_id]
    prob_dict = {id2label_model[i]: round(probs[i], 4) for i in range(len(LABELS))}
    return pred_label, prob_dict


@torch.no_grad()
def predict_csv(df: pd.DataFrame):
    original_ids = df["Id"].tolist()
    texts = [str(t) if pd.notna(t) and str(t).strip() != "" else "" for t in df["text"].tolist()]

    predictions = []
    batch_size = 16
    progress = st.progress(0)
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tokenizer(batch, truncation=True, padding=True, max_length=MAX_LEN, return_tensors="pt")
        logits = model(**enc).logits
        pred_ids = logits.argmax(dim=-1).tolist()
        predictions.extend(id2label_model[p] for p in pred_ids)
        progress.progress(min(1.0, (i + batch_size) / len(texts)))

    return pd.DataFrame({"Id": original_ids, "label": predictions})


st.title("Climate Stance Detection — Hindi & Bengali")
st.markdown(
    'Classifies a Hindi/Bengali (or English) comment\'s stance toward: '
    '*"Climate change and global warming is a serious concern."*\n\n'
    "**Model**: MuRIL (fine-tuned, class-weighted loss) · CSET 346 NLP Project · Group ID 14"
)

tab1, tab2 = st.tabs(["Single comment", "Batch CSV (input.csv → output_14.csv)"])

with tab1:
    text_input = st.text_area("Comment (Hindi, Bengali, or English)", height=100)
    if st.button("Classify", key="single_classify"):
        label, probs = predict_single(text_input)
        st.success(f"Predicted stance: **{label}**")
        st.json(probs)

with tab2:
    st.markdown(
        "Upload a CSV with columns **Id** and **text**. "
        f"Download predictions as **output_{GROUP_ID}.csv** (columns: Id, label)."
    )
    uploaded_file = st.file_uploader("Upload input.csv", type=["csv"])
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file, keep_default_na=False, na_values=[""])
        except Exception as e:
            st.error(f"Could not read the uploaded file as CSV: {e}")
            df = None

        if df is not None:
            required_cols = {"Id", "text"}
            missing = required_cols - set(df.columns)
            if missing:
                st.error(f"Uploaded CSV is missing required column(s): {missing}. Expected columns: Id, text.")
            else:
                if st.button("Generate predictions", key="batch_predict"):
                    out_df = predict_csv(df)
                    st.success(
                        f"Processed {len(out_df)} rows. "
                        f"Label distribution: {out_df['label'].value_counts().to_dict()}"
                    )
                    st.dataframe(out_df.head(20))
                    csv_bytes = out_df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        label=f"Download output_{GROUP_ID}.csv",
                        data=csv_bytes,
                        file_name=f"output_{GROUP_ID}.csv",
                        mime="text/csv",
                    )

