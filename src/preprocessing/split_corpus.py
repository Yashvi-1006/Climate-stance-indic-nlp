"""
split_corpus.py
----------------
Splits unified_corpus.csv into stratified train/dev (English seed),
before translation into Hindi/Bengali. No external ML dependency.
"""
import argparse, os
import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed")
IN_PATH = os.path.join(DATA_DIR, "unified_corpus.csv")
TRAIN_OUT = os.path.join(DATA_DIR, "train_seed.csv")
DEV_OUT = os.path.join(DATA_DIR, "dev_seed.csv")


def normalize_for_dedup(text):
    return " ".join(str(text).strip().lower().split())


def stratified_split(df, label_col, dev_frac, seed):
    rng = np.random.RandomState(seed)
    train_parts, dev_parts = [], []
    for label, group in df.groupby(label_col):
        idx = group.index.to_numpy().copy()
        rng.shuffle(idx)
        n_dev = max(1, int(round(len(idx) * dev_frac)))
        dev_idx, train_idx = idx[:n_dev], idx[n_dev:]
        dev_parts.append(df.loc[dev_idx])
        train_parts.append(df.loc[train_idx])
    train_df = pd.concat(train_parts).sample(frac=1, random_state=seed).reset_index(drop=True)
    dev_df = pd.concat(dev_parts).sample(frac=1, random_state=seed).reset_index(drop=True)
    return train_df, dev_df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev_frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_csv(IN_PATH, keep_default_na=False, na_values=[""])
    n_before = len(df)
    df["_dedup_key"] = df["text"].apply(normalize_for_dedup)
    before_dedup = len(df)
    df = df.drop_duplicates(subset="_dedup_key", keep="first")
    n_dupes_dropped = before_dedup - len(df)
    df = df.drop(columns=["_dedup_key"])
    print(f"Rows before dedup: {n_before}  |  duplicates dropped: {n_dupes_dropped}  |  after: {len(df)}")

    train_df, dev_df = stratified_split(df, "stance", args.dev_frac, args.seed)
    train_df.to_csv(TRAIN_OUT, index=False)
    dev_df.to_csv(DEV_OUT, index=False)

    print(f"\ntrain_seed.csv: {len(train_df)} rows")
    print(train_df["stance"].value_counts())
    print(f"\ndev_seed.csv: {len(dev_df)} rows")
    print(dev_df["stance"].value_counts())

    train_keys = set(train_df["text"].apply(normalize_for_dedup))
    dev_keys = set(dev_df["text"].apply(normalize_for_dedup))
    overlap = train_keys & dev_keys
    print(f"\nLeakage check -- overlap: {len(overlap)} (must be 0)")
    assert len(overlap) == 0

    print(f"\nSaved -> {TRAIN_OUT}\nSaved -> {DEV_OUT}")


if __name__ == "__main__":
    main()
