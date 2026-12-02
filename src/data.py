from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
SPLIT_PATH = PROJECT_ROOT / "data" / "processed" / "split_indices.npz"

LABEL_COLUMNS = [
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate",
]


def load_train_data() -> pd.DataFrame:
    df = pd.read_csv(RAW_DATA_DIR / "train.csv")
    df["comment_text"] = df["comment_text"].fillna("")
    return df


def get_train_val_split(
    val_size: float = 0.2,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = load_train_data()

    if SPLIT_PATH.exists():
        splits = np.load(SPLIT_PATH)
        train_idx, val_idx = splits["train_indices"], splits["val_indices"]
    else:
        indices = np.arange(len(df))
        train_idx, val_idx = train_test_split(
            indices, test_size=val_size, random_state=seed, shuffle=True
        )
        SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)
        np.savez(SPLIT_PATH, train_indices=train_idx, val_indices=val_idx)

    return df.loc[train_idx].reset_index(drop=True), df.loc[val_idx].reset_index(
        drop=True
    )


def load_test_scored() -> pd.DataFrame:
    test_df = pd.read_csv(RAW_DATA_DIR / "test.csv")
    labels_df = pd.read_csv(RAW_DATA_DIR / "test_labels.csv")

    merged = test_df.merge(labels_df, on="id")
    valid_mask = (merged[LABEL_COLUMNS] != -1).all(axis=1)
    scored = merged.loc[valid_mask].reset_index(drop=True)
    scored["comment_text"] = scored["comment_text"].fillna("")
    return scored
