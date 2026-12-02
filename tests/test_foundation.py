import numpy as np
import pandas as pd
import pytest

from src.benchmark import evaluate_and_log
from src.data import LABEL_COLUMNS, SPLIT_PATH, get_train_val_split, load_test_scored
from src.metrics import compute_pr_auc


def test_compute_pr_auc_perfect():
    y_true = np.array(
        [
            [1, 0, 1, 0, 1, 0],
            [0, 1, 0, 1, 0, 1],
        ]
    )
    y_prob = np.array(
        [
            [0.9, 0.1, 0.8, 0.2, 0.95, 0.05],
            [0.1, 0.9, 0.2, 0.8, 0.05, 0.95],
        ]
    )
    res = compute_pr_auc(y_true, y_prob)
    assert res["mean_pr_auc"] == pytest.approx(1.0)
    assert set(res["per_label"].keys()) == set(LABEL_COLUMNS)


def test_compute_pr_auc_rejects_invalid_probs():
    y_true = np.array([[1, 0, 0, 0, 0, 0], [0, 1, 1, 1, 1, 1]])
    y_bad = np.array([[1.5, 0.1, 0.1, 0.1, 0.1, 0.1], [0.1, 0.9, 0.9, 0.9, 0.9, 0.9]])
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        compute_pr_auc(y_true, y_bad)


def test_evaluate_and_log_writes_csv(tmp_path):
    y_true = np.array([[1, 0, 1, 0, 1, 0], [0, 1, 0, 1, 0, 1]])
    y_prob = np.array([[0.9, 0.1, 0.9, 0.1, 0.9, 0.1], [0.1, 0.9, 0.1, 0.9, 0.1, 0.9]])
    board = tmp_path / "leaderboard.csv"

    evaluate_and_log(
        "smoke_test", "val", y_true, y_prob, notes="test", leaderboard_path=board
    )

    df = pd.read_csv(board)
    assert len(df) == 1
    assert df.loc[0, "run_id"] == "smoke_test"
    assert df.loc[0, "mean_pr_auc"] == pytest.approx(1.0)


def test_split_has_no_leakage():
    splits = np.load(SPLIT_PATH)
    overlap = set(splits["train_indices"]).intersection(set(splits["val_indices"]))
    assert len(overlap) == 0

    train_df, val_df = get_train_val_split()
    assert len(train_df) == len(splits["train_indices"])
    assert len(val_df) == len(splits["val_indices"])


def test_scored_test_has_no_unscored_rows():
    test_df = load_test_scored()
    assert len(test_df) == 63978
    assert (test_df[LABEL_COLUMNS].values != -1).all()
