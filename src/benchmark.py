from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

from src.data import LABEL_COLUMNS, PROJECT_ROOT
from src.metrics import compute_pr_auc

LEADERBOARD_PATH = PROJECT_ROOT / "results" / "leaderboard.csv"


def evaluate_and_log(
    run_id: str,
    split: str,
    y_true,
    y_prob,
    notes: str = "",
    leaderboard_path: Path = LEADERBOARD_PATH,
    save: bool = True,
) -> dict:
    if split not in {"val", "test"}:
        raise ValueError("split must be 'val' or 'test'.")

    scores = compute_pr_auc(y_true, y_prob)

    row = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "run_id": run_id,
        "split": split,
        "mean_pr_auc": round(scores["mean_pr_auc"], 6),
        **{label: round(scores["per_label"][label], 6) for label in LABEL_COLUMNS},
        "notes": notes,
    }

    print(f"\n[{run_id} | {split}] Mean PR-AUC: {scores['mean_pr_auc']:.4f}")
    for label, val in scores["per_label"].items():
        print(f"  {label:15s}: {val:.4f}")

    if save:
        leaderboard_path.parent.mkdir(parents=True, exist_ok=True)
        row_df = pd.DataFrame([row])
        header = not leaderboard_path.exists()
        row_df.to_csv(leaderboard_path, mode="a", header=header, index=False)

    return scores
