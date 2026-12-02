import numpy as np
import torch
from sklearn.metrics import average_precision_score

from src.data import LABEL_COLUMNS


def _to_numpy(data) -> np.ndarray:
    if isinstance(data, torch.Tensor):
        return data.detach().cpu().numpy()
    return np.asarray(data)


def compute_pr_auc(
    y_true,
    y_prob,
    label_names: list[str] = LABEL_COLUMNS,
) -> dict:
    y_true = _to_numpy(y_true)
    y_prob = _to_numpy(y_prob)

    if y_true.ndim != 2 or y_prob.ndim != 2:
        raise ValueError("y_true and y_prob must be 2D arrays.")
    if y_true.shape != y_prob.shape:
        raise ValueError(f"Shape mismatch: {y_true.shape} vs {y_prob.shape}.")
    if y_true.shape[1] != len(label_names):
        raise ValueError("Column count does not match label_names.")
    if not np.isfinite(y_prob).all():
        raise ValueError("y_prob contains NaN or Inf.")
    if np.any((y_prob < 0.0) | (y_prob > 1.0)):
        raise ValueError("y_prob values must be in [0, 1].")
    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("y_true must contain only binary values (0 or 1).")

    per_label = {
        label: float(average_precision_score(y_true[:, i], y_prob[:, i]))
        for i, label in enumerate(label_names)
    }
    mean_pr_auc = float(np.mean(list(per_label.values())))

    return {
        "mean_pr_auc": mean_pr_auc,
        "per_label": per_label,
    }
