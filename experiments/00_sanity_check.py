import random
from functools import partial

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.data import LABEL_COLUMNS, get_train_val_split
from src.dl.dataset import ToxicCommentDataset, collate_fn
from src.dl.model import ToxicCommentBiLSTM
from src.dl.text import build_vocabulary
from src.dl.trainer import predict, train_one_epoch
from src.metrics import compute_pr_auc


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_diverse_slice(df: pd.DataFrame, n_samples: int = 16) -> pd.DataFrame:
    """Pick a tiny slice containing positives for every label plus clean comments."""
    selected: list[int] = []

    for col in LABEL_COLUMNS:
        pos_indices = df.index[df[col] == 1].tolist()
        for idx in pos_indices:
            if idx not in selected:
                selected.append(idx)
                break

    clean_indices = df.index[df[LABEL_COLUMNS].sum(axis=1) == 0].tolist()
    for idx in clean_indices:
        if len(selected) >= n_samples:
            break
        if idx not in selected:
            selected.append(idx)

    return df.loc[selected].reset_index(drop=True)


def visualize_batch(loader: DataLoader, vocab) -> None:
    print("=" * 60)
    print("1. POST-TRANSFORMATION BATCH VISUALIZATION")
    print("=" * 60)

    batch = next(iter(loader))
    for key, tensor in batch.items():
        print(
            f"  {key:15s} | shape: {tuple(tensor.shape)!s:12s} | dtype: {tensor.dtype}"
        )

    print("\nSample 0 inspection:")
    length_0 = int(batch["lengths"][0].item())
    ids_0 = batch["input_ids"][0, :length_0].tolist()
    decoded_0 = vocab.decode(ids_0)
    labels_0 = dict(zip(LABEL_COLUMNS, batch["labels"][0].int().tolist()))

    print(
        f"  Active length  : {length_0} (padded batch width: {batch['input_ids'].size(1)})"
    )
    print(f"  Token IDs [:15]: {ids_0[:15]}")
    print(f"  Decoded   [:15]: {decoded_0[:15]}")
    print(f"  Labels         : {labels_0}\n")


def run_overfit_check(tiny_df: pd.DataFrame, vocab, device: torch.device) -> None:
    print("=" * 60)
    print(f"2. OVERFIT SANITY CHECK ({len(tiny_df)} SAMPLES)")
    print("=" * 60)

    pad_collate = partial(collate_fn, pad_id=vocab.pad_id)
    tiny_loader = DataLoader(
        ToxicCommentDataset(tiny_df, vocab, max_length=128),
        batch_size=len(tiny_df),
        shuffle=False,
        collate_fn=pad_collate,
    )

    # dropout=0.0 ensures deterministic memorization during the sanity check
    model = ToxicCommentBiLSTM(
        vocab_size=len(vocab),
        embedding_dim=64,
        hidden_size=64,
        dropout=0.0,
        pad_id=vocab.pad_id,
    ).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    loss = float("inf")

    for step in range(1, 151):
        loss = train_one_epoch(model, tiny_loader, criterion, optimizer, device)
        if step in {1, 25, 50, 100, 150}:
            y_true, y_prob = predict(model, tiny_loader, device)
            acc = ((y_prob >= 0.5).float() == y_true).float().mean().item() * 100.0
            pr_auc = compute_pr_auc(y_true, y_prob)["mean_pr_auc"]
            print(
                f"  Step {step:3d}/150 | Loss: {loss:.6f} | "
                f"Exact Match Acc: {acc:6.2f}% | Mean PR-AUC: {pr_auc:.4f}"
            )

    y_true, y_prob = predict(model, tiny_loader, device)
    final_acc = ((y_prob >= 0.5).float() == y_true).float().mean().item() * 100.0
    final_pr_auc = compute_pr_auc(y_true, y_prob)["mean_pr_auc"]

    assert loss < 0.01, f"Expected near-zero loss, got {loss:.6f}"
    assert final_acc == 100.0, f"Expected 100% accuracy, got {final_acc:.2f}%"
    assert np.isclose(final_pr_auc, 1.0), f"Expected PR-AUC 1.0, got {final_pr_auc:.4f}"
    print(
        "\nSanity check PASSED: gradients flow, shapes align, and pipeline memorizes 16/16 samples."
    )


def main() -> None:
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_df, _ = get_train_val_split()
    vocab = build_vocabulary(
        train_df["comment_text"], min_freq=2, max_vocab_size=30_000
    )

    tiny_df = select_diverse_slice(train_df, n_samples=16)
    pad_collate = partial(collate_fn, pad_id=vocab.pad_id)
    sample_loader = DataLoader(
        ToxicCommentDataset(tiny_df, vocab, max_length=128),
        batch_size=8,
        shuffle=False,
        collate_fn=pad_collate,
    )

    visualize_batch(sample_loader, vocab)
    run_overfit_check(tiny_df, vocab, device)


if __name__ == "__main__":
    main()
