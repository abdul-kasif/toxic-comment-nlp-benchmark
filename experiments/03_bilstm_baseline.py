import argparse
import random
import time
from functools import partial

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.benchmark import evaluate_and_log
from src.data import PROJECT_ROOT, get_train_val_split, load_test_scored
from src.dl.dataset import ToxicCommentDataset, collate_fn
from src.dl.model import ToxicCommentBiLSTM
from src.dl.text import build_vocabulary
from src.dl.trainer import evaluate, predict, train_one_epoch
from src.metrics import compute_pr_auc


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--eval-test", action="store_true")
    args = parser.parse_args()

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_id = "03_bilstm_baseline"

    train_df, val_df = get_train_val_split()
    vocab = build_vocabulary(
        train_df["comment_text"], min_freq=2, max_vocab_size=30_000
    )

    pad_collate = partial(collate_fn, pad_id=vocab.pad_id)
    train_loader = DataLoader(
        ToxicCommentDataset(train_df, vocab, max_length=300),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=pad_collate,
    )
    val_loader = DataLoader(
        ToxicCommentDataset(val_df, vocab, max_length=300),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=pad_collate,
    )

    model = ToxicCommentBiLSTM(
        vocab_size=len(vocab),
        embedding_dim=100,
        hidden_size=128,
        dropout=0.3,
        pad_id=vocab.pad_id,
    ).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    ckpt_path = PROJECT_ROOT / "models" / f"{run_id}_best.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    best_pr_auc = -1.0
    best_epoch = 0

    print(
        f"Training {run_id} on {device} | Vocab: {len(vocab)} | Params: {sum(p.numel() for p in model.parameters()):,}"
    )

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss = evaluate(model, val_loader, criterion, device)
        y_val_true, y_val_prob = predict(model, val_loader, device)
        val_pr_auc = compute_pr_auc(y_val_true, y_val_prob)["mean_pr_auc"]
        elapsed = time.perf_counter() - t0

        status = ""
        if val_pr_auc > best_pr_auc:
            best_pr_auc = val_pr_auc
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_pr_auc": val_pr_auc,
                },
                ckpt_path,
            )
            status = "* best"

        print(
            f"Epoch {epoch}/{args.epochs} | Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | Val PR-AUC: {val_pr_auc:.4f} | "
            f"Time: {elapsed:.1f}s {status}"
        )

    # Reload best checkpoint and log to leaderboard
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    y_val_true, y_val_prob = predict(model, val_loader, device)

    notes = (
        f"emb=100, hid=128, bs={args.batch_size}, lr={args.lr}, best_epoch={best_epoch}"
    )
    evaluate_and_log(run_id, "val", y_val_true, y_val_prob, notes=notes)

    if args.eval_test:
        test_df = load_test_scored()
        test_loader = DataLoader(
            ToxicCommentDataset(test_df, vocab, max_length=300),
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=pad_collate,
        )
        y_test_true, y_test_prob = predict(model, test_loader, device)
        evaluate_and_log(run_id, "test", y_test_true, y_test_prob, notes=notes)


if __name__ == "__main__":
    main()
