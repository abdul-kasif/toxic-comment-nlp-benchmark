import argparse
import random
import time
from functools import partial
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.benchmark import evaluate_and_log
from src.data import LABEL_COLUMNS, PROJECT_ROOT, get_train_val_split, load_test_scored
from src.dl.dataset import ToxicCommentDataset, collate_fn
from src.dl.embeddings import build_fasttext_embedding_matrix
from src.dl.model import ToxicCommentBiLSTMFastTextAttention
from src.dl.text import build_vocabulary
from src.dl.trainer import evaluate, predict, train_one_epoch
from src.metrics import compute_pr_auc

EX05_TOP5_FAILURES = [13904, 28556, 22133, 22558, 19162]


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_training_curves(history: dict, best_epoch: int, out_path: Path) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    fig = plt.figure(figsize=(15, 4.5))

    ax_loss = fig.add_subplot(1, 3, 1)
    ax_loss.plot(epochs, history["train_loss"], marker="o", label="Train Loss")
    ax_loss.plot(epochs, history["val_loss"], marker="s", label="Val Loss")
    ax_loss.axvline(
        best_epoch,
        color="gray",
        linestyle="--",
        alpha=0.7,
        label=f"Best (Ep {best_epoch})",
    )
    ax_loss.set_title("BCE Loss Curve")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss")
    ax_loss.legend()
    ax_loss.grid(True, alpha=0.3)

    ax_pr = fig.add_subplot(1, 3, 2)
    ax_pr.plot(
        epochs,
        history["val_pr_auc"],
        marker="o",
        color="green",
        label="Val Mean PR-AUC",
    )
    ax_pr.axvline(
        best_epoch,
        color="gray",
        linestyle="--",
        alpha=0.7,
        label=f"Best ({max(history['val_pr_auc']):.4f})",
    )
    ax_pr.set_title("Validation Mean PR-AUC")
    ax_pr.set_xlabel("Epoch")
    ax_pr.set_ylabel("Mean PR-AUC")
    ax_pr.legend()
    ax_pr.grid(True, alpha=0.3)

    ax_lr = fig.add_subplot(1, 3, 3)
    ax_lr.plot(epochs, history["lr_emb"], marker="^", color="purple", label="Emb LR")
    ax_lr.plot(epochs, history["lr_head"], marker="v", color="orange", label="Head LR")
    ax_lr.set_title("OneCycleLR Schedule")
    ax_lr.set_xlabel("Epoch")
    ax_lr.set_ylabel("Learning Rate")
    ax_lr.legend()
    ax_lr.grid(True, alpha=0.3)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def inspect_previous_failures(
    val_df, y_true: torch.Tensor, y_prob: torch.Tensor
) -> None:
    print("\n" + "=" * 70)
    print("BEFORE/AFTER CHECK ON EXP 05 TOP-5 <unk> FAILURE CASES")
    print("=" * 70)
    for idx in EX05_TOP5_FAILURES:
        true_labels = [
            LABEL_COLUMNS[i] for i in range(len(LABEL_COLUMNS)) if y_true[idx, i] == 1
        ]
        pred_str = ", ".join(
            f"{LABEL_COLUMNS[i]}={y_prob[idx, i].item():.3f}"
            for i in range(len(LABEL_COLUMNS))
        )
        preview = val_df.loc[idx, "comment_text"].replace("\n", " ")[:140]
        print(f"\nVal Index {idx} | True: {true_labels}")
        print(f"  New Probs: {pred_str}")
        print(f"  Comment  : {preview}...")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--emb-lr", type=float, default=2e-4)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--token-dropout", type=float, default=0.10)
    parser.add_argument("--subword-buckets", type=int, default=10_000)
    parser.add_argument("--max-ngrams", type=int, default=24)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--eval-test", action="store_true")
    args = parser.parse_args()

    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    run_id = "08_bilstm_fasttext_attention"

    train_df, val_df = get_train_val_split()
    vocab = build_vocabulary(
        train_df["comment_text"],
        min_freq=2,
        max_vocab_size=30_000,
        lowercase=True,
        normalize=True,
    )

    fasttext_matrix = build_fasttext_embedding_matrix(vocab)

    pad_collate = partial(collate_fn, pad_id=vocab.pad_id)
    pin = device.type == "cuda"

    train_loader = DataLoader(
        ToxicCommentDataset(
            train_df,
            vocab,
            max_length=300,
            token_dropout_prob=args.token_dropout,
            use_subwords=True,
            num_subword_buckets=args.subword_buckets,
            max_ngrams=args.max_ngrams,
        ),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin,
        collate_fn=pad_collate,
    )
    val_loader = DataLoader(
        ToxicCommentDataset(
            val_df,
            vocab,
            max_length=300,
            token_dropout_prob=0.0,
            use_subwords=True,
            num_subword_buckets=args.subword_buckets,
            max_ngrams=args.max_ngrams,
        ),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin,
        collate_fn=pad_collate,
    )

    model = ToxicCommentBiLSTMFastTextAttention(
        vocab_size=len(vocab),
        pretrained_embeddings=fasttext_matrix,
        num_subword_buckets=args.subword_buckets,
        subword_dim=32,
        hidden_size=128,
        num_heads=4,
        spatial_dropout=0.35,
        dropout=0.3,
        pad_id=vocab.pad_id,
    ).to(device)

    # Discriminative learning rates: gentler LR on pretrained FastText embeddings
    emb_params = list(model.embedding.parameters())
    emb_param_ids = {id(p) for p in emb_params}
    head_params = [p for p in model.parameters() if id(p) not in emb_param_ids]

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        [
            {
                "params": emb_params,
                "lr": args.emb_lr,
                "weight_decay": args.weight_decay,
            },
            {
                "params": head_params,
                "lr": args.head_lr,
                "weight_decay": args.weight_decay,
            },
        ]
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[args.emb_lr, args.head_lr],
        epochs=args.epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.2,
    )

    ckpt_path = PROJECT_ROOT / "models" / f"{run_id}_best.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_pr_auc": [],
        "lr_emb": [],
        "lr_head": [],
    }
    best_pr_auc = -1.0
    best_epoch = 0

    print(
        f"Training {run_id} on {device} (AMP={use_amp}) | "
        f"Params: {sum(p.numel() for p in model.parameters()):,}"
    )

    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            max_grad_norm=1.0,
            scheduler=scheduler,
            use_amp=use_amp,
        )
        val_loss = evaluate(model, val_loader, criterion, device, use_amp=use_amp)
        y_val_true, y_val_prob = predict(model, val_loader, device, use_amp=use_amp)
        val_pr_auc = compute_pr_auc(y_val_true, y_val_prob)["mean_pr_auc"]

        lr_emb = optimizer.param_groups[0]["lr"]
        lr_head = optimizer.param_groups[1]["lr"]
        elapsed = time.perf_counter() - t0

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_pr_auc"].append(val_pr_auc)
        history["lr_emb"].append(lr_emb)
        history["lr_head"].append(lr_head)

        status = ""
        if val_pr_auc > best_pr_auc:
            best_pr_auc = val_pr_auc
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_pr_auc": val_pr_auc,
                    "vocab_itos": vocab.itos,
                    "num_subword_buckets": args.subword_buckets,
                    "max_ngrams": args.max_ngrams,
                },
                ckpt_path,
            )
            status = "* best"

        print(
            f"Epoch {epoch}/{args.epochs} | Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | Val PR-AUC: {val_pr_auc:.4f} | "
            f"LR(emb/head): {lr_emb:.6f}/{lr_head:.6f} | Time: {elapsed:.1f}s {status}"
        )

    plot_path = PROJECT_ROOT / "results" / f"{run_id}_curves.png"
    save_training_curves(history, best_epoch, plot_path)
    print(f"Saved training curves to {plot_path}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    y_val_true, y_val_prob = predict(model, val_loader, device, use_amp=use_amp)

    notes = (
        f"FastText(300d)+Subword(10k,32d,max24)+SpatialDrop(0.35)+BiLSTM+MHA(4h)+Res+LN+Pool, "
        f"disc_lr=({args.emb_lr},{args.head_lr}), AMP, best_epoch={best_epoch}"
    )
    evaluate_and_log(run_id, "val", y_val_true, y_val_prob, notes=notes)
    inspect_previous_failures(val_df, y_val_true, y_val_prob)

    if args.eval_test:
        test_df = load_test_scored()
        test_loader = DataLoader(
            ToxicCommentDataset(
                test_df,
                vocab,
                max_length=300,
                token_dropout_prob=0.0,
                use_subwords=True,
                num_subword_buckets=args.subword_buckets,
                max_ngrams=args.max_ngrams,
            ),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=pin,
            collate_fn=pad_collate,
        )
        y_test_true, y_test_prob = predict(model, test_loader, device, use_amp=use_amp)
        evaluate_and_log(run_id, "test", y_test_true, y_test_prob, notes=notes)


if __name__ == "__main__":
    main()
