from functools import partial
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import multilabel_confusion_matrix
from torch.utils.data import DataLoader

from src.benchmark import evaluate_and_log
from src.data import (
    LABEL_COLUMNS,
    PROJECT_ROOT,
    get_train_val_split,
    load_test_scored,
)
from src.dl.dataset import ToxicCommentDataset, collate_fn
from src.dl.model import ToxicCommentBiLSTMAttention
from src.dl.text import Vocabulary
from src.dl.trainer import predict


def save_confusion_matrices(
    y_true: np.ndarray, y_pred: np.ndarray, out_path: Path
) -> None:
    cms = multilabel_confusion_matrix(y_true, y_pred)
    fig = plt.figure(figsize=(12, 7.5))

    for idx, (label, cm) in enumerate(zip(LABEL_COLUMNS, cms), start=1):
        ax = fig.add_subplot(2, 3, idx)
        ax.imshow(cm, cmap="Blues")
        ax.set_title(label)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred 0", "Pred 1"])
        ax.set_yticklabels(["True 0", "True 1"])

        thresh = cm.max() / 2.0
        for r in range(2):
            for c in range(2):
                color = "white" if cm[r, c] > thresh else "black"
                ax.text(
                    c,
                    r,
                    f"{cm[r, c]:,}",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=11,
                )

    fig.suptitle(
        "05_bilstm_attention — Validation Confusion Matrices (threshold = 0.5)",
        fontsize=13,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def print_top_failures(
    val_df, y_true: torch.Tensor, y_prob: torch.Tensor, top_k: int = 5
) -> None:
    eps = 1e-7
    probs_clamped = y_prob.clamp(eps, 1.0 - eps)
    per_sample_loss = F.binary_cross_entropy(
        probs_clamped, y_true, reduction="none"
    ).mean(dim=1)

    top_losses, top_indices = torch.topk(per_sample_loss, k=top_k)

    print("=" * 70)
    print(f"TOP-{top_k} HIGHEST-LOSS VALIDATION SAMPLES")
    print("=" * 70)

    for rank, (idx_t, loss_t) in enumerate(zip(top_indices, top_losses), start=1):
        idx = int(idx_t.item())
        text = val_df.loc[idx, "comment_text"].replace("\n", " ")
        preview = text[:300] + ("..." if len(text) > 300 else "")

        true_labels = [
            LABEL_COLUMNS[i] for i in range(len(LABEL_COLUMNS)) if y_true[idx, i] == 1
        ]
        pred_str = ", ".join(
            f"{LABEL_COLUMNS[i]}={y_prob[idx, i].item():.3f}"
            for i in range(len(LABEL_COLUMNS))
        )

        print(f"\n#{rank} | Val Index: {idx} | Mean BCE Loss: {loss_t.item():.4f}")
        print(f"  True Labels : {true_labels if true_labels else ['clean']}")
        print(f"  Pred Probs  : {pred_str}")
        print(f"  Comment     : {preview}")


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load Milestone 2 checkpoint & saved vocabulary
    ckpt_path = PROJECT_ROOT / "models" / "05_bilstm_attention_best.pt"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    vocab = Vocabulary(ckpt["vocab_itos"], lowercase=True)

    model = ToxicCommentBiLSTMAttention(
        vocab_size=len(vocab),
        embedding_dim=128,
        hidden_size=128,
        num_heads=4,
        dropout=0.3,
        pad_id=vocab.pad_id,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    pad_collate = partial(collate_fn, pad_id=vocab.pad_id)

    # 2. Validation Failure Analysis (Top-5 Loss + Confusion Matrices)
    _, val_df = get_train_val_split()
    val_loader = DataLoader(
        ToxicCommentDataset(val_df, vocab, max_length=300, token_dropout_prob=0.0),
        batch_size=64,
        shuffle=False,
        collate_fn=pad_collate,
    )
    y_val_true, y_val_prob = predict(model, val_loader, device)

    print_top_failures(val_df, y_val_true, y_val_prob, top_k=5)

    y_val_true_np = y_val_true.numpy().astype(int)
    y_val_pred_np = (y_val_prob.numpy() >= 0.5).astype(int)
    cm_path = PROJECT_ROOT / "results" / "05_bilstm_attention_confusion_matrices.png"
    save_confusion_matrices(y_val_true_np, y_val_pred_np, cm_path)
    print(f"\nSaved confusion matrices to {cm_path}")

    print("\nValidation Confusion Matrices ([[TN, FP], [FN, TP]] at threshold=0.5):")
    for label, cm in zip(
        LABEL_COLUMNS, multilabel_confusion_matrix(y_val_true_np, y_val_pred_np)
    ):
        print(
            f"  {label:15s}: TN={cm[0, 0]:5d} | FP={cm[0, 1]:4d} | FN={cm[1, 0]:4d} | TP={cm[1, 1]:4d}"
        )

    # 3. Final Locked Test-Set Evaluation (Classical vs. Neural)
    print("\n" + "=" * 70)
    print("FINAL LOCKED TEST-SET BENCHMARK (63,978 SCORED ROWS)")
    print("=" * 70)

    test_df = load_test_scored()
    y_test_np = test_df[LABEL_COLUMNS].values

    classical_path = PROJECT_ROOT / "models" / "02_tfidf_word_char.joblib"
    if classical_path.exists():
        classical_model = joblib.load(classical_path)
        classical_probs = classical_model.predict_proba(test_df["comment_text"])
        evaluate_and_log(
            "02_tfidf_word_char",
            "test",
            y_test_np,
            classical_probs,
            notes="Final locked test evaluation",
        )

    test_loader = DataLoader(
        ToxicCommentDataset(test_df, vocab, max_length=300, token_dropout_prob=0.0),
        batch_size=64,
        shuffle=False,
        collate_fn=pad_collate,
    )
    y_test_true, y_test_prob = predict(model, test_loader, device)
    evaluate_and_log(
        "05_bilstm_attention",
        "test",
        y_test_true,
        y_test_prob,
        notes=f"Final locked test evaluation (best_epoch={ckpt['epoch']})",
    )


if __name__ == "__main__":
    main()
