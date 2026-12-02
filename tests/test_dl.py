import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data import LABEL_COLUMNS
from src.dl.dataset import ToxicCommentDataset, collate_fn
from src.dl.model import (
    ToxicCommentBiLSTM,
    ToxicCommentBiLSTMAttention,
    ToxicCommentBiLSTMPooled,
    ToxicCommentBiLSTMSubwordAttention,
    ToxicCommentBiLSTMFastTextAttention,
)
from src.dl.text import build_vocabulary, normalize_text


def test_bilstm_can_overfit_micro_batch():
    torch.manual_seed(42)
    df = pd.DataFrame(
        {
            "comment_text": [
                "you are a complete idiot",
                "thank you for fixing the typo",
                "i will find you and hurt you",
                "great explanation on this page",
            ],
            "toxic": [1, 0, 1, 0],
            "severe_toxic": [0, 0, 1, 0],
            "obscene": [1, 0, 0, 0],
            "threat": [0, 0, 1, 0],
            "insult": [1, 0, 0, 0],
            "identity_hate": [0, 0, 0, 0],
        }
    )
    vocab = build_vocabulary(df["comment_text"], min_freq=1)
    loader = DataLoader(
        ToxicCommentDataset(df, vocab, max_length=20),
        batch_size=4,
        collate_fn=collate_fn,
    )

    model = ToxicCommentBiLSTM(
        vocab_size=len(vocab), embedding_dim=32, hidden_size=32, dropout=0.0
    )
    criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss_val = float("inf")

    for _ in range(80):
        for batch in loader:
            optimizer.zero_grad()
            loss = criterion(
                model(batch["input_ids"], batch["lengths"]), batch["labels"]
            )
            loss.backward()
            optimizer.step()
            loss_val = loss.item()

    assert loss_val < 0.01


def test_vocabulary_contains_and_encode():
    vocab = build_vocabulary(["hello world", "hello there"], min_freq=1)
    assert "hello" in vocab
    assert "missing_word" not in vocab
    ids = vocab.encode(["hello", "missing_word"])
    assert ids[1] == vocab.unk_id


def test_bilstm_forward_handles_empty_comment():
    df = pd.DataFrame(
        {
            "comment_text": ["you are terrible", "", "   ", "nice edit"],
            **{col: [1, 0, 0, 0] for col in LABEL_COLUMNS},
        }
    )
    vocab = build_vocabulary(df["comment_text"], min_freq=1)
    dataset = ToxicCommentDataset(df, vocab, max_length=20)
    loader = DataLoader(dataset, batch_size=4, collate_fn=collate_fn)

    batch = next(iter(loader))
    model = ToxicCommentBiLSTM(vocab_size=len(vocab), embedding_dim=16, hidden_size=8)
    logits = model(batch["input_ids"], batch["lengths"])

    assert logits.shape == (4, 6)
    assert torch.isfinite(logits).all()


def test_bilstm_pooled_forward_handles_empty_comment():
    df = pd.DataFrame(
        {
            "comment_text": ["you are terrible", "", "   ", "nice edit"],
            **{col: [1, 0, 0, 0] for col in LABEL_COLUMNS},
        }
    )
    vocab = build_vocabulary(df["comment_text"], min_freq=1)
    dataset = ToxicCommentDataset(df, vocab, max_length=20)
    loader = DataLoader(dataset, batch_size=4, collate_fn=collate_fn)

    batch = next(iter(loader))
    model = ToxicCommentBiLSTMPooled(
        vocab_size=len(vocab), embedding_dim=16, hidden_size=8
    )
    logits = model(batch["input_ids"], batch["lengths"])

    assert logits.shape == (4, 6)
    assert torch.isfinite(logits).all()


def test_bilstm_attention_forward_and_augmentation():
    torch.manual_seed(42)
    df = pd.DataFrame(
        {
            "comment_text": ["YOU ARE TERRIBLE", "", "   ", "nice edit here"],
            **{col: [1, 0, 0, 0] for col in LABEL_COLUMNS},
        }
    )
    vocab = build_vocabulary(df["comment_text"], min_freq=1, lowercase=True)
    assert "you" in vocab

    dataset = ToxicCommentDataset(df, vocab, max_length=20, token_dropout_prob=0.2)
    loader = DataLoader(dataset, batch_size=4, collate_fn=collate_fn)

    batch = next(iter(loader))
    model = ToxicCommentBiLSTMAttention(
        vocab_size=len(vocab),
        embedding_dim=16,
        hidden_size=8,
        num_heads=4,
    )
    logits = model(batch["input_ids"], batch["lengths"])

    assert logits.shape == (4, 6)
    assert torch.isfinite(logits).all()


def test_normalize_text_fixes_homoglyphs_diacritics_and_elongation():
    assert normalize_text("bеnds aṣṣ аṣṣhole") == "bends ass asshole"
    assert normalize_text("niggaaarr pussiieee") == "niggaarr pussiiee"


def test_bilstm_subword_attention_handles_empty_comment():
    torch.manual_seed(42)
    df = pd.DataFrame(
        {
            "comment_text": ["аṣṣhole fuckd shitbreath", "", "   ", "nice edit"],
            **{col: [1, 0, 0, 0] for col in LABEL_COLUMNS},
        }
    )
    vocab = build_vocabulary(
        df["comment_text"], min_freq=1, lowercase=True, normalize=True
    )
    dataset = ToxicCommentDataset(
        df,
        vocab,
        max_length=20,
        token_dropout_prob=0.1,
        use_subwords=True,
        num_subword_buckets=1000,
    )
    loader = DataLoader(dataset, batch_size=4, collate_fn=collate_fn)

    batch = next(iter(loader))
    model = ToxicCommentBiLSTMSubwordAttention(
        vocab_size=len(vocab),
        num_subword_buckets=1000,
        embedding_dim=16,
        hidden_size=8,
        num_heads=4,
    )
    logits = model(batch["input_ids"], batch["lengths"], batch["subword_ids"])

    assert logits.shape == (4, 6)
    assert torch.isfinite(logits).all()


def test_bilstm_fasttext_attention_forward():
    torch.manual_seed(42)
    df = pd.DataFrame(
        {
            "comment_text": ["аṣṣhole fuckd shitbreath", "", "   ", "nice edit"],
            **{col: [1, 0, 0, 0] for col in LABEL_COLUMNS},
        }
    )
    vocab = build_vocabulary(
        df["comment_text"], min_freq=1, lowercase=True, normalize=True
    )
    dataset = ToxicCommentDataset(
        df,
        vocab,
        max_length=20,
        use_subwords=True,
        num_subword_buckets=1000,
        max_ngrams=24,
    )
    loader = DataLoader(dataset, batch_size=4, collate_fn=collate_fn)

    dummy_emb = torch.randn(len(vocab), 300)
    dummy_emb[vocab.pad_id] = 0.0

    batch = next(iter(loader))
    model = ToxicCommentBiLSTMFastTextAttention(
        vocab_size=len(vocab),
        pretrained_embeddings=dummy_emb,
        num_subword_buckets=1000,
        subword_dim=32,
        hidden_size=8,
        num_heads=4,
    )
    logits = model(batch["input_ids"], batch["lengths"], batch["subword_ids"])

    assert logits.shape == (4, 6)
    assert torch.isfinite(logits).all()
