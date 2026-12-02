from pathlib import Path
from typing import cast

import torch
from gensim.models import KeyedVectors

from src.data import PROJECT_ROOT
from src.dl.text import Vocabulary

DEFAULT_CACHE_PATH = PROJECT_ROOT / "data" / "processed" / "fasttext_emb.pt"


def build_fasttext_embedding_matrix(
    vocab: Vocabulary,
    cache_path: Path = DEFAULT_CACHE_PATH,
    model_name: str = "fasttext-wiki-news-subwords-300",
    seed: int = 42,
) -> torch.Tensor:
    """
    Build or load a cached (vocab_size, 300) FastText embedding matrix.
    Tokens not found in FastText are initialized from N(0, std) matching pretrained vectors.
    """
    if cache_path.exists():
        cached = torch.load(cache_path, map_location="cpu", weights_only=True)
        if cached.get("vocab_itos") == vocab.itos:
            print(f"Loaded cached FastText embeddings from {cache_path}")
            return cached["weights"]

    import gensim.downloader as api

    print(f"Loading pretrained '{model_name}' (first run downloads ~1 GB)...")
    kv = cast(KeyedVectors, api.load(model_name))
    emb_dim = kv.vector_size

    gen = torch.Generator().manual_seed(seed)
    # Initialize with small normal noise (FastText vectors have std ~ 0.05-0.1)
    matrix = (
        torch.randn((len(vocab), emb_dim), generator=gen, dtype=torch.float32) * 0.05
    )

    hits = 0
    for idx, token in enumerate(vocab.itos):
        if idx == vocab.pad_id:
            continue
        if token in kv:
            matrix[idx] = torch.from_numpy(kv[token].copy())
            hits += 1
        elif token.lower() in kv:
            matrix[idx] = torch.from_numpy(kv[token.lower()].copy())
            hits += 1

    matrix[vocab.pad_id] = 0.0

    coverage = (hits / max(len(vocab) - 2, 1)) * 100.0
    print(f"FastText vocab coverage: {hits:,}/{len(vocab) - 2:,} ({coverage:.1f}%)")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"weights": matrix, "vocab_itos": vocab.itos}, cache_path)
    print(f"Cached FastText embedding matrix to {cache_path}")
    return matrix
