import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class ToxicCommentBiLSTM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 100,
        hidden_size: int = 128,
        num_labels: int = 6,
        dropout: float = 0.3,
        pad_id: int = 0,
    ):
        super().__init__()
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=pad_id,
        )
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size * 2, num_labels)

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(input_ids)
        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, (hidden, _) = self.lstm(packed)
        combined = torch.cat((hidden[-2], hidden[-1]), dim=1)
        return self.classifier(self.dropout(combined))


class ToxicCommentBiLSTMPooled(nn.Module):
    """BiLSTM with masked global max + mean pooling over all token outputs."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 100,
        hidden_size: int = 128,
        num_labels: int = 6,
        dropout: float = 0.3,
        pad_id: int = 0,
    ):
        super().__init__()
        self.pad_id = pad_id
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=pad_id,
        )
        self.emb_dropout = nn.Dropout(0.2)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        # Concatenated max pool (2*H) + mean pool (2*H) = 4*H
        self.classifier = nn.Linear(hidden_size * 4, num_labels)

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        embedded = self.emb_dropout(self.embedding(input_ids))
        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_out, _ = self.lstm(packed)
        # Unpack back to (batch, seq_len, hidden_size * 2)
        outputs, _ = pad_packed_sequence(
            packed_out,
            batch_first=True,
            total_length=input_ids.size(1),
        )

        # Mask out padding positions: True where token is real
        mask = (input_ids != self.pad_id).unsqueeze(-1)  # (batch, seq_len, 1)

        # Masked mean pooling
        masked_sum = (outputs * mask).sum(dim=1)
        mean_pool = masked_sum / lengths.to(outputs.device).clamp(min=1).unsqueeze(1)

        # Masked max pooling (fill padded positions with -inf)
        masked_outputs = outputs.masked_fill(~mask, float("-inf"))
        max_pool = masked_outputs.max(dim=1).values

        combined = torch.cat((max_pool, mean_pool), dim=1)
        return self.classifier(self.dropout(combined))


class ToxicCommentBiLSTMAttention(nn.Module):
    """
    Embedding -> BiLSTM -> Multi-Head Self-Attention + Residual + LayerNorm
    -> Masked Global Max & Mean Pooling -> Linear Classifier.
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 128,
        hidden_size: int = 128,
        num_heads: int = 4,
        num_labels: int = 6,
        dropout: float = 0.3,
        pad_id: int = 0,
    ):
        super().__init__()
        self.pad_id = pad_id
        d_model = hidden_size * 2  # Bidirectional concatenation: 2 * H

        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by num_heads ({num_heads})."
            )

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=pad_id,
        )
        self.emb_dropout = nn.Dropout(0.2)

        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            batch_first=True,
            bidirectional=True,
        )

        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attn_dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

        self.head_dropout = nn.Dropout(dropout)
        # Max pool (2*H) + Mean pool (2*H) = 4*H
        self.classifier = nn.Linear(d_model * 2, num_labels)

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        # input_ids: (B, T)
        embedded = self.emb_dropout(self.embedding(input_ids))  # (B, T, E)

        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_out, _ = self.lstm(packed)
        lstm_out, _ = pad_packed_sequence(
            packed_out,
            batch_first=True,
            total_length=input_ids.size(1),
        )  # (B, T, 2*H)

        # True indicates padding positions to ignore in MultiheadAttention
        key_padding_mask = input_ids == self.pad_id  # (B, T)

        attn_out, _ = self.self_attn(
            query=lstm_out,
            key=lstm_out,
            value=lstm_out,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )  # (B, T, 2*H)

        # Residual connection + LayerNorm
        x = self.norm(lstm_out + self.attn_dropout(attn_out))  # (B, T, 2*H)

        # Masked Global Mean + Max Pooling over active tokens
        valid_mask = (~key_padding_mask).unsqueeze(-1)  # (B, T, 1)
        mean_pool = (x * valid_mask).sum(dim=1) / lengths.to(x.device).clamp(
            min=1
        ).unsqueeze(1)  # (B, 2*H)
        max_pool = (
            x.masked_fill(~valid_mask, float("-inf")).max(dim=1).values
        )  # (B, 2*H)

        combined = torch.cat((max_pool, mean_pool), dim=1)  # (B, 4*H)
        logits = self.classifier(self.head_dropout(combined))  # (B, 6)
        return logits


class ToxicCommentBiLSTMSubwordAttention(nn.Module):
    """
    Subword-Enhanced Custom Architecture:
    (Word Embedding + Char-Ngram EmbeddingBag) -> BiLSTM
    -> Multi-Head Self-Attention + Residual + LayerNorm
    -> Masked Global Max & Mean Pooling -> Linear Classifier.
    """

    def __init__(
        self,
        vocab_size: int,
        num_subword_buckets: int = 50_000,
        embedding_dim: int = 128,
        hidden_size: int = 128,
        num_heads: int = 4,
        num_labels: int = 6,
        dropout: float = 0.3,
        pad_id: int = 0,
    ):
        super().__init__()
        self.pad_id = pad_id
        d_model = hidden_size * 2

        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by num_heads ({num_heads})."
            )

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=pad_id,
        )
        # Bucket 0 is reserved for padding inside EmbeddingBag
        self.subword_embedding = nn.EmbeddingBag(
            num_embeddings=num_subword_buckets + 1,
            embedding_dim=embedding_dim,
            mode="mean",
            padding_idx=0,
        )
        self.emb_dropout = nn.Dropout(0.2)

        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            batch_first=True,
            bidirectional=True,
        )

        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attn_dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

        self.head_dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(d_model * 2, num_labels)

    def forward(
        self,
        input_ids: torch.Tensor,
        lengths: torch.Tensor,
        subword_ids: torch.Tensor,
    ) -> torch.Tensor:
        # input_ids: (B, T), subword_ids: (B, T, K)
        bsz, seq_len, max_ngrams = subword_ids.shape

        word_emb = self.embedding(input_ids)  # (B, T, E)
        subword_emb = self.subword_embedding(
            subword_ids.reshape(bsz * seq_len, max_ngrams)
        ).view(bsz, seq_len, -1)  # (B, T, E)

        embedded = self.emb_dropout(word_emb + subword_emb)  # (B, T, E)

        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_out, _ = self.lstm(packed)
        lstm_out, _ = pad_packed_sequence(
            packed_out,
            batch_first=True,
            total_length=seq_len,
        )  # (B, T, 2*H)

        key_padding_mask = input_ids == self.pad_id  # (B, T)

        attn_out, _ = self.self_attn(
            query=lstm_out,
            key=lstm_out,
            value=lstm_out,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )  # (B, T, 2*H)

        x = self.norm(lstm_out + self.attn_dropout(attn_out))  # (B, T, 2*H)

        valid_mask = (~key_padding_mask).unsqueeze(-1)  # (B, T, 1)
        mean_pool = (x * valid_mask).sum(dim=1) / lengths.to(x.device).clamp(
            min=1
        ).unsqueeze(1)  # (B, 2*H)
        max_pool = (
            x.masked_fill(~valid_mask, float("-inf")).max(dim=1).values
        )  # (B, 2*H)

        combined = torch.cat((max_pool, mean_pool), dim=1)  # (B, 4*H)
        return self.classifier(self.head_dropout(combined))  # (B, 6)


class SpatialDropout1D(nn.Module):
    """Drops entire embedding channels across the sequence length (B, T, E)."""

    def __init__(self, p: float = 0.35):
        super().__init__()
        self.dropout = nn.Dropout1d(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, T, E) -> (B, E, T) -> drop whole E channels -> (B, T, E)
        return self.dropout(x.transpose(1, 2)).transpose(1, 2)


class ToxicCommentBiLSTMFastTextAttention(nn.Module):
    """
    Experiment 08 Architecture:
    Concat(FastText 300d, Subword EmbeddingBag 32d) -> SpatialDropout1D(0.35)
    -> BiLSTM -> Multi-Head Self-Attention + Residual + LayerNorm
    -> Masked Global Max & Mean Pooling -> Linear Classifier.
    """

    def __init__(
        self,
        vocab_size: int,
        pretrained_embeddings: torch.Tensor | None = None,
        embedding_dim: int = 300,
        num_subword_buckets: int = 10_000,
        subword_dim: int = 32,
        hidden_size: int = 128,
        num_heads: int = 4,
        num_labels: int = 6,
        spatial_dropout: float = 0.35,
        dropout: float = 0.3,
        pad_id: int = 0,
    ):
        super().__init__()
        self.pad_id = pad_id
        d_model = hidden_size * 2

        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by num_heads ({num_heads})."
            )

        if pretrained_embeddings is not None:
            embedding_dim = pretrained_embeddings.size(1)
            self.embedding = nn.Embedding.from_pretrained(
                pretrained_embeddings,
                freeze=False,
                padding_idx=pad_id,
            )
        else:
            self.embedding = nn.Embedding(
                num_embeddings=vocab_size,
                embedding_dim=embedding_dim,
                padding_idx=pad_id,
            )

        self.subword_embedding = nn.EmbeddingBag(
            num_embeddings=num_subword_buckets + 1,
            embedding_dim=subword_dim,
            mode="mean",
            padding_idx=0,
        )

        self.spatial_dropout = SpatialDropout1D(spatial_dropout)

        self.lstm = nn.LSTM(
            input_size=embedding_dim + subword_dim,
            hidden_size=hidden_size,
            batch_first=True,
            bidirectional=True,
        )

        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attn_dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

        self.head_dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(d_model * 2, num_labels)

    def forward(
        self,
        input_ids: torch.Tensor,
        lengths: torch.Tensor,
        subword_ids: torch.Tensor,
    ) -> torch.Tensor:
        # input_ids: (B, T), subword_ids: (B, T, K)
        bsz, seq_len, max_ngrams = subword_ids.shape

        word_emb = self.embedding(input_ids)  # (B, T, 300)
        subword_emb = self.subword_embedding(
            subword_ids.reshape(bsz * seq_len, max_ngrams)
        ).view(bsz, seq_len, -1)  # (B, T, 32)

        embedded = self.spatial_dropout(
            torch.cat((word_emb, subword_emb), dim=-1)
        )  # (B, T, 332)

        packed = pack_padded_sequence(
            embedded,
            lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_out, _ = self.lstm(packed)
        lstm_out, _ = pad_packed_sequence(
            packed_out,
            batch_first=True,
            total_length=seq_len,
        )  # (B, T, 2*H)

        key_padding_mask = input_ids == self.pad_id  # (B, T)

        attn_out, _ = self.self_attn(
            query=lstm_out,
            key=lstm_out,
            value=lstm_out,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )  # (B, T, 2*H)

        x = self.norm(lstm_out + self.attn_dropout(attn_out))  # (B, T, 2*H)

        valid_mask = (~key_padding_mask).unsqueeze(-1)  # (B, T, 1)
        mean_pool = (x * valid_mask).sum(dim=1) / lengths.to(x.device).clamp(
            min=1
        ).unsqueeze(1)  # (B, 2*H)
        max_pool = (
            x.masked_fill(~valid_mask, torch.finfo(x.dtype).min).max(dim=1).values
        )  # (B, 2*H)

        combined = torch.cat((max_pool, mean_pool), dim=1)  # (B, 4*H)
        return self.classifier(self.head_dropout(combined))  # (B, 6)
