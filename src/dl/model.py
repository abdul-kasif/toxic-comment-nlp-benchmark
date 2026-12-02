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
