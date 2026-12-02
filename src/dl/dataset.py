import random

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from src.data import LABEL_COLUMNS
from src.dl.text import Vocabulary, tokenize


class ToxicCommentDataset(Dataset):
    def __init__(
        self,
        dataframe,
        vocabulary: Vocabulary,
        max_length: int = 300,
        token_dropout_prob: float = 0.0,
    ):
        if max_length < 1:
            raise ValueError("max_length must be at least 1.")
        if not 0.0 <= token_dropout_prob < 1.0:
            raise ValueError("token_dropout_prob must be in [0.0, 1.0).")

        self.texts = dataframe["comment_text"].tolist()
        self.labels = dataframe[LABEL_COLUMNS].to_numpy(dtype="float32")
        self.vocabulary = vocabulary
        self.max_length = max_length
        self.token_dropout_prob = token_dropout_prob

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        tokens = tokenize(self.texts[index], lowercase=self.vocabulary.lowercase)
        token_ids = self.vocabulary.encode(tokens)[: self.max_length]
        if not token_ids:
            token_ids = [self.vocabulary.unk_id]

        # Dynamic token dropout augmentation (active only when token_dropout_prob > 0)
        if self.token_dropout_prob > 0.0 and len(token_ids) > 1:
            unk_id = self.vocabulary.unk_id
            p = self.token_dropout_prob
            token_ids = [unk_id if random.random() < p else tid for tid in token_ids]

        return {
            "input_ids": torch.tensor(token_ids, dtype=torch.long),
            "labels": torch.tensor(self.labels[index], dtype=torch.float32),
        }


def collate_fn(batch: list[dict], pad_id: int = 0) -> dict[str, torch.Tensor]:
    input_sequences = [sample["input_ids"] for sample in batch]
    labels = torch.stack([sample["labels"] for sample in batch])
    lengths = torch.tensor([len(seq) for seq in input_sequences], dtype=torch.long)

    padded = pad_sequence(input_sequences, batch_first=True, padding_value=pad_id)
    attention_mask = padded != pad_id

    return {
        "input_ids": padded,
        "attention_mask": attention_mask,
        "lengths": lengths,
        "labels": labels,
    }
