import random

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from src.data import LABEL_COLUMNS
from src.dl.text import Vocabulary, extract_subword_hashes, tokenize


class ToxicCommentDataset(Dataset):
    def __init__(
        self,
        dataframe,
        vocabulary: Vocabulary,
        max_length: int = 300,
        token_dropout_prob: float = 0.0,
        use_subwords: bool = False,
        num_subword_buckets: int = 50_000,
        max_ngrams: int = 12,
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
        self.use_subwords = use_subwords
        self.num_subword_buckets = num_subword_buckets
        self.max_ngrams = max_ngrams

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        tokens = tokenize(
            self.texts[index],
            lowercase=self.vocabulary.lowercase,
            normalize=self.vocabulary.normalize,
        )[: self.max_length]

        if not tokens:
            token_ids = [self.vocabulary.unk_id]
            subwords = [[0] * self.max_ngrams] if self.use_subwords else None
        else:
            token_ids = self.vocabulary.encode(tokens)
            subwords = (
                [
                    extract_subword_hashes(
                        tok, self.num_subword_buckets, self.max_ngrams
                    )
                    for tok in tokens
                ]
                if self.use_subwords
                else None
            )

        if self.token_dropout_prob > 0.0 and len(token_ids) > 1:
            unk_id = self.vocabulary.unk_id
            p = self.token_dropout_prob
            zero_ngrams = [0] * self.max_ngrams
            for i in range(len(token_ids)):
                if random.random() < p:
                    token_ids[i] = unk_id
                    if subwords is not None:
                        subwords[i] = zero_ngrams

        sample = {
            "input_ids": torch.tensor(token_ids, dtype=torch.long),
            "labels": torch.tensor(self.labels[index], dtype=torch.float32),
        }
        if subwords is not None:
            sample["subword_ids"] = torch.tensor(subwords, dtype=torch.long)

        return sample


def collate_fn(batch: list[dict], pad_id: int = 0) -> dict[str, torch.Tensor]:
    input_sequences = [sample["input_ids"] for sample in batch]
    labels = torch.stack([sample["labels"] for sample in batch])
    lengths = torch.tensor([len(seq) for seq in input_sequences], dtype=torch.long)

    padded = pad_sequence(input_sequences, batch_first=True, padding_value=pad_id)
    attention_mask = padded != pad_id

    output = {
        "input_ids": padded,
        "attention_mask": attention_mask,
        "lengths": lengths,
        "labels": labels,
    }
    if "subword_ids" in batch[0]:
        subword_seqs = [sample["subword_ids"] for sample in batch]
        output["subword_ids"] = pad_sequence(
            subword_seqs, batch_first=True, padding_value=0
        )

    return output
