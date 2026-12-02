import re
from collections import Counter
from collections.abc import Iterable

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN]

TOKEN_PATTERN = re.compile(
    r"https?://\S+|www\.\S+|[\w]+(?:['’][\w]+)*|[^\w\s]",
    flags=re.UNICODE,
)


def tokenize(text: str, lowercase: bool = False) -> list[str]:
    if not isinstance(text, str):
        raise TypeError("Input text must be a string.")
    if lowercase:
        text = text.lower()
    return TOKEN_PATTERN.findall(text)


class Vocabulary:
    def __init__(self, tokens: list[str], lowercase: bool = False):
        self.itos = list(tokens)
        self.stoi = {token: idx for idx, token in enumerate(self.itos)}
        self.pad_id = self.stoi[PAD_TOKEN]
        self.unk_id = self.stoi[UNK_TOKEN]
        self.lowercase = lowercase

    def __len__(self) -> int:
        return len(self.stoi)

    def __contains__(self, token: str) -> bool:
        return token in self.stoi

    def encode(self, tokens: list[str]) -> list[int]:
        return [self.stoi.get(token, self.unk_id) for token in tokens]

    def decode(self, token_ids: list[int]) -> list[str]:
        return [
            self.itos[idx] if 0 <= idx < len(self.itos) else UNK_TOKEN
            for idx in token_ids
        ]


def build_vocabulary(
    texts: Iterable[str],
    min_freq: int = 2,
    max_vocab_size: int | None = 30_000,
    lowercase: bool = False,
) -> Vocabulary:
    if min_freq < 1:
        raise ValueError("min_freq must be at least 1.")
    if max_vocab_size is not None and max_vocab_size < len(SPECIAL_TOKENS):
        raise ValueError(f"max_vocab_size must be at least {len(SPECIAL_TOKENS)}.")

    token_counts: Counter[str] = Counter()
    for text in texts:
        token_counts.update(tokenize(text, lowercase=lowercase))

    filtered = [
        (token, freq) for token, freq in token_counts.items() if freq >= min_freq
    ]
    filtered.sort(key=lambda item: (-item[1], item[0]))

    if max_vocab_size is not None:
        filtered = filtered[: max_vocab_size - len(SPECIAL_TOKENS)]

    return Vocabulary(
        SPECIAL_TOKENS + [token for token, _ in filtered],
        lowercase=lowercase,
    )
