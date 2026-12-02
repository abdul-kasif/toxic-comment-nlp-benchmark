import re
import unicodedata
import zlib
from collections import Counter
from collections.abc import Iterable

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN]

TOKEN_PATTERN = re.compile(
    r"https?://\S+|www\.\S+|[\w]+(?:['’][\w]+)*|[^\w\s]",
    flags=re.UNICODE,
)

# Common Cyrillic/Greek lookalike characters used to evade word filters
HOMOGLYPH_TABLE = str.maketrans(
    {
        "а": "a",
        "е": "e",
        "о": "o",
        "р": "p",
        "с": "c",
        "х": "x",
        "у": "y",
        "і": "i",
        "ј": "j",
        "ѕ": "s",
        "А": "A",
        "Е": "E",
        "О": "O",
        "Р": "P",
        "С": "C",
        "Х": "X",
        "У": "Y",
        "І": "I",
        "Ј": "J",
        "Ѕ": "S",
    }
)

REPEAT_PATTERN = re.compile(r"(.)\1{2,}")


def normalize_text(text: str) -> str:
    """Normalize homoglyphs, strip accents/diacritics, and collapse 3+ char repeats."""
    text = text.translate(HOMOGLYPH_TABLE)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = REPEAT_PATTERN.sub(r"\1\1", text)
    return text


def tokenize(text: str, lowercase: bool = False, normalize: bool = False) -> list[str]:
    if not isinstance(text, str):
        raise TypeError("Input text must be a string.")
    if normalize:
        text = normalize_text(text)
    if lowercase:
        text = text.lower()
    return TOKEN_PATTERN.findall(text)


def extract_subword_hashes(
    token: str,
    num_buckets: int = 10_000,
    max_ngrams: int = 24,
) -> list[int]:
    """Extract deterministic char 3/4-gram hashes in [1, num_buckets], padded with 0."""
    wrapped = f"<{token}>"
    ngrams: list[str] = []
    for n in (3, 4):
        if len(wrapped) >= n:
            for i in range(len(wrapped) - n + 1):
                ngrams.append(wrapped[i : i + n])

    if not ngrams:
        ngrams = [wrapped]

    hashes = [
        (zlib.crc32(ng.encode("utf-8")) % num_buckets) + 1 for ng in ngrams[:max_ngrams]
    ]
    if len(hashes) < max_ngrams:
        hashes.extend([0] * (max_ngrams - len(hashes)))
    return hashes


class Vocabulary:
    def __init__(
        self, tokens: list[str], lowercase: bool = False, normalize: bool = False
    ):
        self.itos = list(tokens)
        self.stoi = {token: idx for idx, token in enumerate(self.itos)}
        self.pad_id = self.stoi[PAD_TOKEN]
        self.unk_id = self.stoi[UNK_TOKEN]
        self.lowercase = lowercase
        self.normalize = normalize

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
    normalize: bool = False,
) -> Vocabulary:
    if min_freq < 1:
        raise ValueError("min_freq must be at least 1.")
    if max_vocab_size is not None and max_vocab_size < len(SPECIAL_TOKENS):
        raise ValueError(f"max_vocab_size must be at least {len(SPECIAL_TOKENS)}.")

    token_counts: Counter[str] = Counter()
    for text in texts:
        token_counts.update(tokenize(text, lowercase=lowercase, normalize=normalize))

    filtered = [
        (token, freq) for token, freq in token_counts.items() if freq >= min_freq
    ]
    filtered.sort(key=lambda item: (-item[1], item[0]))

    if max_vocab_size is not None:
        filtered = filtered[: max_vocab_size - len(SPECIAL_TOKENS)]

    return Vocabulary(
        SPECIAL_TOKENS + [token for token, _ in filtered],
        lowercase=lowercase,
        normalize=normalize,
    )
