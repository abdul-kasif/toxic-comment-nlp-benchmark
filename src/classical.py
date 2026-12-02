from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion, Pipeline


def build_tfidf_logreg(
    max_features: int = 30_000,
    ngram_range: tuple[int, int] = (1, 1),
    sublinear_tf: bool = True,
    stop_words: str | None = None,
    c_reg: float = 1.0,
    max_iter: int = 1000,
    n_jobs: int = 1,
) -> Pipeline:
    """Build a word-level TF-IDF + One-vs-Rest Logistic Regression pipeline."""
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        sublinear_tf=sublinear_tf,
        stop_words=stop_words,
        strip_accents="unicode",
        token_pattern=r"(?u)\b\w\w+\b",
    )

    classifier = OneVsRestClassifier(
        LogisticRegression(
            C=c_reg,
            max_iter=max_iter,
            solver="liblinear",
        ),
        n_jobs=n_jobs,
    )

    return Pipeline(
        [
            ("tfidf", vectorizer),
            ("clf", classifier),
        ]
    )


def build_tfidf_word_char_logreg(
    word_max_features: int = 30_000,
    char_max_features: int = 50_000,
    c_reg: float = 2.0,
    max_iter: int = 1000,
    n_jobs: int = 1,
) -> Pipeline:
    """Build a combined Word (1,2) + Char (2,5) TF-IDF + OvR Logistic Regression pipeline."""
    features = FeatureUnion(
        [
            (
                "word_tfidf",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    max_features=word_max_features,
                    sublinear_tf=True,
                    strip_accents="unicode",
                    token_pattern=r"(?u)\b\w\w+\b",
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(2, 5),
                    max_features=char_max_features,
                    sublinear_tf=True,
                    strip_accents="unicode",
                ),
            ),
        ]
    )

    classifier = OneVsRestClassifier(
        LogisticRegression(
            C=c_reg,
            max_iter=max_iter,
            solver="liblinear",
        ),
        n_jobs=n_jobs,
    )

    return Pipeline(
        [
            ("features", features),
            ("clf", classifier),
        ]
    )
