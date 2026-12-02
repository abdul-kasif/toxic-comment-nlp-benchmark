from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline


def build_tfidf_logreg(
    max_features: int = 30_000,
    ngram_range: tuple[int, int] = (1, 1),
    sublinear_tf: bool = True,
    stop_words: str | None = None,
    c_reg: float = 1.0,
    max_iter: int = 1000,
    n_jobs: int = 1,
) -> Pipeline:
    """Build a TF-IDF + One-vs-Rest Logistic Regression pipeline."""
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
