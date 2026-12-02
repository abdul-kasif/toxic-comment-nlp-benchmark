import numpy as np

from src.classical import build_tfidf_logreg, build_tfidf_word_char_logreg


def test_tfidf_logreg_output_shape_and_range():
    texts = [
        "you are an idiot and terrible",
        "thank you for the helpful edit",
        "shut up you stupid fool",
        "this article needs better citations",
        "go away you pathetic loser",
        "great work on the summary section",
    ]
    y = np.array(
        [
            [1, 0, 1, 0, 1, 0],
            [0, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [1, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0],
        ]
    )

    model = build_tfidf_logreg(max_features=100, n_jobs=1)
    model.fit(texts, y)
    probs = model.predict_proba(texts)

    assert probs.shape == (len(texts), 6)
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_tfidf_word_char_output_shape_and_range():
    texts = [
        "you are an idiot and terrible",
        "thank you for the helpful edit",
        "shut up you stupid fool",
        "this article needs better citations",
        "go away you pathetic loser",
        "great work on the summary section",
    ]
    y = np.array(
        [
            [1, 0, 1, 0, 1, 0],
            [0, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0],
            [1, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 0],
        ]
    )

    model = build_tfidf_word_char_logreg(
        word_max_features=100, char_max_features=100, n_jobs=1
    )
    model.fit(texts, y)
    probs = model.predict_proba(texts)

    assert probs.shape == (len(texts), 6)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
