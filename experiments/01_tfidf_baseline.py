import argparse
import time
import joblib

from src.benchmark import evaluate_and_log
from src.classical import build_tfidf_logreg
from src.data import LABEL_COLUMNS, PROJECT_ROOT, get_train_val_split, load_test_scored


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--eval-test", action="store_true", help="Also evaluate on scored test set."
    )
    args = parser.parse_args()

    run_id = "01_tfidf_word"
    notes = "max_features=30k, ngram=(1,1), sublinear_tf=True, stop_words=None"

    train_df, val_df = get_train_val_split()
    y_train = train_df[LABEL_COLUMNS].values
    y_val = val_df[LABEL_COLUMNS].values

    model = build_tfidf_logreg(
        max_features=30_000,
        ngram_range=(1, 1),
        sublinear_tf=True,
        stop_words=None,
    )

    t0 = time.perf_counter()
    model.fit(train_df["comment_text"], y_train)
    elapsed = time.perf_counter() - t0
    print(f"Trained {run_id} in {elapsed:.2f}s")

    val_probs = model.predict_proba(val_df["comment_text"])
    evaluate_and_log(run_id, "val", y_val, val_probs, notes=notes)

    model_path = PROJECT_ROOT / "models" / f"{run_id}.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    print(f"Saved model to {model_path}")

    if args.eval_test:
        test_df = load_test_scored()
        y_test = test_df[LABEL_COLUMNS].values
        test_probs = model.predict_proba(test_df["comment_text"])
        evaluate_and_log(run_id, "test", y_test, test_probs, notes=notes)


if __name__ == "__main__":
    main()
