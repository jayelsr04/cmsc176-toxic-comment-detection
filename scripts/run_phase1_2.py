"""Run Phase 1 (Data + Light Cleaning) and Phase 2 (TF-IDF Baseline + Toxic Lexicon)."""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.baseline import TfidfBaseline, save_toxic_lexicon
from src.data import LABEL_COLS, load_civil_comments_splits, save_splits


def main() -> None:
    t0 = time.time()
    data_dir = ROOT / "data"
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    print("[1/4] Loading google/civil_comments & sampling 200,000 train comments (seed=42)...")
    train_df, val_df, test_df = load_civil_comments_splits(
        train_sample_size=200_000, seed=42
    )
    print(f"      Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,}")
    print("      Train positive rates (>=0.5):")
    for col in LABEL_COLS:
        rate = (train_df[col] >= 0.5).mean()
        print(f"        - {col:16s}: {rate:.4%}")

    print("[2/4] Saving parquet splits to data/...")
    save_splits(train_df, val_df, test_df, data_dir)

    print("[3/4] Training TF-IDF (word + char n-grams) + 7 Logistic Regression classifiers...")
    baseline = TfidfBaseline(max_word_features=50_000, max_char_features=50_000, seed=42)
    baseline.fit(train_df)

    thresholds = baseline.tune_thresholds(val_df)
    (results_dir / "baseline_thresholds.json").write_text(
        json.dumps(thresholds, indent=2), encoding="utf-8"
    )
    print("      Validation-tuned F1 thresholds:", thresholds)

    metrics_df = baseline.evaluate(test_df, thresholds)
    metrics_df.to_csv(results_dir / "baseline_test_metrics.csv", index=False)
    print("\n=== TF-IDF Baseline Test Metrics ===")
    print(metrics_df.to_string(index=False))

    print("\n[4/4] Extracting filtered toxic lexicon (identity terms excluded)...")
    lexicon = baseline.extract_toxic_lexicon(top_k=200)
    lex_path = save_toxic_lexicon(lexicon, results_dir / "toxic_lexicon.json")
    print(f"      Saved {len(lexicon)} words to {lex_path}")
    print("      Top 20 words:", [w for w, _ in lexicon[:20]])
    print(f"\nDone in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
