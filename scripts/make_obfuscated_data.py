"""Task T08: build the obfuscated test set and disguised training copies (Handoff 2).

Inputs (from Phase 1, already in Drive):  train_200k.parquet, test_full.parquet
Outputs (saved next to them):
    test_obfuscated_5types.parquet   97,320 rows, all 5 types (typos = unseen attack)
    train_disguised_4types.parquet   disguised copies for Run B (no typos)
    obfuscation_summary.json         counts per type, for the report

Usage (Colab):
    python scripts/make_obfuscated_data.py --data-dir /content/drive/MyDrive/CMSC176_NLP_Project/data
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.obfuscation import (  # noqa: E402
    TEST_TYPES,
    TRAIN_TYPES,
    Obfuscator,
    load_lexicon,
    make_disguised_train,
    make_obfuscated_test,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--lexicon", default=str(Path(__file__).resolve().parents[1] / "results" / "toxic_lexicon.json"))
    ap.add_argument("--out-dir", default=None, help="defaults to --data-dir")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--include-nontoxic", action="store_true",
                    help="also disguise non-toxic training comments that contain lexicon words")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir or data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    lexicon = load_lexicon(args.lexicon)
    print(f"Lexicon: {len(lexicon)} words after removing identity/function words")

    test_df = pd.read_parquet(data_dir / "test_full.parquet")
    test_obf = make_obfuscated_test(test_df, Obfuscator(lexicon, seed=args.seed), types=TEST_TYPES)
    test_obf.to_parquet(out_dir / "test_obfuscated_5types.parquet", index=False)

    train_df = pd.read_parquet(data_dir / "train_200k.parquet")
    train_dis = make_disguised_train(train_df, Obfuscator(lexicon, seed=args.seed + 1), types=TRAIN_TYPES,
                                     only_toxic=not args.include_nontoxic)
    train_dis.to_parquet(out_dir / "train_disguised_4types.parquet", index=False)

    summary = {
        "seed": args.seed,
        "lexicon_size": len(lexicon),
        "test_rows": len(test_obf),
        "test_rows_with_lexicon_word": int(test_obf["has_lexicon"].sum()),
        "test_per_type": test_obf["perturbation"].value_counts().to_dict(),
        "train_disguised_rows": len(train_dis),
        "train_per_type": train_dis["perturbation"].value_counts().to_dict(),
        "train_only_toxic": not args.include_nontoxic,
    }
    (out_dir / "obfuscation_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print("\nExamples:")
    for _, row in test_obf[test_obf["has_lexicon"]].groupby("perturbation").head(1).iterrows():
        print(f"  [{row['perturbation']}] {row['clean_text_original'][:90]!r}\n      -> {row['clean_text'][:90]!r}")


if __name__ == "__main__":
    main()
