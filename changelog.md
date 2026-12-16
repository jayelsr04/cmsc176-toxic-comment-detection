# Changelog

All notable changes and milestones for the **Explainable and Obfuscation-Robust Toxic Comment Detection** project (CMSC 176 NLP) will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

---

## [Unreleased]

### Added (branch: `development`)
- Added `requirements.txt` for Colab and local development.
- Added `src/data.py` (T02 & T03): `google/civil_comments` loader, 200k random training sampler (`seed=42`), light cleaning (strips URLs/HTML/extra whitespace while keeping stop words & punctuation), and parquet caching.
- Added `src/baseline.py` (T04 & T05): TF-IDF (word + char n-grams) + 7 Logistic Regression classifiers, validation F1 threshold tuning, test evaluation (PR-AUC, ROC-AUC, P/R/F1), and filtered toxic lexicon extraction (excluding identity terms).
- Added `notebooks/01_data_and_baseline.ipynb` and `scripts/run_phase1_2.py`.
- **Completed Phase 1 & 2 (T02–T05):**
  - Cached 200k train (`7.93%` toxic) + 97,320 val + 97,320 test splits locally in `data/`.
  - Trained TF-IDF + Logistic Regression baseline: `toxicity` PR-AUC **0.6843** / ROC-AUC **0.9379** / F1 **0.6255** (`results/baseline_test_metrics.csv`, `results/baseline_thresholds.json`).
  - Exported 200-word filtered toxic lexicon to `results/toxic_lexicon.json` (Handoff 1 ready for Track B / Meloshane).
- **Completed T09 (DistilBERT Architecture & Training Loop):**
  - Added `src/model.py`: `DistilBertToxicityClassifier` (6-layer `distilbert-base-uncased` + 7-output sigmoid head, `BCEWithLogitsLoss` on soft annotator fractions, Table 3 hyperparameters, 2,000-step Drive checkpointing, truncation rate logging, validation F1 threshold tuning, and severity scorer).
  - Added `notebooks/02_train_distilbert_clean.ipynb` for Run A (Clean 200k) on Google Colab T4 GPU.
- **Built Evaluation Suite (`src/evaluate.py`, T15) & Remaining Track A Notebooks:**
  - Implemented per-attribute classification metrics (PR-AUC, ROC-AUC, P/R/F1), severity evaluation (Spearman, Pearson, Quadratic Weighted Kappa), and the 100-comment flagged test sampler (`export_plausibility_sample`) for manual rationale annotation (`T14`).
  - Added `notebooks/03_train_distilbert_augmented.ipynb` (ready for Run B / `T11` once Meloshane delivers `train_disguised_4types.parquet`).
  - Added `notebooks/04_evaluation_and_plots.ipynb` (runs `T15` Classification & Severity evaluation and exports `100_comment_rationales.csv` for `T14`).
- **Added Auto-Resume Checkpointing (`src/model.py`):** `train_distilbert` now automatically detects the latest `checkpoint_step_*.pt` in Google Drive and resumes training from that step (saving optimizer & scheduler state too).

### Planned
- Implement 5-type obfuscation engine and rule-based normalizer with span mapping (Track B)
- Fine-tune DistilBERT (Run A: clean, Run B: augmented) with Drive checkpointing (Track A)
- Run 4-pillar evaluation suite (Classification, Robustness 2×2 ablation, Severity, SHAP Faithfulness & Plausibility)
- Build interactive Gradio/Streamlit demo and presentation deck

---

## [0.1.0] - 2026-12-14

### Added
- Created [PROJECT_BLUEPRINT.md](PROJECT_BLUEPRINT.md) containing the full end-to-end implementation rundown, repository layout, 7-phase build plan, presentation deck outline, and milestone checklist derived from `NLP Project Proposal - Google Docs (1).pdf`.
- Created and formatted the 2-person parallel task tracker in Google Sheets: [CMSC 176 NLP - Toxic Comment Detection Task Tracker](https://docs.google.com/spreadsheets/d/1YQ_06y0cYT47CeX1k0qVLCA0MI-PIs_qAgRGyQBIrDM/edit) (19 tasks across Track A, Track B, and Shared milestones with Status and Owner dropdowns).
- Initialized `changelog.md` to track project progress, experiments, and presentation deliverables.
