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
- **Completed Phase 3 code (T06–T08, Track B / Meloshane):**
  - Added `src/obfuscation.py` (T06): 5 perturbation types (leetspeak, spacing, repetition, lookalike homoglyphs, typos), seeded `Obfuscator`, and `load_lexicon()` which drops identity terms (Dixon et al., 2018) and function/topic words (`the`, `you`, `trump`, ...) from `toxic_lexicon.json` (200 -> 166 words).
  - Added `src/normalizer.py` (T07): reverses lookalikes (+ zero-width/fullwidth), leetspeak, spacing and repetition; every token keeps its span in the original text for SHAP highlighting. Pass `vocab=tokenizer.vocab` for best results. Typos are intentionally not reversed (unseen attack).
  - Added `make_obfuscated_test()` / `make_disguised_train()`, `scripts/make_obfuscated_data.py` and `notebooks/05_make_obfuscated_data.ipynb` (T08) -> `test_obfuscated_5types.parquet`, `train_disguised_4types.parquet` (Handoff 2), `obfuscation_summary.json`.
  - Added `tests/` (74 unit tests). Normalizer recovery on synthetic sentences (30k-word vocab): lookalike 100%, leetspeak 99.6%, repetition 99.0%, spacing 96.0%, typo 0% (by design).
- **Built Track B pipeline, evaluation and demo code (T13, T16, T17, T18 / Meloshane):**
  - Added `src/inference.py` (T13): `ToxicityPipeline` (clean -> normalize -> DistilBERT -> 7 scores, flags, severity) with word-level SHAP (`shap.maskers.Text`, hidden words -> `[MASK]`); top-5 words are mapped back to what the user typed (`idiot` -> `id1ot`). `from_checkpoint()` loads `best_model.pt` + `tokenizer/`.
  - Added `src/evaluate_track_b.py` (T16/T17): per-type robustness table (recall/F1 clean vs obfuscated, drops, attack success rate, typo marked unseen), 2x2 ablation summary, ERASER faithfulness (comprehensiveness/sufficiency, SHAP top-5 vs random, Wilcoxon test) and HateXplain-style token F1 plausibility.
  - Added `notebooks/06_track_b_robustness_and_explainability.ipynb` (T16/T17) and `notebooks/07_live_demo.ipynb` + `app.py` (T18, Gradio: score bars, severity badge, SHAP highlights on typed text, before/after normalizer).
  - Added `tests/stubs.py` (offline stub model/tokenizer) and `tests/test_inference_and_eval.py`; 81 tests pass. Code is verified on the stub only; real numbers come from running notebooks 06/07 in Colab after T10–T12.
- **Completed T10 (DistilBERT Run A — Clean 200k Training):**
  - Finished all 12,500 steps (2 epochs) on Colab T4 GPU and saved `best_model.pt` to Drive.
  - Downloaded & committed `results/run_a_clean_test_metrics.csv` and `results/run_a_clean_thresholds.json`.
  - Major gains over TF-IDF baseline on Test Set (97,320 comments): `toxicity` PR-AUC **0.7839** (vs 0.6843), `insult` **0.7914** (vs 0.7033), `obscene` **0.6427** (vs 0.3489), `sexual_explicit` **0.5444** (vs 0.1878), `identity_attack` **0.4395** (vs 0.2945), `threat` **0.4037** (vs 0.1656).
  - Run A Severity evaluation (`results/run_a_clean_severity_metrics.json`): Pearson **0.8128**, Spearman **0.6201**, QWK **0.7321**.
- **Completed T11 & T12 (DistilBERT Run B — Augmented 212k Training + Frozen Thresholds):**
  - Finished all 13,268 steps (2 epochs) on Colab T4 GPU (`200k clean + 12,270 4-type disguised copies`, no typos) and saved `best_model.pt` to Drive.
  - Downloaded & committed `results/run_b_augmented_test_metrics.csv` and `results/run_b_augmented_thresholds.json`.
  - Clean-test performance preserved (and improved recall/F1 on `obscene`, `threat`, `identity_attack`, `sexual_explicit`): `toxicity` PR-AUC **0.7757** / ROC-AUC **0.9681** / F1 **0.6968** (`recall=0.7157`).
- **Completed T15 (Full Track A Classification & Severity Evaluation):**
  - Downloaded & committed `results/run_b_augmented_severity_metrics.json`: Pearson **0.8089**, Spearman **0.6189**, QWK **0.7336** (slightly higher QWK than Run A's 0.7321!).
  - **100% of Track A (Jana: T02–T05, T09–T12, T15) is complete!**

### Planned
- Fine-tune DistilBERT (Run A: clean, Run B: augmented) with Drive checkpointing (Track A)
- Run 4-pillar evaluation suite (Track B code ready: notebook 06) (Classification, Robustness 2×2 ablation, Severity, SHAP Faithfulness & Plausibility)
- Build interactive Gradio/Streamlit demo and presentation deck

---

## [0.1.0] - 2026-12-14

### Added
- Created [PROJECT_BLUEPRINT.md](PROJECT_BLUEPRINT.md) containing the full end-to-end implementation rundown, repository layout, 7-phase build plan, presentation deck outline, and milestone checklist derived from `NLP Project Proposal - Google Docs (1).pdf`.
- Created and formatted the 2-person parallel task tracker in Google Sheets: [CMSC 176 NLP - Toxic Comment Detection Task Tracker](https://docs.google.com/spreadsheets/d/1YQ_06y0cYT47CeX1k0qVLCA0MI-PIs_qAgRGyQBIrDM/edit) (19 tasks across Track A, Track B, and Shared milestones with Status and Owner dropdowns).
- Initialized `changelog.md` to track project progress, experiments, and presentation deliverables.
