# Changelog

All notable changes and milestones for the **Explainable and Obfuscation-Robust Toxic Comment Detection** project (CMSC 176 NLP) will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

---

## [Unreleased]

### Planned
- Set up Python/Colab environment and `requirements.txt`
- Load `google/civil_comments` and generate the 200,000-comment training sample (`seed=42`)
- Build TF-IDF + Logistic Regression baseline and extract filtered toxic lexicon
- Implement 5-type obfuscation engine and rule-based normalizer with span mapping
- Fine-tune DistilBERT (Run A: clean, Run B: augmented) with Drive checkpointing
- Run 4-pillar evaluation suite (Classification, Robustness 2×2 ablation, Severity, SHAP Faithfulness & Plausibility)
- Build interactive Gradio/Streamlit demo and presentation deck

---

## [0.1.0] - 2026-12-14

### Added
- Created [PROJECT_BLUEPRINT.md](PROJECT_BLUEPRINT.md) containing the full end-to-end implementation rundown, repository layout, 7-phase build plan, presentation deck outline, and milestone checklist derived from `NLP Project Proposal - Google Docs (1).pdf`.
- Created and formatted the 2-person parallel task tracker in Google Sheets: [CMSC 176 NLP - Toxic Comment Detection Task Tracker](https://docs.google.com/spreadsheets/d/1YQ_06y0cYT47CeX1k0qVLCA0MI-PIs_qAgRGyQBIrDM/edit) (19 tasks across Track A, Track B, and Shared milestones with Status and Owner dropdowns).
- Initialized `changelog.md` to track project progress, experiments, and presentation deliverables.
