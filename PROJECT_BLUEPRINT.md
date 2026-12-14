# Project Blueprint: Explainable & Obfuscation-Robust Toxic Comment Detection

**Course:** CMSC 176 NLP — University of the Philippines Cebu  
**Authors:** Meloshane S. Perater, Jana Leigh Rabe  
**Instructor:** Aileen Joan O. Vicente  
**Source Proposal:** `NLP Project Proposal - Google Docs (1).pdf`

---

## 1. What We Are Building (The Big Picture)

A unified content moderation pipeline for English comments that takes a single raw comment (e.g., `"You are such an id1ot, nobody wants you here."`) and produces **four outputs**:

| Output | Format | Example |
| :--- | :--- | :--- |
| **1. Toxicity Scores** | 7 continuous scores in `[0, 1]` (`toxicity`, `severe_toxicity`, `obscene`, `threat`, `insult`, `identity_attack`, `sexual_explicit`) | `toxicity: 0.91`, `insult: 0.85`, others `< 0.10` |
| **2. Flag Decision** | Attributes meeting/exceeding their validation-tuned F1 thresholds | `toxicity`, `insult` |
| **3. Severity Level** | `None` (not flagged), `Mild` (`< 0.67`), `Moderate` (`0.67` to `< 0.83`), `Severe` (`>= 0.83`) | `Severe` |
| **4. Explanation** | Top 5 contributing words via SHAP, highlighted in the **original** user-typed text (not the normalized version) | `"id1ot" (+0.61)`, `"nobody" (+0.12)` |

---

## 2. Recommended Repository & Workspace Structure

Keep the codebase modular so both team members can work in parallel and Colab notebooks stay clean:

```text
NLP Final Proj/
├── PROJECT_BLUEPRINT.md          # This master guide
├── changelog.md                  # Progress & version log
├── requirements.txt              # Python dependencies
├── src/
│   ├── data.py                   # Load Civil Comments, 200k sampling, light cleaning
│   ├── baseline.py               # TF-IDF + Logistic Regression & toxic lexicon extraction
│   ├── obfuscation.py            # 5 perturbation generators (leetspeak, spacing, repetition, lookalikes, typos)
│   ├── normalizer.py             # Rule-based normalizer + original-text span alignment
│   ├── model.py                  # DistilBERT 7-label architecture & training loop
│   ├── inference.py              # End-to-end pipeline (scores, flags, severity, SHAP)
│   └── evaluate.py               # All 4 evaluation suites (classification, robustness, severity, explainability)
├── notebooks/
│   ├── 01_data_and_baseline.ipynb
│   ├── 02_train_distilbert_clean.ipynb
│   ├── 03_train_distilbert_augmented.ipynb
│   └── 04_evaluation_and_plots.ipynb
├── data/                         # Local/Drive cached splits, lexicon, 100-comment manual rationales
├── checkpoints/                  # Saved to Google Drive every 2,000 steps
└── app.py                        # Gradio/Streamlit live demo for the presentation
```

---

## 3. Tech Stack & Compute Setup

- **Compute:** Google Colab (Free T4 GPU) with Google Drive mounted for checkpoints and cached datasets.
- **Core Libraries:**
  - `torch`, `transformers`, `datasets`, `accelerate` (Hugging Face ecosystem)
  - `scikit-learn` (TF-IDF, Logistic Regression, ROC-AUC, PR-AUC, F1, Cohen's Kappa)
  - `scipy` (Spearman & Pearson correlations)
  - `shap` (SHAP Partition/Text explainer)
  - `gradio` or `streamlit` (Interactive presentation demo)
  - `pandas`, `numpy`, `matplotlib`, `seaborn` (Data & presentation charts)

---

## 4. Phase-by-Phase Implementation Plan

### Phase 1: Data Acquisition & Preprocessing
1. **Load Dataset:** Pull `google/civil_comments` from Hugging Face Datasets (1,804,874 train / 97,320 val / 97,320 test).
2. **Sampling:** Randomly sample **200,000 training comments** using `seed=42`. Keep the **full** validation (97,320) and test (97,320) splits.
3. **Label Handling:**
   - **Baseline & Evaluation:** Binary labels (`score >= 0.5`).
   - **DistilBERT Training:** Continuous annotator fractions (`[0, 1]`) as soft targets so predicted toxicity stays calibrated to the annotators' severity scale.
4. **Light Cleaning:** Strip URLs, HTML tags, and extra whitespace. **Keep stop words and punctuation** (words like `"you"` and `"!"` help signal insults).

### Phase 2: TF-IDF Baseline & Toxic Lexicon
1. **Features:** Combine TF-IDF word n-grams and character n-grams (captures partial misspellings).
2. **Classifier:** Train 7 independent `LogisticRegression` models (one per attribute) on the 200k binary-labeled training sample.
3. **Toxic Lexicon Extraction:** Extract the highest-weighted toxic words from the `toxicity` Logistic Regression model.
4. **Bias Filtering:** Manually/programmatically **exclude identity terms** (e.g., religion, race, gender, orientation terms, following Dixon et al., 2018) from the lexicon so obfuscation only targets genuinely toxic words.

### Phase 3: Obfuscation Engine & Normalizer
1. **Perturbation Generator (5 Types):** Apply disguises to lexicon words found in comments:
   - **Leetspeak:** e.g., `idiot` -> `id1ot`, `a->@`, `e->3`, `i->1`, `o->0`, `s->$`
   - **Spacing:** e.g., `stupid` -> `s t u p i d`
   - **Repetition:** e.g., `stupid` -> `stuuuupid`
   - **Lookalike letters (Homoglyphs):** e.g., Cyrillic/Unicode lookalikes (`а`, `е`, `о`, `і`)
   - **Typos:** e.g., adjacent character swap, deletion, or keyboard neighbor substitution
2. **Dataset Creation:**
   - **Obfuscated Test Set:** Copy of the full 97,320 test split with all **5 perturbation types** applied to lexicon words (tag each modified comment with its perturbation type for per-type reporting).
   - **Disguised Training Copies:** Augmented copies of toxic training comments using **only 4 perturbation types** — **exclude typos** from training so typos remain an *unseen* attack at test time.
3. **Rule-Based Normalizer:**
   - Reverse homoglyphs (Unicode NFKC / confusables map), collapse spaced-out single letters, map leetspeak digits/symbols back to letters, and collapse 3+ repeated characters.
   - **Crucial Detail (Span Mapping):** Track a character/token alignment map between the original comment and the normalized comment so that when SHAP highlights `"idiot"`, the UI highlights `"id1ot"` in the user's original text.

### Phase 4: DistilBERT Fine-Tuning (2 Runs)
- **Model:** `distilbert-base-uncased` with a 7-output classification head (`Linear(768->768) -> ReLU -> Dropout(0.2) -> Linear(768->7) -> Sigmoid`).
- **Loss:** `BCEWithLogitsLoss` against the **soft annotator fractions** (no loss reweighting, to preserve the severity scale).
- **Exact Hyperparameters (Table 3):**
  - Learning rate: `2e-5` (AdamW)
  - Batch size: `32`
  - Epochs: `2`
  - Max sequence length: `256` WordPiece tokens (log the truncation rate!)
  - Weight decay: `0.01`
  - Warm-up: `6%` of total steps
  - Dropout: `0.1` (encoder), `0.2` (head)
  - Precision / Seed: `fp16` mixed precision / `seed=42`
  - Checkpointing: Save to Google Drive every `2,000` steps; keep the checkpoint with the **lowest validation loss**.
- **Two Training Runs:**
  - **Run A (Clean):** Trained on the 200k clean sample.
  - **Run B (Augmented):** Trained on the 200k clean sample + disguised training copies (4 perturbation types, no typos).

### Phase 5: Threshold Tuning, Severity & SHAP
1. **Threshold Tuning:** On the **validation set**, find the threshold per attribute (0.05 to 0.95 grid) that **maximizes F1**. Freeze these 7 thresholds before touching the test set.
2. **Severity Scorer:**
   - If `toxicity` is **not flagged** (below its tuned threshold) -> `None`
   - Flagged & `toxicity < 0.67` -> `Mild`
   - Flagged & `0.67 <= toxicity < 0.83` -> `Moderate`
   - Flagged & `toxicity >= 0.83` -> `Severe`
3. **SHAP Explainer:**
   - Wrap the inference pipeline (`normalizer -> tokenizer -> DistilBERT -> sigmoid`) in a callable for `shap.Explainer` (using `shap.maskers.Text`).
   - Extract the **top 5 positive-contributing words** and map them back to the original comment for highlighting.

### Phase 6: Evaluation Suite (All 4 Pillars)
Run the **2×2 Robustness Ablation** (`Clean Model` vs `Augmented Model` × `Without Normalizer` vs `With Normalizer`) plus the TF-IDF baseline:

1. **Classification (Test Set):**
   - Per-attribute **PR-AUC** (primary metric due to ~8% toxic class imbalance), **ROC-AUC**, **Precision**, **Recall**, and **F1**.
2. **Robustness (Test comments containing lexicon words):**
   - Drop in **Recall** and **F1** from clean to obfuscated text.
   - **Attack Success Rate (ASR):** `% of correctly flagged clean toxic comments that are missed once disguised` — reported **per perturbation type**, explicitly highlighting the **unseen typos**.
3. **Severity (Test Set):**
   - **Spearman** and **Pearson** correlations between predicted `toxicity` score and gold annotator score.
   - **Quadratic Weighted Kappa (QWK)** between predicted and gold severity levels (`None`, `Mild`, `Moderate`, `Severe`).
4. **Explainability:**
   - **Faithfulness (500 flagged test comments):** Compute **Comprehensiveness** (score drop when top-k SHAP words are removed) and **Sufficiency** (score retained when *only* top-k SHAP words are kept), compared against a **random-word baseline**.
   - **Plausibility (100 flagged test comments):** Both proponents manually mark the toxic rationale words in 100 comments (start this early!), then compute **token-level F1** between SHAP's top-5 words and the human-marked words.

### Phase 7: Live Demo & Presentation
- Build a lightweight **Gradio** (or **Streamlit**) web app where the audience/instructor can type any comment (clean or obfuscated like `"u r such a stuuuupid id1ot"`) and immediately see:
  1. The 7 toxicity probability bars + threshold markers
  2. Flagged attributes & color-coded Severity badge (`None` / `Mild` / `Moderate` / `Severe`)
  3. Original comment with the top 5 SHAP words highlighted (with their `+contribution` values)
  4. Optional toggle to compare **Before vs. After Normalizer** live!

---

## 5. Presentation Deck Outline (Recommended)

1. **Title & Problem Statement:** Why content moderation needs *all three* — accuracy, obfuscation robustness, and explainability + severity triage.
2. **System Pipeline:** Show Figure 1 (Raw -> Clean -> Normalize -> DistilBERT -> 7 Scores -> Flags + Severity + SHAP).
3. **Dataset & Preprocessing:** Civil Comments (200k sample, 8% toxic imbalance, soft labels for severity calibration) + Toxic Lexicon (identity terms excluded).
4. **Obfuscation & Robustness Design:** The 5 perturbation types (and why typos are held out as unseen) + the rule-based normalizer.
5. **Model & Training:** TF-IDF Baseline vs. DistilBERT (6 layers, 7 sigmoids, BCE on soft labels, F1 threshold tuning).
6. **Results — 4 Pillars:**
   - Classification table (PR-AUC highlight)
   - 2×2 Robustness ablation chart + ASR per perturbation type (including unseen typos!)
   - Severity correlation & QWK confusion matrix
   - SHAP Faithfulness (vs. random) & Plausibility (token F1 on 100 comments)
7. **Live Demo:** Interactive Gradio/Streamlit demo with disguised profanity.
8. **Limitations & Future Work:** 11% training sample, proxy severity (annotator agreement), no conversation context, English 2015–2017 domain (no Cebuano/Tagalog/code-switching yet).

---

## 6. Practical Tips & Gotchas to Watch Out For

- **Colab Timeouts:** Always mount Google Drive first and save checkpoints every 2,000 steps. With 200k samples, batch size 32 = 6,250 steps/epoch (12,500 steps total for 2 epochs) -> ~1.5–2.5 hours per run on a T4 GPU with `fp16`.
- **SHAP Speed:** Running SHAP on 500 comments can take time. Use `batch_size=32` inside the SHAP prediction wrapper on GPU so it finishes in minutes rather than hours.
- **Start Manual Annotation Early:** The 100-comment plausibility set requires human labeling by the proponents. Export 100 flagged validation/test comments to a CSV as soon as Run A finishes so you can annotate them in parallel with Run B.
- **No Data Leakage:** Never tune thresholds or build the toxic lexicon on the test set — strictly use the training set for the lexicon and the validation set for thresholds.

---

## 7. Milestone Checklist

- [ ] **M1:** Environment setup, `google/civil_comments` loaded, 200k sample + light cleaning verified
- [ ] **M2:** TF-IDF + Logistic Regression baseline trained; toxic lexicon extracted & identity terms filtered
- [ ] **M3:** 5-type obfuscation generator + rule-based normalizer (with span mapping) built and unit-tested
- [ ] **M4:** DistilBERT Run A (clean) trained & checkpointed to Drive
- [ ] **M5:** DistilBERT Run B (augmented, 4 perturbations) trained & checkpointed to Drive
- [ ] **M6:** Validation F1 thresholds frozen; severity & SHAP wrapper implemented
- [ ] **M7:** 100-comment human rationale annotation completed
- [ ] **M8:** Full 4-pillar evaluation & 2×2 ablation results generated
- [ ] **M9:** Interactive Gradio/Streamlit demo working
- [ ] **M10:** Presentation slides & Q&A prep finalized
