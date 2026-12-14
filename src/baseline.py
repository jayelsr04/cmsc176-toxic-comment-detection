"""TF-IDF + Logistic Regression baseline & toxic lexicon extraction (Phase 2)."""

import json
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.data import LABEL_COLS, binarize_labels

# Identity terms excluded from the toxic lexicon (following Dixon et al., 2018)
IDENTITY_TERMS: Set[str] = {
    "gay", "lesbian", "bisexual", "transgender", "trans", "queer", "lgbt", "lgbtq",
    "homosexual", "straight", "heterosexual",
    "male", "female", "man", "men", "woman", "women", "boy", "girl", "gender",
    "muslim", "muslims", "islam", "islamic", "christian", "christians", "catholic",
    "jewish", "jew", "jews", "hindu", "buddhist", "atheist", "sikh",
    "black", "white", "asian", "hispanic", "latino", "latina", "latinx", "african",
    "american", "indian", "chinese", "japanese", "korean", "mexican", "arab",
    "immigrant", "immigrants", "refugee", "refugees", "foreigner",
    "disabled", "autistic", "blind", "deaf", "elderly", "senior",
}


class TfidfBaseline:
    """7 independent Logistic Regression classifiers over word + char TF-IDF features."""

    def __init__(
        self,
        max_word_features: int = 50_000,
        max_char_features: int = 50_000,
        c_reg: float = 1.0,
        seed: int = 42,
    ) -> None:
        self.word_vec = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=max_word_features,
            sublinear_tf=True,
            strip_accents="unicode",
            token_pattern=r"(?u)\b[a-zA-Z]{2,}\b",
        )
        self.char_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            max_features=max_char_features,
            sublinear_tf=True,
        )
        self.c_reg = c_reg
        self.seed = seed
        self.models: Dict[str, LogisticRegression] = {}

    def _transform(self, texts: pd.Series, fit: bool = False):
        if fit:
            x_word = self.word_vec.fit_transform(texts)
            x_char = self.char_vec.fit_transform(texts)
        else:
            x_word = self.word_vec.transform(texts)
            x_char = self.char_vec.transform(texts)
        return hstack([x_word, x_char]).tocsr()

    def fit(self, train_df: pd.DataFrame) -> "TfidfBaseline":
        x_train = self._transform(train_df["clean_text"], fit=True)
        y_train = binarize_labels(train_df)

        for idx, label in enumerate(LABEL_COLS):
            clf = LogisticRegression(
                C=self.c_reg,
                max_iter=1000,
                solver="lbfgs",
                random_state=self.seed,
            )
            clf.fit(x_train, y_train[:, idx])
            self.models[label] = clf

        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        x = self._transform(df["clean_text"], fit=False)
        probs = np.zeros((len(df), len(LABEL_COLS)), dtype=np.float32)
        for idx, label in enumerate(LABEL_COLS):
            probs[:, idx] = self.models[label].predict_proba(x)[:, 1]
        return probs

    def tune_thresholds(self, val_df: pd.DataFrame) -> Dict[str, float]:
        """Find F1-maximizing threshold per attribute on validation data."""
        y_val = binarize_labels(val_df)
        probs = self.predict_proba(val_df)
        thresholds: Dict[str, float] = {}

        grid = np.linspace(0.05, 0.95, 19)
        for idx, label in enumerate(LABEL_COLS):
            best_t, best_f1 = 0.5, -1.0
            for t in grid:
                score = f1_score(y_val[:, idx], (probs[:, idx] >= t).astype(int), zero_division=0)
                if score > best_f1:
                    best_f1 = score
                    best_t = float(t)
            thresholds[label] = round(best_t, 4)

        return thresholds

    def evaluate(
        self, df: pd.DataFrame, thresholds: Dict[str, float]
    ) -> pd.DataFrame:
        """Compute per-attribute ROC-AUC, PR-AUC (primary), Precision, Recall, and F1."""
        y_true = binarize_labels(df)
        probs = self.predict_proba(df)
        rows = []
        for idx, label in enumerate(LABEL_COLS):
            t = thresholds[label]
            y_pred = (probs[:, idx] >= t).astype(int)
            rows.append(
                {
                    "attribute": label,
                    "threshold": t,
                    "pr_auc": average_precision_score(y_true[:, idx], probs[:, idx]),
                    "roc_auc": roc_auc_score(y_true[:, idx], probs[:, idx]),
                    "precision": precision_score(y_true[:, idx], y_pred, zero_division=0),
                    "recall": recall_score(y_true[:, idx], y_pred, zero_division=0),
                    "f1": f1_score(y_true[:, idx], y_pred, zero_division=0),
                }
            )
        return pd.DataFrame(rows)

    def extract_toxic_lexicon(
        self,
        top_k: int = 200,
        min_word_len: int = 3,
        extra_exclude: Set[str] | None = None,
    ) -> List[Tuple[str, float]]:
        """Extract top single-word toxic-weighted terms from the `toxicity` LR model,
        excluding identity terms (Dixon et al., 2018)."""
        clf = self.models["toxicity"]
        word_features = self.word_vec.get_feature_names_out()
        word_weights = clf.coef_[0][: len(word_features)]

        excluded = IDENTITY_TERMS | (extra_exclude or set())
        order = np.argsort(word_weights)[::-1]

        lexicon: List[Tuple[str, float]] = []
        for i in order:
            term = str(word_features[i]).lower()
            if " " in term:
                continue  # single words only for character-level obfuscation
            if len(term) < min_word_len or not term.isalpha():
                continue
            if term in excluded:
                continue
            weight = float(word_weights[i])
            if weight <= 0:
                break
            lexicon.append((term, round(weight, 4)))
            if len(lexicon) >= top_k:
                break

        return lexicon


def save_toxic_lexicon(lexicon: List[Tuple[str, float]], out_path: str | Path) -> Path:
    """Save filtered toxic lexicon to JSON (Handoff 1 -> Track B)."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "count": len(lexicon),
        "words": [w for w, _ in lexicon],
        "weights": {w: wt for w, wt in lexicon},
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
