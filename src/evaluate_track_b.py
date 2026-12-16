"""Track B evaluation: robustness ablation (T16) and SHAP explainability (T17).

Robustness (T16) — on test comments that contain a lexicon word:
  * recall and F1 on clean vs obfuscated text, and the drop between them
  * attack success rate (ASR): of the toxic comments the system flags when clean,
    the share it misses once disguised (Kurita et al., 2019)
  * reported per perturbation type; 'typo' is marked as the UNSEEN attack
  Run once per system: Clean/Augmented model x with/without normalizer (+ TF-IDF baseline).

Explainability (T17):
  * Faithfulness on flagged comments (DeYoung et al., 2020, ERASER):
      comprehensiveness = p(full) - p(full with top-k words removed)   (higher = better)
      sufficiency       = p(full) - p(only the top-k words)            (lower  = better)
    compared with k randomly chosen words.
  * Plausibility: token-level F1 between SHAP's top-5 words and the words the
    proponents marked in 100 comments (Mathew et al., 2021, HateXplain).
"""

from __future__ import annotations

import re
from typing import Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score

from src.normalizer import NormalizedText

SEEN_TYPES = ("leetspeak", "spacing", "repetition", "lookalike")
UNSEEN_TYPES = ("typo",)


# --------------------------------------------------------------------------- #
# T16: robustness
# --------------------------------------------------------------------------- #

def robustness_table(system: str, y_true: np.ndarray, clean_scores: np.ndarray, obf_scores: np.ndarray,
                     perturbation: Sequence[str], threshold: float) -> pd.DataFrame:
    """One row per perturbation type plus 'all', for one system.

    y_true: binary gold toxicity (score >= 0.5); *_scores: predicted toxicity in [0, 1]
    for the SAME comments before and after disguising.
    """
    y_true = np.asarray(y_true).astype(int)
    pc = (np.asarray(clean_scores) >= threshold).astype(int)
    po = (np.asarray(obf_scores) >= threshold).astype(int)
    pert = np.asarray(perturbation)
    rows = []
    for ptype in list(dict.fromkeys(pert.tolist())) + ["all"]:
        m = np.ones_like(y_true, dtype=bool) if ptype == "all" else pert == ptype
        yt, a, b = y_true[m], pc[m], po[m]
        caught = (yt == 1) & (a == 1)
        rows.append({
            "system": system,
            "perturbation": ptype,
            "seen_in_training": "unseen" if ptype in UNSEEN_TYPES else ("seen" if ptype in SEEN_TYPES else "-"),
            "n": int(m.sum()),
            "n_toxic": int(yt.sum()),
            "recall_clean": recall_score(yt, a, zero_division=0),
            "recall_obf": recall_score(yt, b, zero_division=0),
            "f1_clean": f1_score(yt, a, zero_division=0),
            "f1_obf": f1_score(yt, b, zero_division=0),
            "asr": float(((b == 0) & caught).sum() / caught.sum()) if caught.sum() else float("nan"),
        })
    df = pd.DataFrame(rows)
    df["recall_drop"] = df["recall_clean"] - df["recall_obf"]
    df["f1_drop"] = df["f1_clean"] - df["f1_obf"]
    order = ["system", "perturbation", "seen_in_training", "n", "n_toxic", "recall_clean", "recall_obf",
             "recall_drop", "f1_clean", "f1_obf", "f1_drop", "asr"]
    return df[order]


def run_robustness(systems: Dict[str, Callable[[List[str]], np.ndarray]], thresholds: Dict[str, float],
                   obf_df: pd.DataFrame, text_col: str = "clean_text", gold_col: str = "toxicity") -> pd.DataFrame:
    """Evaluate several systems on the obfuscated test set (from make_obfuscated_test).

    systems: name -> function(list of raw comments) -> toxicity scores (n,)
    thresholds: name -> frozen validation threshold for 'toxicity'
    Only rows with has_lexicon=True are used (the comments that were actually disguised).
    """
    sub = obf_df[obf_df["has_lexicon"]].reset_index(drop=True)
    clean = sub[f"{text_col}_original"].tolist()
    obf = sub[text_col].tolist()
    y = (sub[gold_col].to_numpy() >= 0.5).astype(int)
    tables = []
    for name, fn in systems.items():
        tables.append(robustness_table(name, y, fn(clean), fn(obf), sub["perturbation"].tolist(), thresholds[name]))
    return pd.concat(tables, ignore_index=True)


def ablation_summary(robust_df: pd.DataFrame) -> pd.DataFrame:
    """Compact 2x2 view: ASR per perturbation type (rows) for each system (columns)."""
    return robust_df.pivot_table(index="perturbation", columns="system", values="asr").round(3)


# --------------------------------------------------------------------------- #
# T17: faithfulness
# --------------------------------------------------------------------------- #

def _is_word(tok: str) -> bool:
    return any(ch.isalnum() for ch in tok)


def _join(tokens: Iterable[str]) -> str:
    return " ".join(tokens)


def faithfulness(pipe, prepared_list: Sequence[NormalizedText], attribute: str = "toxicity", k: int = 5,
                 n_random: int = 5, seed: int = 42, max_evals: int = 500,
                 progress: bool = True) -> pd.DataFrame:
    """Comprehensiveness & sufficiency of SHAP top-k words vs k random words, per comment.

    pipe: src.inference.ToxicityPipeline; prepared_list: outputs of pipe.prepare(raw).
    Removed words are deleted (not masked), as in ERASER.
    """
    from src.inference import LABEL_COLS

    col = LABEL_COLS.index(attribute)
    rng = np.random.default_rng(seed)
    it = prepared_list
    if progress:
        try:
            from tqdm.auto import tqdm
            it = tqdm(prepared_list, desc="Faithfulness")
        except ImportError:
            pass
    rows = []
    for prep in it:
        toks = [t.norm for t in prep.tokens]
        word_idx = [i for i, t in enumerate(toks) if _is_word(t)]
        if not word_idx:
            continue
        kk = min(k, len(word_idx))
        values = pipe.word_shap_values(prep, attribute, max_evals)
        top = sorted(word_idx, key=lambda i: -values[i])[:kk]
        rand_sets = [rng.choice(word_idx, size=kk, replace=False).tolist() for _ in range(n_random)]

        texts = [prep.text]
        for chosen in [top] + rand_sets:
            keep = set(chosen)
            texts.append(_join(t for i, t in enumerate(toks) if i not in keep))   # removed
            texts.append(_join(toks[i] for i in sorted(keep)))                     # only these
        p = pipe.predict_proba_prepared(texts)[:, col]
        full = p[0]
        comp = [full - p[1 + 2 * j] for j in range(1 + n_random)]
        suff = [full - p[2 + 2 * j] for j in range(1 + n_random)]
        rows.append({
            "text": prep.original,
            "n_words": len(word_idx),
            "k": kk,
            "p_full": float(full),
            "comprehensiveness_shap": float(comp[0]),
            "comprehensiveness_random": float(np.mean(comp[1:])),
            "sufficiency_shap": float(suff[0]),
            "sufficiency_random": float(np.mean(suff[1:])),
            "top_words": [prep.tokens[i].orig for i in top],
        })
    return pd.DataFrame(rows)


def faithfulness_summary(faith_df: pd.DataFrame) -> pd.DataFrame:
    """Mean comprehensiveness / sufficiency for SHAP vs random words, with a paired sign test."""
    from scipy.stats import wilcoxon

    out = []
    for metric, better in (("comprehensiveness", "higher"), ("sufficiency", "lower")):
        a, b = faith_df[f"{metric}_shap"], faith_df[f"{metric}_random"]
        try:
            pval = float(wilcoxon(a, b).pvalue)
        except ValueError:
            pval = float("nan")
        out.append({"metric": metric, "better_is": better, "shap": a.mean(), "random": b.mean(),
                    "difference": a.mean() - b.mean(), "wilcoxon_p": pval, "n": len(faith_df)})
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- #
# T17: plausibility
# --------------------------------------------------------------------------- #

def _words(s: str) -> List[str]:
    """Split an annotation cell like 'idiot, stupid; loser' into lowercase words."""
    if not isinstance(s, str):
        return []
    return [w for w in (re.sub(r"[^\w\s]", "", p).strip().lower() for p in re.split(r"[,;|\n]", s)) if w]


def _canon(word: str) -> str:
    return re.sub(r"[^\w]", "", word).lower()


def plausibility(pipe, annotations: pd.DataFrame, text_col: str = "text", human_col: str = "human_rationale_words",
                 top_k: int = 5, max_evals: int = 500, progress: bool = True) -> pd.DataFrame:
    """Token-level precision/recall/F1 of SHAP's top-k words vs human-marked words, per comment.

    annotations: the filled-in 100_comment_rationales.csv (words separated by commas).
    A SHAP word matches a human word if either what the user typed or its normalized
    form equals it (so 'id1ot' counts if the annotator wrote 'id1ot' or 'idiot').
    Comments with no human words are skipped.
    """
    rows = []
    it = annotations.iterrows()
    if progress:
        try:
            from tqdm.auto import tqdm
            it = tqdm(list(it), desc="Plausibility")
        except ImportError:
            pass
    for idx, row in it:
        gold = set(_words(row[human_col]))
        if not gold:
            continue
        prep = pipe.prepare(row[text_col])
        words = pipe.explain_prepared(prep, "toxicity", top_k, max_evals)
        pred = [{_canon(w.word), _canon(w.normalized)} for w in words]
        tp_pred = sum(1 for forms in pred if forms & gold)
        matched_gold = {g for g in gold if any(g in forms for forms in pred)}
        precision = tp_pred / len(pred) if pred else 0.0
        recall = len(matched_gold) / len(gold)
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({"row": idx, "gold": sorted(gold), "shap_top": [w.word for w in words],
                     "precision": precision, "recall": recall, "f1": f1})
    return pd.DataFrame(rows)
