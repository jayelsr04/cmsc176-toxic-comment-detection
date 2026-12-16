"""End-to-end moderation pipeline with SHAP explanations (Phase 5, Task T13).

    raw comment -> light clean -> normalizer -> DistilBERT -> 7 scores
                -> flags (tuned thresholds) + severity level + top-5 SHAP words

SHAP works on WORDS of the normalized comment (via a word-level shap.maskers.Text),
and every word is mapped back to what the user actually typed, so 'idiot' found in
the normalized text is highlighted as 'id1ot' in the original.

Typical use (Colab):

    pipe = ToxicityPipeline.from_checkpoint(f"{DRIVE_DIR}/checkpoints/run_b_augmented",
                                            f"{DRIVE_DIR}/results/run_b_augmented_thresholds.json")
    out = pipe.analyze("You are such an id1ot, nobody wants you here.")
    out["severity"], out["explanation"]
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from src.normalizer import NormalizedText, Normalizer

LABEL_COLS = [
    "toxicity",
    "severe_toxicity",
    "obscene",
    "threat",
    "insult",
    "identity_attack",
    "sexual_explicit",
]

# Same rules as src/data.py light_clean (copied so this file does not need `datasets`).
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_HTML_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


def light_clean(text: str) -> str:
    if not isinstance(text, str):
        return ""
    return _WS_RE.sub(" ", _HTML_RE.sub(" ", _URL_RE.sub(" ", text))).strip()


def severity_level(toxicity_score: float, toxicity_threshold: float) -> str:
    """None (not flagged) / Mild (<0.67) / Moderate (0.67–<0.83) / Severe (>=0.83)."""
    if toxicity_score < toxicity_threshold:
        return "None"
    if toxicity_score < 0.67:
        return "Mild"
    if toxicity_score < 0.83:
        return "Moderate"
    return "Severe"


def _word_tokenizer(s: str, return_offsets_mapping: bool = True) -> Dict[str, list]:
    """Word-level tokenizer for shap.maskers.Text: one unit per space-separated word."""
    ids, offsets = [], []
    for i, m in enumerate(re.finditer(r"\S+", s)):
        ids.append(i)
        offsets.append((m.start(), m.end()))
    out = {"input_ids": ids}
    if return_offsets_mapping:
        out["offset_mapping"] = offsets
    return out


@dataclass
class WordContribution:
    word: str          # what the user typed ('id1ot')
    normalized: str    # what the model saw ('idiot')
    value: float       # SHAP contribution to the explained score
    start: int         # character span in the ORIGINAL comment
    end: int

    def as_dict(self) -> Dict:
        return {"word": self.word, "normalized": self.normalized, "value": round(self.value, 4),
                "start": self.start, "end": self.end}


class ToxicityPipeline:
    def __init__(self, model: torch.nn.Module, tokenizer, thresholds: Dict[str, float],
                 normalizer: Optional[Normalizer] = None, use_normalizer: bool = True,
                 device: Optional[torch.device] = None, max_length: int = 256, batch_size: int = 32):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device).eval()
        self.tokenizer = tokenizer
        self.thresholds = {k: float(thresholds[k]) for k in LABEL_COLS}
        self.normalizer = normalizer if normalizer is not None else Normalizer(vocab=getattr(tokenizer, "vocab", None))
        self.use_normalizer = use_normalizer
        self.max_length = max_length
        self.batch_size = batch_size

    # ------------------------------------------------------------------ loading
    @classmethod
    def from_checkpoint(cls, checkpoint_dir: str | Path, thresholds_json: str | Path, **kwargs) -> "ToxicityPipeline":
        """Load best_model.pt + tokenizer/ saved by src.model.train_distilbert."""
        from transformers import AutoTokenizer

        from src.model import DistilBertToxicityClassifier

        ckpt = Path(checkpoint_dir)
        tok_dir = ckpt / "tokenizer"
        tokenizer = AutoTokenizer.from_pretrained(tok_dir if tok_dir.exists() else "distilbert-base-uncased")
        model = DistilBertToxicityClassifier()
        state = torch.load(ckpt / "best_model.pt", map_location="cpu")
        if "model_state_dict" in state:  # a checkpoint_step_*.pt file was given instead
            state = state["model_state_dict"]
        model.load_state_dict(state)
        thresholds = json.loads(Path(thresholds_json).read_text())
        return cls(model, tokenizer, thresholds, **kwargs)

    # ------------------------------------------------------------------ text prep
    def prepare(self, raw: str, use_normalizer: Optional[bool] = None) -> NormalizedText:
        """Light-clean then normalize. Spans in the result point into the CLEANED text."""
        use = self.use_normalizer if use_normalizer is None else use_normalizer
        cleaned = light_clean(raw)
        return self.normalizer.normalize(cleaned) if use else Normalizer.tokenize_only(cleaned)

    # ------------------------------------------------------------------ scoring
    @torch.no_grad()
    def predict_proba_prepared(self, texts: Sequence[str]) -> np.ndarray:
        """Scores for texts that are ALREADY cleaned/normalized. Returns (n, 7) in [0, 1]."""
        out = []
        texts = [t if isinstance(t, str) else "" for t in texts]
        for i in range(0, len(texts), self.batch_size):
            enc = self.tokenizer(list(texts[i:i + self.batch_size]), truncation=True, max_length=self.max_length,
                                 padding=True, return_tensors="pt")
            with torch.autocast(device_type="cuda", enabled=self.device.type == "cuda"):
                logits = self.model(enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device))
            out.append(torch.sigmoid(logits.float()).cpu().numpy())
        return np.vstack(out) if out else np.zeros((0, len(LABEL_COLS)), dtype=np.float32)

    def predict_proba(self, raw_texts: Sequence[str], use_normalizer: Optional[bool] = None) -> np.ndarray:
        prepared = [self.prepare(t, use_normalizer).text for t in raw_texts]
        return self.predict_proba_prepared(prepared)

    # ------------------------------------------------------------------ SHAP
    def _mask_token(self) -> str:
        # Hidden words are replaced by [MASK] (the usual choice for BERT-style models in SHAP).
        return getattr(self.tokenizer, "mask_token", None) or "[MASK]"

    def explain_prepared(self, prepared: NormalizedText, attribute: str = "toxicity", top_k: int = 5,
                         max_evals: int = 500) -> List[WordContribution]:
        """SHAP word contributions for one prepared comment, mapped back to original words.

        Returns the top_k words with the largest POSITIVE contribution, highest first.
        """
        import shap

        if not prepared.tokens:
            return []
        col = LABEL_COLS.index(attribute)

        def f(texts):
            return self.predict_proba_prepared([str(t) for t in texts])[:, col]

        masker = shap.maskers.Text(_word_tokenizer, mask_token=self._mask_token(), collapse_mask_token=True)
        explainer = shap.Explainer(f, masker, silent=True)
        sv = explainer([prepared.text], max_evals=max_evals)
        values = np.asarray(sv.values[0], dtype=float)
        if len(values) != len(prepared.tokens):  # defensive: should never happen
            raise RuntimeError(f"SHAP returned {len(values)} values for {len(prepared.tokens)} words")
        return self._top_words(prepared, values, top_k)

    @staticmethod
    def _top_words(prepared: NormalizedText, values: np.ndarray, top_k: int) -> List[WordContribution]:
        order = [i for i in np.argsort(-values) if values[i] > 0 and any(ch.isalnum() for ch in prepared.tokens[i].norm)]
        out = []
        for i in order[:top_k]:
            t = prepared.tokens[i]
            out.append(WordContribution(t.orig, t.norm, float(values[i]), t.orig_start, t.orig_end))
        return out

    def word_shap_values(self, prepared: NormalizedText, attribute: str = "toxicity", max_evals: int = 500) -> np.ndarray:
        """All per-word SHAP values (same order as prepared.tokens). Used by the faithfulness eval."""
        import shap

        col = LABEL_COLS.index(attribute)
        masker = shap.maskers.Text(_word_tokenizer, mask_token=self._mask_token(), collapse_mask_token=True)
        explainer = shap.Explainer(lambda t: self.predict_proba_prepared([str(x) for x in t])[:, col],
                                   masker, silent=True)
        return np.asarray(explainer([prepared.text], max_evals=max_evals).values[0], dtype=float)

    # ------------------------------------------------------------------ all outputs
    def analyze(self, raw: str, explain: bool = True, top_k: int = 5, use_normalizer: Optional[bool] = None,
                max_evals: int = 500) -> Dict:
        """All four outputs from the proposal (Table 1) for one comment."""
        prepared = self.prepare(raw, use_normalizer)
        probs = self.predict_proba_prepared([prepared.text])[0]
        scores = {k: round(float(v), 4) for k, v in zip(LABEL_COLS, probs)}
        flags = [k for k in LABEL_COLS if scores[k] >= self.thresholds[k]]
        result = {
            "input": raw,
            "cleaned": prepared.original,
            "model_input": prepared.text,
            "scores": scores,
            "flags": flags,
            "severity": severity_level(scores["toxicity"], self.thresholds["toxicity"]),
            "explanation": [],
        }
        if explain and flags:
            attr = "toxicity" if "toxicity" in flags else flags[0]
            result["explained_attribute"] = attr
            result["explanation"] = [w.as_dict() for w in self.explain_prepared(prepared, attr, top_k, max_evals)]
        return result
