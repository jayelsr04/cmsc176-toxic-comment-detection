"""Streamlit Community Cloud deployment for the CMSC 176 Live Demo.

Deploy free at https://share.streamlit.io connected to this GitHub repo:
  - Main file path: streamlit_app.py
  - Model weights: automatically downloaded from GitHub Release (or MODEL_URL secret/env var).
"""

from __future__ import annotations

import html
import json
import os
import urllib.request
from pathlib import Path

import streamlit as st
import torch
from transformers import AutoTokenizer

from src.inference import LABEL_COLS, ToxicityPipeline
from src.model import DistilBertToxicityClassifier

DEFAULT_MODEL_URL = (
    "https://github.com/jayelsr04/cmsc176-toxic-comment-detection/"
    "releases/download/v1.0-model/best_model.pt"
)
THRESHOLDS_PATH = Path("results/run_b_augmented_thresholds.json")
CACHE_DIR = Path(".model_cache")

SEVERITY_COLORS = {
    "None": "#2e7d32",
    "Mild": "#f9a825",
    "Moderate": "#ef6c00",
    "Severe": "#c62828",
}

EXAMPLES = [
    "You are such an idiot, nobody wants you here.",
    "You are such an id1ot, nobody wants you here.",
    "u r such a stuuuupid l0s3r",
    "what a s t u p i d take, honestly",
    "Thanks for the thoughtful article, I learned a lot.",
    "You are such an idito, nobody wants you here.",
]


def _get_model_url() -> str:
    try:
        if "MODEL_URL" in st.secrets:
            return str(st.secrets["MODEL_URL"])
    except Exception:
        pass
    return os.environ.get("MODEL_URL", DEFAULT_MODEL_URL)


@st.cache_resource(show_spinner="Loading DistilBERT toxicity model (first load may take ~30s)…")
def load_pipeline() -> ToxicityPipeline:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    weights_path = CACHE_DIR / "best_model.pt"

    if not weights_path.exists():
        url = _get_model_url()
        urllib.request.urlretrieve(url, weights_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    model = DistilBertToxicityClassifier().to(device)
    state = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()

    thresholds = json.loads(THRESHOLDS_PATH.read_text(encoding="utf-8"))
    return ToxicityPipeline(model=model, tokenizer=tokenizer, thresholds=thresholds, device=device)


def render_highlighted_html(cleaned: str, explanation: list[dict]) -> str:
    spans = sorted(explanation, key=lambda w: w["start"])
    parts: list[str] = []
    pos = 0
    for w in spans:
        if w["start"] > pos:
            parts.append(html.escape(cleaned[pos : w["start"]]))
        word_html = html.escape(cleaned[w["start"] : w["end"]])
        val = w["value"]
        parts.append(
            f"<span style='background:#fde2e2;color:#991b1b;padding:2px 6px;"
            f"border-radius:6px;font-weight:600;margin:0 2px;'>"
            f"{word_html} <sup style='font-size:0.75em;color:#b91c1c;'>+{val:.2f}</sup></span>"
        )
        pos = w["end"]
    if pos < len(cleaned):
        parts.append(html.escape(cleaned[pos:]))
    return (
        "<div style='font-size:1.05rem;line-height:1.9;padding:12px 14px;"
        "border:1px solid #e2e8f0;border-radius:8px;background:#ffffff;color:#0f172a;'>"
        + "".join(parts)
        + "</div>"
    )


def main() -> None:
    st.set_page_config(
        page_title="Toxic Comment Moderation Demo",
        page_icon="🛡️",
        layout="wide",
    )

    st.title("🛡️ Explainable, Obfuscation-Robust Toxic Comment Detection")
    st.caption("CMSC 176 · Perater & Rabe · UP Cebu · DistilBERT (Run B: Augmented) + Normalizer + SHAP")

    try:
        pipe = load_pipeline()
    except Exception as exc:
        st.error(
            f"Could not load model weights from `{_get_model_url()}`.\n\n"
            f"**Error:** `{exc}`\n\n"
            "Make sure `best_model.pt` is uploaded to the GitHub Release `v1.0-model` "
            "(or set `MODEL_URL` in Streamlit Secrets)."
        )
        st.stop()

    if "comment_input" not in st.session_state:
        st.session_state["comment_input"] = EXAMPLES[2]

    st.markdown("**Try an example:**")
    ex_cols = st.columns(3)
    for idx, ex in enumerate(EXAMPLES):
        if ex_cols[idx % 3].button(ex, key=f"ex_{idx}", use_container_width=True):
            st.session_state["comment_input"] = ex

    col_left, col_right = st.columns([3, 2], gap="large")

    with col_left:
        text = st.text_area("Comment", key="comment_input", height=110, placeholder="Type a comment…")
        c1, c2 = st.columns([1, 1])
        use_norm = c1.checkbox("Use obfuscation normalizer", value=True)
        top_k = c2.slider("Words to highlight (SHAP)", min_value=1, max_value=10, value=5, step=1)
        run_clicked = st.button("Analyze Comment", type="primary", use_container_width=True)

    if run_clicked and text and text.strip():
        with st.spinner("Scoring toxicity & computing SHAP word explanations…"):
            out = pipe.analyze(text, use_normalizer=use_norm, top_k=int(top_k))
            other = pipe.predict_proba([text], use_normalizer=not use_norm)[0][0]

        with col_right:
            st.subheader("Toxicity Scores (7 Attributes)")
            sorted_scores = sorted(out["scores"].items(), key=lambda kv: kv[1], reverse=True)
            for label, score in sorted_scores:
                thresh = pipe.thresholds.get(label, 0.5)
                flag_mark = " 🚩" if score >= thresh else ""
                st.progress(min(max(float(score), 0.0), 1.0), text=f"**{label}**: {score:.0%}{flag_mark}")

        sev = out["severity"]
        flags = ", ".join(out["flags"]) or "none"
        st.markdown(
            f"<div style='font-size:1.15rem;margin:12px 0;'>Severity: "
            f"<span style='background:{SEVERITY_COLORS[sev]};color:white;padding:4px 14px;"
            f"border-radius:14px;font-weight:700;'>{sev}</span>"
            f"&nbsp;&nbsp;&nbsp;Flags: <b>{html.escape(flags)}</b></div>",
            unsafe_allow_html=True,
        )

        st.subheader("Why? Top SHAP Words (Shown as Typed)")
        st.markdown(render_highlighted_html(out["cleaned"], out["explanation"]), unsafe_allow_html=True)

        w_col, cmp_col = st.columns(2, gap="large")
        with w_col:
            st.markdown("#### Top Contributing Words")
            if out["explanation"]:
                for w in out["explanation"]:
                    norm_note = f" *(read as `{w['normalized']}`)*" if w["word"] != w["normalized"] else ""
                    st.markdown(f"- **{w['word']}**{norm_note}: `+{w['value']:.3f}`")
            else:
                st.info("No flagged attribute, so nothing to explain.")

        with cmp_col:
            st.markdown("#### Before vs. After Normalizer")
            with_n, without_n = (out["scores"]["toxicity"], other) if use_norm else (other, out["scores"]["toxicity"])
            st.markdown(f"**Model input:** `{out['model_input']}`")
            st.table(
                {
                    "Mode": ["Without normalizer", "With normalizer"],
                    "Toxicity Score": [f"{without_n:.3f}", f"{with_n:.3f}"],
                }
            )
            st.caption(f"Toxicity flag threshold: {pipe.thresholds['toxicity']:.2f}")


if __name__ == "__main__":
    main()
