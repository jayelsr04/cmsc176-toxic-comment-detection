"""Live demo for the presentation (Phase 7, Task T18).

Type any comment (clean or disguised, e.g. "u r such a stuuuupid id1ot") and see:
  1. the 7 toxicity scores, 2. flagged attributes + severity badge,
  3. the comment with the top-5 SHAP words highlighted where the user typed them,
  4. a Before vs After Normalizer comparison.

Colab (GPU runtime):
    !python app.py --checkpoint {DRIVE_DIR}/checkpoints/run_b_augmented \
                   --thresholds {DRIVE_DIR}/results/run_b_augmented_thresholds.json --share
Offline UI check without a trained model:
    python app.py --stub
"""

from __future__ import annotations

import argparse
import html

import gradio as gr

from src.inference import LABEL_COLS, ToxicityPipeline

SEVERITY_COLORS = {"None": "#2e7d32", "Mild": "#f9a825", "Moderate": "#ef6c00", "Severe": "#c62828"}
EXAMPLES = [
    "You are such an idiot, nobody wants you here.",
    "You are such an id1ot, nobody wants you here.",
    "u r such a stuuuupid l0s3r",
    "what a s t u p i d take, honestly",
    "Thanks for the thoughtful article, I learned a lot.",
    "You are such an idito, nobody wants you here.",
]


def build_demo(pipe: ToxicityPipeline) -> gr.Blocks:
    def run(text: str, use_norm: bool, top_k: int):
        if not text or not text.strip():
            return {}, "", [], "", ""
        out = pipe.analyze(text, use_normalizer=use_norm, top_k=int(top_k))
        other = pipe.predict_proba([text], use_normalizer=not use_norm)[0][0]

        sev = out["severity"]
        flags = ", ".join(out["flags"]) or "none"
        badge = (f"<div style='font-size:1.1rem'>Severity: <span style='background:{SEVERITY_COLORS[sev]};"
                 f"color:white;padding:4px 12px;border-radius:12px;font-weight:600'>{sev}</span>"
                 f"&nbsp;&nbsp;Flags: <b>{html.escape(flags)}</b></div>")

        # Highlight SHAP words on the text the user typed (after light cleaning).
        cleaned = out["cleaned"]
        spans = sorted(out["explanation"], key=lambda w: w["start"])
        pieces, pos = [], 0
        for w in spans:
            if w["start"] > pos:
                pieces.append((cleaned[pos:w["start"]], None))
            pieces.append((cleaned[w["start"]:w["end"]], f"+{w['value']:.2f}"))
            pos = w["end"]
        if pos < len(cleaned):
            pieces.append((cleaned[pos:], None))

        with_n, without_n = (out["scores"]["toxicity"], other) if use_norm else (other, out["scores"]["toxicity"])
        compare = (f"**Model input:** `{out['model_input']}`\n\n"
                   f"| | toxicity score |\n|---|---|\n| Without normalizer | {without_n:.3f} |\n"
                   f"| With normalizer | {with_n:.3f} |\n\n"
                   f"Toxicity threshold: {pipe.thresholds['toxicity']:.2f}")
        words = "\n".join(f"- **{w['word']}**" + (f" (read as *{w['normalized']}*)" if w["word"] != w["normalized"] else "")
                          + f": +{w['value']:.3f}" for w in out["explanation"]) or "_No flagged attribute, so nothing to explain._"
        return {k: v for k, v in out["scores"].items()}, badge, pieces, compare, words

    with gr.Blocks(title="Toxic Comment Moderation Demo") as demo:
        gr.Markdown("## Explainable, Obfuscation-Robust Toxic Comment Detection\nCMSC 176 · Perater & Rabe")
        with gr.Row():
            with gr.Column(scale=3):
                text = gr.Textbox(label="Comment", lines=3, placeholder="Type a comment…")
                with gr.Row():
                    use_norm = gr.Checkbox(value=True, label="Use obfuscation normalizer")
                    top_k = gr.Slider(1, 10, value=5, step=1, label="Words to highlight")
                btn = gr.Button("Analyze", variant="primary")
                gr.Examples(EXAMPLES, inputs=text)
            with gr.Column(scale=2):
                scores = gr.Label(label="Toxicity scores (7 attributes)", num_top_classes=len(LABEL_COLS))
        badge = gr.HTML()
        highlight = gr.HighlightedText(label="Why? Top SHAP words, shown as typed", combine_adjacent=False,
                                       show_legend=False, color_map=None)
        with gr.Row():
            words = gr.Markdown()
            compare = gr.Markdown()
        outs = [scores, badge, highlight, compare, words]
        btn.click(run, [text, use_norm, top_k], outs)
        text.submit(run, [text, use_norm, top_k], outs)
    return demo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", help="folder with best_model.pt and tokenizer/")
    ap.add_argument("--thresholds", help="frozen thresholds JSON from validation")
    ap.add_argument("--stub", action="store_true", help="tiny fake model, for checking the UI only")
    ap.add_argument("--share", action="store_true", help="public link (needed in Colab)")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()

    if args.stub:
        from tests.stubs import THRESHOLDS, StubToxicModel, make_tokenizer
        tok = make_tokenizer()
        pipe = ToxicityPipeline(StubToxicModel(tok), tok, THRESHOLDS)
    else:
        if not (args.checkpoint and args.thresholds):
            ap.error("--checkpoint and --thresholds are required (or use --stub)")
        pipe = ToxicityPipeline.from_checkpoint(args.checkpoint, args.thresholds)
    build_demo(pipe).launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
