"""Tiny offline stand-ins for DistilBERT, so Track B code can be tested without a GPU
or a Hugging Face download. The stub 'model' scores a comment as toxic when it contains
words from STUB_TOXIC; real behaviour is checked in Colab with the trained checkpoints."""

import tempfile
from pathlib import Path

import torch
import torch.nn as nn
from transformers import BertTokenizerFast

STUB_TOXIC = {"idiot": 3.0, "stupid": 2.5, "loser": 2.0, "moron": 2.5, "crap": 1.5, "pathetic": 1.5}
WORDS = sorted(set("""you are such an a the nobody wants here what is this so and it everyone knows
honestly thing to say good day cool article great thanks for sharing council will vote on tuesday
i like turtles mayor stop being cares think word kill bill have nice people""".split()) | set(STUB_TOXIC))


def make_tokenizer():
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + list(".,!?'") + WORDS
    vocab += [f"##{c}" for c in "abcdefghijklmnopqrstuvwxyz0123456789"] + list("abcdefghijklmnopqrstuvwxyz0123456789")
    vocab = list(dict.fromkeys(vocab))
    d = Path(tempfile.mkdtemp())
    (d / "vocab.txt").write_text("\n".join(vocab))
    try:  # transformers >= 5
        tok = BertTokenizerFast(vocab={w: i for i, w in enumerate(vocab)}, do_lower_case=True)
    except TypeError:
        tok = BertTokenizerFast(vocab_file=str(d / "vocab.txt"), do_lower_case=True)
    if "idiot" not in tok.vocab:
        tok = BertTokenizerFast(vocab_file=str(d / "vocab.txt"), do_lower_case=True)
    return tok


class StubToxicModel(nn.Module):
    """logit_k = sum of toxic-word weights - 2 (same for all 7 outputs, scaled per label)."""

    def __init__(self, tokenizer):
        super().__init__()
        n = len(tokenizer.vocab)
        w = torch.zeros(n)
        for word, weight in STUB_TOXIC.items():
            w[tokenizer.vocab[word]] = weight
        self.register_buffer("w", w)
        self.register_buffer("scale", torch.tensor([1.0, 0.5, 0.3, 0.1, 0.9, 0.1, 0.1]))

    def forward(self, input_ids, attention_mask):
        s = (self.w[input_ids] * attention_mask).sum(dim=1, keepdim=True)
        return s * self.scale - 2.0


THRESHOLDS = {"toxicity": 0.5, "severe_toxicity": 0.5, "obscene": 0.5, "threat": 0.5,
              "insult": 0.5, "identity_attack": 0.5, "sexual_explicit": 0.5}
