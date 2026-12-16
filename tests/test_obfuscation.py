"""Unit tests for src/obfuscation.py (T06). Run: python -m pytest tests -q"""

import random
from pathlib import Path

import pytest

from src.obfuscation import (
    HOMOGLYPH_MAP,
    IDENTITY_TERMS,
    LEET_MAP,
    PERTURBATION_TYPES,
    TRAIN_TYPES,
    Obfuscator,
    leetspeak,
    load_lexicon,
    lookalike,
    repetition,
    spacing,
    typo,
)

LEXICON_PATH = Path(__file__).resolve().parents[1] / "results" / "toxic_lexicon.json"
WORDS = ["idiot", "stupid", "loser", "pathetic", "fool", "crap", "moron", "trash"]


@pytest.fixture
def rng():
    return random.Random(42)


def test_train_types_exclude_typos():
    assert "typo" not in TRAIN_TYPES
    assert set(TRAIN_TYPES) | {"typo"} == set(PERTURBATION_TYPES)


@pytest.mark.parametrize("word", WORDS)
def test_leetspeak_changes_and_uses_table(word, rng):
    out = leetspeak(word, rng)
    assert out != word and len(out) == len(word)
    for a, b in zip(word, out):
        assert a == b or b in LEET_MAP[a]


def test_spacing(rng):
    assert spacing("stupid", rng) == "s t u p i d"


@pytest.mark.parametrize("word", WORDS)
def test_repetition_has_run_of_three(word, rng):
    out = repetition(word, rng)
    assert any(out[i] == out[i + 1] == out[i + 2] for i in range(len(out) - 2))
    # Removing the extra copies gives back the word.
    import re
    assert re.sub(r"(.)\1{2,}", r"\1", out) in {re.sub(r"(.)\1+", r"\1", word), word}


@pytest.mark.parametrize("word", WORDS)
def test_lookalike_only_homoglyphs(word, rng):
    out = lookalike(word, rng)
    assert out != word and len(out) == len(word)
    for a, b in zip(word, out):
        assert a == b or b in HOMOGLYPH_MAP[a]


@pytest.mark.parametrize("word", WORDS)
def test_typo_is_small_edit(word, rng):
    out = typo(word, rng)
    assert out != word
    assert abs(len(out) - len(word)) <= 1
    assert out[0] == word[0] or len(out) > len(word) or out[1] == word[0]  # first letter kept/near


def test_obfuscator_only_touches_lexicon_words():
    ob = Obfuscator(["idiot", "stupid"], seed=42)
    r = ob.obfuscate("You stupid idiot, idiotic? No.", "spacing")
    assert r.text == "You s t u p i d i d i o t, idiotic? No."
    assert r.n_changed == 2 and r.ptype == "spacing"


def test_whole_word_and_case_insensitive():
    ob = Obfuscator(["ass"], seed=1)
    r = ob.obfuscate("Class assignment. ASS!", "spacing")
    assert r.text == "Class assignment. A S S!"


def test_no_lexicon_word_gives_none():
    ob = Obfuscator(["idiot"], seed=42)
    r = ob.obfuscate("Have a nice day", "leetspeak")
    assert r.ptype == "none" and r.text == "Have a nice day" and r.n_changed == 0


def test_reproducible_with_seed():
    text = "what a stupid pathetic loser"
    a = Obfuscator(WORDS, seed=42).obfuscate(text, "leetspeak").text
    b = Obfuscator(WORDS, seed=42).obfuscate(text, "leetspeak").text
    assert a == b


def test_random_falls_back_when_type_cannot_change():
    # 'junk' has no leet letters; obfuscate_random must still disguise it.
    ob = Obfuscator(["junk"], seed=0)
    r = ob.obfuscate_random("what junk", types=("leetspeak", "spacing"))
    assert r.n_changed == 1 and r.ptype == "spacing"


def test_lexicon_filter_drops_identity_and_function_words():
    words = load_lexicon(LEXICON_PATH)
    assert "idiot" in words and "stupid" in words
    for w in ("gays", "blacks", "mexicans", "indians", "the", "you", "trump"):
        assert w not in words
    assert not set(words) & IDENTITY_TERMS
