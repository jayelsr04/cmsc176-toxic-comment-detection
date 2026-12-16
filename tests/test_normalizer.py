"""Unit tests for src/normalizer.py (T07). Run: python -m pytest tests -q"""

import pytest

from src.normalizer import Normalizer
from src.obfuscation import TRAIN_TYPES, Obfuscator

# Small stand-in for tokenizer.vocab (word -> rank, lower = more common).
VOCAB_WORDS = [
    "the", "a", "you", "are", "an", "is", "so", "good", "cool", "fool", "what", "such",
    "nobody", "wants", "here", "loser", "looser", "stupid", "idiot", "pathetic", "crap",
    "shit", "moron", "trash", "col", "god", "i", "am", "r", "u", "ur",
]
VOCAB = {w: i for i, w in enumerate(VOCAB_WORDS)}


@pytest.fixture
def norm():
    return Normalizer(vocab=VOCAB)


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("id1ot", "idiot"),
        ("5tup1d", "stupid"),
        ("$h!t", "shit"),
        ("cr4p", "crap"),
        ("l0s3r", "loser"),
        ("m0r0n", "moron"),
    ],
)
def test_leetspeak(norm, raw, expected):
    assert norm(raw) == expected


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("іdіot", "idiot"),            # Cyrillic і
        ("stսрid", "stupid"),          # Armenian ս, Cyrillic р
        ("lоsеr", "loser"),            # Cyrillic о, е
        ("id​iot", "idiot"),                # zero-width space
        ("ｉｄｉｏｔ", "idiot"),  # fullwidth
    ],
)
def test_lookalikes(norm, raw, expected):
    assert norm(raw) == expected


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("stuuuupid", "stupid"),
        ("fooooool", "fool"),       # keeps the real double letter
        ("loooooser", "loser"),     # more common than 'looser'
        ("coool", "cool"),
        ("Sooooo", "So"),
    ],
)
def test_repetition(norm, raw, expected):
    assert norm(raw) == expected


def test_spacing_and_segmentation(norm):
    assert norm("s t u p i d") == "stupid"
    assert norm("you are a s t u p i d") == "you are a stupid"
    assert norm("s t u p i d i d i o t") == "stupid idiot"


@pytest.mark.parametrize(
    "raw",
    ["10am", "2nd", "COVID-19", "@john", "$5", "4x4", "3:30", "http://x.com/a1b2", "mp3"],
)
def test_leaves_numbers_and_codes_alone(norm, raw):
    assert norm(raw) == raw


def test_typos_are_not_fixed(norm):
    assert norm("stupixd") == "stupixd"


def test_span_mapping_points_to_user_text(norm):
    raw = "You are an id1ot, s t u p i d!"
    r = norm.normalize(raw)
    assert r.text == "You are an idiot , stupid !"
    by_norm = {t.norm: t for t in r.tokens}
    assert raw[by_norm["idiot"].orig_start:by_norm["idiot"].orig_end] == "id1ot"
    assert raw[by_norm["stupid"].orig_start:by_norm["stupid"].orig_end] == "s t u p i d"
    i = r.text.index("idiot")
    assert r.original_word(i, i + 5) == "id1ot"
    for t in r.tokens:
        assert r.text[t.norm_start:t.norm_end] == t.norm
        assert raw[t.orig_start:t.orig_end] == t.orig


def test_clean_text_unchanged_except_spacing_of_punctuation(norm):
    raw = "What a good day, you are cool."
    assert norm(raw) == "What a good day , you are cool ."


def test_works_without_vocab():
    n = Normalizer()
    assert n("id1ot stuuupid іdiot s t u p i d") == "idiot stupid idiot stupid"


@pytest.mark.parametrize("ptype", TRAIN_TYPES)
def test_round_trip_recovers_obfuscation(norm, ptype):
    ob = Obfuscator(["idiot", "stupid", "loser", "moron", "crap"], seed=7)
    for _ in range(20):
        dis = ob.obfuscate("what a stupid loser", ptype).text
        assert norm(dis).lower() == "what a stupid loser", (ptype, dis)
