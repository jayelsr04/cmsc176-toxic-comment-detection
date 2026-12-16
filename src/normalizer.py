"""Rule-based obfuscation normalizer with original-text span mapping (Phase 3, Task T07).

Undoes four of the five disguises from src/obfuscation.py:

    lookalike   іdіot        -> idiot   (homoglyph table + NFKC, zero-width chars removed)
    leetspeak   id1ot, $tup1d -> idiot, stupid
    spacing     s t u p i d  -> stupid
    repetition  stuuuupid    -> stupid

Typos are NOT undone: they are the unseen attack the normalizer is not designed for.

Every output token remembers the character span of the text the user actually
typed, so SHAP highlights on 'idiot' can be drawn on 'id1ot' (see `NormalizedText`).

Vocabulary (recommended): pass `vocab=` a set of ordinary English words, e.g. the
DistilBERT WordPiece vocabulary (`set(tokenizer.vocab)`). The normalizer then only
accepts a leet/repetition rewrite that produces a real word, and can split
spaced-out runs like 'a s t u p i d' into 'a stupid'. Without a vocabulary it falls
back to fixed rules (see docstrings), which are less careful.
"""

from __future__ import annotations

import itertools
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

# Reverse of src/obfuscation.py tables, plus a few extra common homoglyphs.
HOMOGLYPH_REVERSE: Dict[str, str] = {
    "а": "a", "А": "A", "α": "a", "Α": "A",
    "с": "c", "С": "C", "ϲ": "c",
    "е": "e", "Е": "E", "ε": "e", "Ε": "E",
    "і": "i", "І": "I", "ι": "i", "Ι": "I", "ı": "i",
    "ј": "j", "Ј": "J",
    "о": "o", "О": "O", "ο": "o", "Ο": "O",
    "р": "p", "Р": "P", "ρ": "p", "Ρ": "P",
    "ѕ": "s", "Ѕ": "S",
    "х": "x", "Х": "X", "χ": "x", "Χ": "X",
    "у": "y", "У": "Y", "γ": "y",
    "һ": "h", "Н": "H", "Η": "H",
    "κ": "k", "К": "K", "Κ": "K",
    "ո": "n", "ս": "u", "ԁ": "d",
    "В": "B", "Β": "B", "М": "M", "Μ": "M", "Т": "T", "Τ": "T",
    "Ν": "N", "Ζ": "Z",
}

# Leet char -> candidate letters (first = default when no vocabulary is given).
LEET_REVERSE: Dict[str, Tuple[str, ...]] = {
    "4": ("a",), "@": ("a",),
    "3": ("e",),
    "1": ("i", "l"), "!": ("i", "l"), "|": ("l", "i"),
    "0": ("o",),
    "5": ("s",), "$": ("s",),
    "7": ("t",), "+": ("t",),
    "9": ("g",), "8": ("b",),
}
LEET_CHARS = set(LEET_REVERSE)

ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍⁠﻿­"), None)

# Ordinals, times, units etc. that look like leet but are not ("2nd", "10am", "5k").
_NUMBERISH = re.compile(r"^\d+(st|nd|rd|th|s|am|pm|k|m|b|x|yr|yrs|ish|mm|cm|km|kg|lb|lbs|g|ft|hr|hrs|min|mph|d|%)?$",
                        re.IGNORECASE)

_CODEISH = re.compile(r"^[A-Za-z]+-?\d{2,}$")

# Token = run of non-space characters. Leading/trailing punctuation is split off,
# except leet symbols that sit next to letters ('$hit', 'id!ot').
_TOKEN = re.compile(r"\S+")
_LEAD_PUNCT = re.compile(r"^[\"'(\[{<«“‘*_~#]+")
_TRAIL_PUNCT = re.compile(r"[\"')\]}>»”’.,;:?!*_~]+$")
_SPACED_SEP = {" ", ".", "-", "_", "*"}


@dataclass
class Token:
    norm: str          # normalized form, e.g. 'idiot'
    orig: str          # what the user typed, e.g. 'id1ot' or 's t u p i d'
    orig_start: int    # character span in the ORIGINAL text
    orig_end: int
    norm_start: int = 0  # character span in the NORMALIZED text
    norm_end: int = 0
    rules: List[str] = field(default_factory=list)  # which rules fired

    @property
    def changed(self) -> bool:
        return self.norm != self.orig


@dataclass
class NormalizedText:
    original: str
    text: str
    tokens: List[Token]

    def to_original_span(self, norm_start: int, norm_end: int) -> Optional[Tuple[int, int]]:
        """Map a character span in the normalized text to the span the user typed."""
        hit = [t for t in self.tokens if t.norm_start < norm_end and norm_start < t.norm_end]
        if not hit:
            return None
        return min(t.orig_start for t in hit), max(t.orig_end for t in hit)

    def original_word(self, norm_start: int, norm_end: int) -> Optional[str]:
        span = self.to_original_span(norm_start, norm_end)
        return None if span is None else self.original[span[0]:span[1]]

    def token_at(self, norm_char: int) -> Optional[Token]:
        for t in self.tokens:
            if t.norm_start <= norm_char < t.norm_end:
                return t
        return None


class Normalizer:
    """Reverse lookalikes, leetspeak, spacing and letter repetition.

    >>> n = Normalizer(vocab={"you", "are", "an", "idiot", "stupid", "a"})
    >>> r = n.normalize("You are an id1ot, s t u p i d")
    >>> r.text
    'You are an idiot , stupid'
    >>> r.original_word(*[(t.norm_start, t.norm_end) for t in r.tokens if t.norm == 'idiot'][0])
    'id1ot'
    """

    def __init__(self, vocab: Optional[Iterable[str] | Mapping[str, int]] = None, max_leet_candidates: int = 64,
                 max_segment_words: int = 4):
        """vocab: a set of words, or a word -> rank mapping (lower = more common).

        `tokenizer.vocab` from distilbert-base-uncased is such a mapping: its ids are
        roughly frequency-ordered, so ties ('loser' vs 'looser') go to the common word.
        """
        self.vocab: Optional[Dict[str, int]] = None
        if vocab is not None:
            items = vocab.items() if isinstance(vocab, Mapping) else ((w, i) for i, w in enumerate(vocab))
            self.vocab = {}
            for w, rank in items:
                # WordPiece vocab has '##' sub-pieces and [SPECIAL] tokens; keep whole words only.
                if w and w.isalpha() and not w.startswith("##"):
                    w = w.lower()
                    self.vocab[w] = min(rank, self.vocab.get(w, rank))
        self.max_leet_candidates = max_leet_candidates
        self.max_segment_words = max_segment_words

    # ------------------------------------------------------------------ helpers
    def _in_vocab(self, word: str) -> bool:
        return self.vocab is not None and word.lower() in self.vocab

    def _best(self, candidates: Iterable[str]) -> Optional[str]:
        """Most common candidate that is a real word (None if none are)."""
        best, best_rank = None, None
        for c in candidates:
            r = self.vocab.get(c.lower()) if self.vocab is not None else None
            if r is not None and (best_rank is None or r < best_rank):
                best, best_rank = c, r
        return best

    @staticmethod
    def _fix_chars(s: str) -> Tuple[str, bool]:
        """Remove zero-width chars, map homoglyphs, NFKC-fold fullwidth letters."""
        out = s.translate(ZERO_WIDTH)
        out = "".join(HOMOGLYPH_REVERSE.get(ch, ch) for ch in out)
        out = "".join(unicodedata.normalize("NFKC", ch) if ord(ch) > 127 else ch for ch in out)
        return out, out != s

    def _deleet(self, core: str) -> Optional[str]:
        """Return the de-leeted word, or None if the token should be left alone."""
        has_alpha = any(ch.isalpha() for ch in core)
        leet_pos = [i for i, ch in enumerate(core) if ch in LEET_CHARS]
        if not has_alpha or not leet_pos or _NUMBERISH.match(core):
            return None
        mention = core[0] == "@" and len(leet_pos) == 1  # '@john' is a mention, '@wful' is not
        if any(not (ch.isalpha() or ch in LEET_CHARS or ch in "'-") for ch in core):
            return None  # contains other symbols, e.g. URLs or '3:30'
        if self.vocab is not None and self._in_vocab(core):
            return None  # already a real word
        options = [LEET_REVERSE[core[i]] for i in leet_pos]
        if self.vocab is None:
            # Without a vocabulary, skip tokens that look like names/codes: 'covid19', '4x4'.
            if mention or _CODEISH.match(core) or len(leet_pos) > sum(ch.isalpha() for ch in core):
                return None
            choice = [o[0] for o in options]
            return self._fill(core, leet_pos, choice)
        cands = []
        for n, choice in enumerate(itertools.product(*options)):
            if n >= self.max_leet_candidates:
                break
            cand = self._fill(core, leet_pos, choice)
            cands.append(cand)
            fixed = self._fix_repeats(cand)
            if fixed != cand:
                cands.append(fixed)
        best = self._best(cands)
        if best is not None:
            return best
        if mention:
            return None
        # No real word found (e.g. a rare word like '8uff0on'). Still rewrite when a leet
        # char sits inside the word, or the word opens with one ('1mbecile'): digits used
        # that way are almost never legitimate text.
        alpha = [i for i, ch in enumerate(core) if ch.isalpha()]
        inside = any(alpha[0] < i < alpha[-1] for i in leet_pos)
        opens = leet_pos[0] == 0 and len(alpha) >= 3 and core[1].isalpha()
        if inside or opens:
            return self._fill(core, leet_pos, [o[0] for o in options])
        return None

    @staticmethod
    def _fill(core: str, pos: Sequence[int], letters: Sequence[str]) -> str:
        chars = list(core)
        for i, letter in zip(pos, letters):
            chars[i] = letter.upper() if (i > 0 and chars[i - 1].isupper() and core.isupper()) else letter
        return "".join(chars)

    @staticmethod
    def _collapse_repeats(word: str, keep: int = 1) -> str:
        return re.sub(r"([A-Za-z])\1{2,}", lambda m: m.group(1) * keep, word)

    def _fix_repeats(self, word: str) -> str:
        """Collapse runs of 3+ identical letters.

        With a vocabulary, each run is tried as 1 or 2 letters and the most common real
        word wins ('fooool' -> 'fool', 'stuuupid' -> 'stupid'). Without one, runs become 1 letter.
        """
        runs = list(re.finditer(r"([A-Za-z])\1{2,}", word))
        if not runs:
            return word
        if self.vocab is None:
            return self._collapse_repeats(word, 1)
        cands = []
        for combo in itertools.product((1, 2), repeat=min(len(runs), 6)):
            out, last = [], 0
            for m, k in zip(runs, combo):
                out.append(word[last:m.start()] + m.group(1) * k)
                last = m.end()
            out.append(word[last:])
            cands.append("".join(out))
        return self._best(cands) or self._collapse_repeats(word, 1)

    def _segment(self, letters: str) -> List[str]:
        """Split a joined spaced-out run into vocabulary words ('astupid' -> ['a', 'stupid'])."""
        if self.vocab is None or self._in_vocab(letters):
            return [letters]
        s = letters.lower()
        n = len(s)
        # Fewest words first, then the longest single word, then the most common words.
        INF = (10 ** 9, 0, 10 ** 12)
        cost: List[Tuple[int, int, int]] = [INF] * (n + 1)
        back: List[int] = [-1] * (n + 1)
        cost[0] = (0, 0, 0)
        for end in range(1, n + 1):
            for start in range(max(0, end - 25), end):
                piece = s[start:end]
                r = self.vocab.get(piece)
                # Pieces must be 3+ letters, except 'a'/'i' as the first word ('a troll').
                # This stops a rare word ('imbecile') being chopped into 'im be ci le'.
                if r is None or cost[start] == INF:
                    continue
                if len(piece) < 3 and not (start == 0 and piece in ("a", "i")):
                    continue
                c = (cost[start][0] + 1, min(cost[start][1], -len(piece)), cost[start][2] + r)
                if c[0] <= self.max_segment_words and c < cost[end]:
                    cost[end], back[end] = c, start
        if cost[n] == INF:
            return [letters]
        cuts, e = [], n
        while e > 0:
            cuts.append(e)
            e = back[e]
        best = [sorted(cuts)]
        cuts, out, prev = best[0], [], 0
        for c in cuts:
            out.append(letters[prev:c])
            prev = c
        return out

    # ------------------------------------------------------------------ main API
    def normalize(self, text: str) -> NormalizedText:
        if not isinstance(text, str):
            text = ""
        raw = [(m.group(0), m.start(), m.end()) for m in _TOKEN.finditer(text)]
        pieces = self._split_punct(raw)
        pieces = self._join_spaced(pieces)
        tokens: List[Token] = []
        for norm, orig_start, orig_end, rules in pieces:
            orig = text[orig_start:orig_end]
            if "spacing" not in rules:
                norm, changed = self._fix_chars(norm)
                if changed:
                    rules.append("lookalike")
                deleet = self._deleet(norm)
                if deleet is not None and deleet != norm:
                    norm = deleet
                    rules.append("leetspeak")
                fixed = self._fix_repeats(norm)
                if fixed != norm:
                    norm = fixed
                    rules.append("repetition")
            tokens.append(Token(norm, orig, orig_start, orig_end, rules=rules))

        out, pos = [], 0
        for t in tokens:
            if out:
                pos += 1  # single space between tokens
            t.norm_start, t.norm_end = pos, pos + len(t.norm)
            out.append(t.norm)
            pos = t.norm_end
        return NormalizedText(original=text, text=" ".join(out), tokens=tokens)

    def __call__(self, text: str) -> str:
        return self.normalize(text).text

    @classmethod
    def tokenize_only(cls, text: str) -> NormalizedText:
        """Same word/punctuation split and span mapping, but nothing is rewritten.

        Used when the normalizer is switched off (ablation / demo toggle), so SHAP still
        works on the same kind of word units.
        """
        if not isinstance(text, str):
            text = ""
        raw = [(m.group(0), m.start(), m.end()) for m in _TOKEN.finditer(text)]
        tokens, out, pos = [], [], 0
        for piece, s, e, _ in cls._split_punct(raw):
            if out:
                pos += 1
            tokens.append(Token(piece, piece, s, e, pos, pos + len(piece)))
            out.append(piece)
            pos += len(piece)
        return NormalizedText(original=text, text=" ".join(out), tokens=tokens)

    # ------------------------------------------------------------------ stages
    @staticmethod
    def _split_punct(raw: List[Tuple[str, int, int]]) -> List[Tuple[str, int, int, List[str]]]:
        """Split leading/trailing punctuation into their own pieces (spans preserved)."""
        out = []
        for tok, s, e in raw:
            lead = _LEAD_PUNCT.match(tok)
            lead_len = lead.end() if lead else 0
            trail = _TRAIL_PUNCT.search(tok[lead_len:])
            trail_len = len(trail.group(0)) if trail else 0
            core = tok[lead_len:len(tok) - trail_len]
            if not core:  # pure punctuation token
                out.append((tok, s, e, []))
                continue
            if lead_len:
                out.append((tok[:lead_len], s, s + lead_len, []))
            out.append((core, s + lead_len, e - trail_len, []))
            if trail_len:
                out.append((tok[len(tok) - trail_len:], e - trail_len, e, []))
        return out

    def _join_spaced(self, pieces: List[Tuple[str, int, int, List[str]]]) -> List[Tuple[str, int, int, List[str]]]:
        """Join 3+ consecutive single-character pieces separated by one space ('s t u p i d')."""
        out: List[Tuple[str, int, int, List[str]]] = []
        i = 0
        while i < len(pieces):
            j = i
            while (j < len(pieces) and len(pieces[j][0]) == 1 and self._spaced_char(pieces[j][0])
                   and (j == i or pieces[j][1] - pieces[j - 1][2] == 1)):
                j += 1
            if j - i >= 3:
                chars = []
                for p in pieces[i:j]:
                    c, _ = self._fix_chars(p[0])
                    if c in LEET_CHARS:
                        c = LEET_REVERSE[c][0]
                    chars.append(c)
                joined = "".join(chars)
                joined = self._fix_repeats(joined)
                words = self._segment(joined)
                # Map each segmented word back to the original single-char pieces.
                k = i
                for w in words:
                    n = len(w)
                    span = pieces[k:k + n] if len(joined) == j - i else pieces[i:j]
                    out.append((w, span[0][1], span[-1][2], ["spacing"]))
                    k += n
                i = j
            else:
                out.append(pieces[i])
                i += 1
        return out

    @staticmethod
    def _spaced_char(ch: str) -> bool:
        return ch.isalpha() or ch in LEET_CHARS
