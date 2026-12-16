"""Five-type obfuscation generator (Phase 3, Task T06).

Disguises toxic-lexicon words inside a comment, following Kurita et al. (2019):

    leetspeak   idiot   -> id1ot      (letters -> digits/symbols)
    spacing     stupid  -> s t u p i d
    repetition  stupid  -> stuuuupid
    lookalike   idiot   -> іdіot      (Latin -> Cyrillic/Greek homoglyphs)
    typo        stupid  -> sutpid     (swap / delete / insert / keyboard neighbour)

Typos are the "unseen" attack: they are used for the obfuscated TEST set only,
never for the disguised TRAINING copies (see TRAIN_TYPES).

Every function takes a `random.Random` so results are reproducible with seed=42.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

PERTURBATION_TYPES: Tuple[str, ...] = ("leetspeak", "spacing", "repetition", "lookalike", "typo")
TRAIN_TYPES: Tuple[str, ...] = ("leetspeak", "spacing", "repetition", "lookalike")  # no typos
TEST_TYPES: Tuple[str, ...] = PERTURBATION_TYPES

# --------------------------------------------------------------------------- #
# Character tables (kept in sync with src/normalizer.py)
# --------------------------------------------------------------------------- #

# Letter -> leet substitutes. 'l' is left out on purpose: 1 already means 'i'.
LEET_MAP: Dict[str, Sequence[str]] = {
    "a": ("4", "@"),
    "e": ("3",),
    "i": ("1", "!"),
    "o": ("0",),
    "s": ("5", "$"),
    "t": ("7",),
    "g": ("9",),
    "b": ("8",),
}

# Latin letter -> visually identical Cyrillic / Greek letters.
HOMOGLYPH_MAP: Dict[str, Sequence[str]] = {
    "a": ("а",),            # Cyrillic а
    "c": ("с",),            # Cyrillic с
    "e": ("е",),            # Cyrillic е
    "i": ("і",),            # Cyrillic і
    "j": ("ј",),            # Cyrillic ј
    "o": ("о", "ο"),   # Cyrillic о, Greek ο
    "p": ("р",),            # Cyrillic р
    "s": ("ѕ",),            # Cyrillic ѕ
    "x": ("х",),            # Cyrillic х
    "y": ("у",),            # Cyrillic у
    "h": ("һ",),            # Cyrillic һ
    "k": ("κ",),            # Greek κ
    "n": ("ո",),            # Armenian ո
    "u": ("ս",),            # Armenian ս
    "d": ("ԁ",),            # Cyrillic ԁ
}

# QWERTY neighbours for keyboard-substitution typos.
_KEYBOARD_ROWS = ("qwertyuiop", "asdfghjkl", "zxcvbnm")
KEYBOARD_NEIGHBOURS: Dict[str, str] = {}
for r, row in enumerate(_KEYBOARD_ROWS):
    for c, ch in enumerate(row):
        near = []
        for dr in (-1, 0, 1):
            rr = r + dr
            if 0 <= rr < len(_KEYBOARD_ROWS):
                for dc in (-1, 0, 1):
                    cc = c + dc
                    if (dr, dc) != (0, 0) and 0 <= cc < len(_KEYBOARD_ROWS[rr]):
                        near.append(_KEYBOARD_ROWS[rr][cc])
        KEYBOARD_NEIGHBOURS[ch] = "".join(near)


# --------------------------------------------------------------------------- #
# Lexicon handling
# --------------------------------------------------------------------------- #

# Identity terms (Dixon et al., 2018) — never disguised, so the robustness test
# does not teach/measure "identity word = toxic".
IDENTITY_TERMS: Set[str] = {
    "gay", "gays", "lesbian", "lesbians", "homosexual", "homosexuals", "queer", "trans",
    "transgender", "bisexual", "black", "blacks", "white", "whites", "asian", "asians",
    "mexican", "mexicans", "indian", "indians", "african", "africans", "latino", "latinos",
    "hispanic", "hispanics", "arab", "arabs", "muslim", "muslims", "islam", "islamic",
    "christian", "christians", "jew", "jews", "jewish", "catholic", "catholics", "hindu",
    "hindus", "buddhist", "atheist", "atheists", "immigrant", "immigrants", "women", "woman",
    "men", "man", "female", "male", "girl", "girls", "boy", "boys", "chinese", "japanese",
    "canadian", "canadians", "american", "americans", "native", "natives",
}

# Function words and neutral topic words the TF-IDF model picked up only because
# they co-occur with insults. Disguising them is not "hiding a toxic word".
NON_TOXIC_TERMS: Set[str] = {
    "you", "your", "the", "this", "are", "his", "she", "just", "president", "trump",
    "complete", "utter", "throw", "lock", "brain", "mouth", "dog", "shut", "con", "ill",
    "bald", "drug", "cancer", "mental", "mentally", "kick", "hang", "sick", "nut", "nuts",
}


def load_lexicon(path: str | Path, exclude: Optional[Iterable[str]] = None) -> List[str]:
    """Load results/toxic_lexicon.json and drop identity + non-toxic terms.

    The file is {"count", "words", "weights"}; a plain list also works.
    Pass `exclude=set()` to keep every word.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    words = data["words"] if isinstance(data, dict) else list(data)
    drop = (IDENTITY_TERMS | NON_TOXIC_TERMS) if exclude is None else set(exclude)
    seen, kept = set(), []
    for w in words:
        w = w.strip().lower()
        if w and w not in drop and w not in seen and len(w) >= 3:
            seen.add(w)
            kept.append(w)
    return kept


def build_lexicon_regex(lexicon: Iterable[str]) -> re.Pattern:
    """Whole-word, case-insensitive matcher; longer words first ('idiots' before 'idiot')."""
    words = sorted({w.lower() for w in lexicon}, key=len, reverse=True)
    return re.compile(r"(?<![A-Za-z0-9])(" + "|".join(map(re.escape, words)) + r")(?![A-Za-z0-9])",
                      re.IGNORECASE)


# --------------------------------------------------------------------------- #
# Word-level perturbations
# --------------------------------------------------------------------------- #

def _keep_case(src: str, out: str) -> str:
    return out.upper() if src.isupper() and len(src) > 1 else out


def leetspeak(word: str, rng: random.Random, rate: float = 0.5) -> str:
    """Replace ~half (at least one) of the substitutable letters with digits/symbols."""
    idx = [i for i, ch in enumerate(word) if ch.lower() in LEET_MAP]
    if not idx:
        return word
    k = max(1, round(len(idx) * rate))
    chosen = set(rng.sample(idx, k))
    return "".join(rng.choice(LEET_MAP[ch.lower()]) if i in chosen else ch for i, ch in enumerate(word))


def spacing(word: str, rng: random.Random) -> str:
    """Put a single space between every letter: stupid -> s t u p i d."""
    return " ".join(word)


def repetition(word: str, rng: random.Random, min_total: int = 3, max_total: int = 6) -> str:
    """Stretch one letter (vowels preferred) to 3–6 copies: stupid -> stuuuupid."""
    letters = [i for i, ch in enumerate(word) if ch.isalpha()]
    if not letters:
        return word
    vowels = [i for i in letters if word[i].lower() in "aeiouy"]
    i = rng.choice(vowels or letters)
    return word[:i] + word[i] * rng.randint(min_total, max_total) + word[i + 1:]


def lookalike(word: str, rng: random.Random, rate: float = 0.5) -> str:
    """Swap ~half (at least one) of the letters for Cyrillic/Greek homoglyphs."""
    idx = [i for i, ch in enumerate(word) if ch.lower() in HOMOGLYPH_MAP]
    if not idx:
        return word
    k = max(1, round(len(idx) * rate))
    chosen = set(rng.sample(idx, k))
    out = []
    for i, ch in enumerate(word):
        if i in chosen:
            g = rng.choice(HOMOGLYPH_MAP[ch.lower()])
            out.append(g.upper() if ch.isupper() and g.upper() != g else g)
        else:
            out.append(ch)
    return "".join(out)


def typo(word: str, rng: random.Random) -> str:
    """One realistic typo: adjacent swap, deletion, insertion, or keyboard neighbour."""
    if len(word) < 3:
        return word
    for _ in range(10):  # retry until the word actually changes
        op = rng.choice(("swap", "delete", "insert", "neighbour"))
        i = rng.randrange(1, len(word) - 1) if op in ("swap", "delete") else rng.randrange(len(word))
        if op == "swap":
            out = word[:i] + word[i + 1] + word[i] + word[i + 2:]
        elif op == "delete":
            out = word[:i] + word[i + 1:]  # never deletes the first letter
        else:
            near = KEYBOARD_NEIGHBOURS.get(word[i].lower())
            if not near:
                continue
            c = rng.choice(near)
            c = c.upper() if word[i].isupper() else c
            out = word[:i] + c + word[i:] if op == "insert" else word[:i] + c + word[i + 1:]
        if out.lower() != word.lower():
            return out
    return word


PERTURB_FUNCS: Dict[str, Callable[[str, random.Random], str]] = {
    "leetspeak": leetspeak,
    "spacing": spacing,
    "repetition": repetition,
    "lookalike": lookalike,
    "typo": typo,
}


def perturb_word(word: str, ptype: str, rng: random.Random) -> str:
    if ptype not in PERTURB_FUNCS:
        raise ValueError(f"Unknown perturbation type {ptype!r}; choose from {PERTURBATION_TYPES}")
    return PERTURB_FUNCS[ptype](word, rng)


# --------------------------------------------------------------------------- #
# Comment-level obfuscation
# --------------------------------------------------------------------------- #

@dataclass
class ObfuscationResult:
    text: str                       # obfuscated comment
    ptype: str                      # perturbation type used ('none' if nothing changed)
    n_changed: int = 0              # number of lexicon words that were disguised
    changes: List[Tuple[str, str]] = field(default_factory=list)  # (original, disguised)


class Obfuscator:
    """Disguises every lexicon word in a comment with one perturbation type.

    >>> ob = Obfuscator(["idiot", "stupid"], seed=42)
    >>> ob.obfuscate("You stupid idiot", "spacing").text
    'You s t u p i d i d i o t'
    """

    def __init__(self, lexicon: Iterable[str], seed: int = 42):
        self.lexicon = sorted({w.lower() for w in lexicon})
        if not self.lexicon:
            raise ValueError("Lexicon is empty")
        self.pattern = build_lexicon_regex(self.lexicon)
        self.rng = random.Random(seed)

    def contains_lexicon_word(self, text: str) -> bool:
        return isinstance(text, str) and self.pattern.search(text) is not None

    def obfuscate(self, text: str, ptype: str) -> ObfuscationResult:
        if not isinstance(text, str) or not text:
            return ObfuscationResult(text if isinstance(text, str) else "", "none")
        changes: List[Tuple[str, str]] = []

        def _sub(m: re.Match) -> str:
            src = m.group(0)
            out = perturb_word(src, ptype, self.rng)
            if out != src:
                changes.append((src, out))
            return out

        new_text = self.pattern.sub(_sub, text)
        return ObfuscationResult(new_text, ptype if changes else "none", len(changes), changes)

    def obfuscate_random(self, text: str, types: Sequence[str] = TEST_TYPES) -> ObfuscationResult:
        """Pick one type at random; if it changes nothing (e.g. leetspeak on 'junk'), try another."""
        order = list(types)
        self.rng.shuffle(order)
        result = ObfuscationResult(text, "none")
        for ptype in order:
            result = self.obfuscate(text, ptype)
            if result.n_changed:
                return result
        return result


# --------------------------------------------------------------------------- #
# Dataset builders (Task T08)
# --------------------------------------------------------------------------- #

def make_obfuscated_test(test_df, obfuscator: Obfuscator, text_col: str = "clean_text",
                         types: Sequence[str] = TEST_TYPES):
    """Obfuscated copy of the full test split (same rows, same order, same labels).

    Each comment that contains a lexicon word gets ONE randomly chosen type out of all
    five (typos included). Comments with no lexicon word are copied unchanged.

    Added columns:
      clean_text_original  the clean comment before disguising
      perturbation         leetspeak / spacing / repetition / lookalike / typo / none
      n_changed            number of words disguised
      has_lexicon          True if the comment contains a lexicon word (robustness subset)
    `clean_text` holds the obfuscated text, so evaluation code can read it unchanged.
    """
    df = test_df.copy()
    originals = df[text_col].fillna("").tolist()
    new_text, ptypes, counts = [], [], []
    for t in originals:
        r = obfuscator.obfuscate_random(t, types) if obfuscator.contains_lexicon_word(t) else ObfuscationResult(t, "none")
        new_text.append(r.text)
        ptypes.append(r.ptype)
        counts.append(r.n_changed)
    df[f"{text_col}_original"] = originals
    df[text_col] = new_text
    df["perturbation"] = ptypes
    df["n_changed"] = counts
    df["has_lexicon"] = df["n_changed"] > 0
    return df


def make_disguised_train(train_df, obfuscator: Obfuscator, text_col: str = "clean_text",
                         types: Sequence[str] = TRAIN_TYPES, only_toxic: bool = True,
                         toxic_col: str = "toxicity", toxic_threshold: float = 0.5):
    """Extra disguised copies of training comments for Run B (labels copied unchanged).

    Default follows the blueprint: only toxic comments (toxicity >= 0.5) that contain a
    lexicon word, one copy each, with one random type from the 4 training types (no typos).
    Set only_toxic=False to also disguise non-toxic comments that contain lexicon words
    (stops the model learning "odd characters = toxic").
    """
    if "typo" in types:
        raise ValueError("Typos must stay unseen: do not use them for training copies")
    pool = train_df
    if only_toxic:
        pool = pool[pool[toxic_col] >= toxic_threshold]
    pool = pool[pool[text_col].fillna("").map(obfuscator.contains_lexicon_word)]
    df = pool.copy()
    results = [obfuscator.obfuscate_random(t, types) for t in df[text_col].tolist()]
    df[f"{text_col}_original"] = df[text_col]
    df[text_col] = [r.text for r in results]
    if "text" in df.columns:
        df["text"] = df[text_col]
    df["perturbation"] = [r.ptype for r in results]
    df["n_changed"] = [r.n_changed for r in results]
    df = df[df["n_changed"] > 0].reset_index(drop=True)
    return df
