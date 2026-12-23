from __future__ import annotations

import re
import unicodedata
from collections import Counter
from functools import lru_cache
from importlib.util import find_spec

from .lexicons import ALL_MARKERS

# Unicode words, with Japanese script spans separated for morphological analysis.
# Keep apostrophes and hyphens internal, so fragments are not false tokens.
JP_CHARS = r"\u3400-\u9fff々〆ヶぁ-ゖァ-ヺー"
WORD_CHAR = rf"(?:(?![{JP_CHARS}])\w)"
TOKEN_RE = re.compile(rf"[{JP_CHARS}]+|{WORD_CHAR}+(?:[-'’\u2010\u2011]{WORD_CHAR}+)*")
JP_RE = re.compile(rf"^[{JP_CHARS}]+$")
# A long-vowel mark inside a hiragana word (らーめん) does not start a new run.
JP_RUN_RE = re.compile(r"[\u3400-\u9fff々〆]+|[ァ-ヺー]+|[ぁ-ゖ]+(?:ー+[ぁ-ゖ]+)*")
HIRAGANA_RE = re.compile(r"[ぁ-ゖー]+")
# Typographic variants of the same word must not look like different words.
WORD_PUNCTUATION = str.maketrans({"’": "'", "\u2010": "-", "\u2011": "-"})
SENTENCE_RE = re.compile(r"(?<=[。！？])|(?<=[.!?])\s+|\n+")
PROTECTED_JA = frozenset(t for t in ALL_MARKERS | {"たとえば"} if JP_RE.fullmatch(t))

STOPWORDS_EN = frozenset('''a an the and or of to in at on for from by as is are was were be been being
that this these those it its we our ours ourselves i me my mine you your yours they them their theirs
he she him her his who whom which what there here with have has had do does did will would could
can may might am i'm you're we're they're he's she's it's that's there's what's i've we've they've you've
it’s i’m you’re we’re they’re he’s she’s that’s there’s what’s i’ve we’ve they’ve you’ve'''.split())
STOPWORDS_JA = frozenset('''は が を に で と の へ や も か こと もの ため および する し いる
ある です ます た て だ から まで より について によって による として など
には では とは'''.split())
# Longer particles first, so that "では" is tried before "で".
PARTICLES_JA = ("には", "では", "とは", "から", "まで", "は", "が", "を", "に", "で", "と", "の", "も", "へ", "や")


def normalize_text(text: str) -> str:
    # NFC preserves distinctions such as mathematical superscripts. Normalize
    # only full/halfwidth forms separately (not the full NFKC equivalence class).
    text = re.sub(r"[\uff01-\uff60\uff61-\uff9f\u3000]+", lambda m: unicodedata.normalize("NFKC", m.group()), text)
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text).strip())


def resolve_backend(backend: str) -> str:
    if backend not in {"auto", "sudachi", "fallback"}:
        raise ValueError("japanese_backend must be auto, sudachi or fallback")
    if backend == "fallback":
        return backend
    available = find_spec("sudachipy") is not None and find_spec("sudachidict_core") is not None
    if backend == "sudachi" and not available:
        raise ValueError("Sudachi backend requires SudachiPy and SudachiDict-core")
    return "sudachi" if available else "fallback"


@lru_cache(maxsize=1)
def _sudachi():
    from sudachipy import dictionary, tokenizer
    core = dictionary.Dictionary(dict="core")
    # Dictionary.create() is deprecated in newer SudachiPy releases.
    engine = core.tokenizer() if hasattr(core, "tokenizer") else core.create()
    return engine, tokenizer.Tokenizer.SplitMode.C


def _merge_protected(parts: list[str]) -> list[str]:
    result = []
    i = 0
    max_len = max(map(len, PROTECTED_JA))
    while i < len(parts):
        joined = ""
        best = i + 1
        for j in range(i, len(parts)):
            joined += parts[j]
            if len(joined) > max_len:
                break
            if joined in PROTECTED_JA:
                best = j + 1
        result.append("".join(parts[i:best]))
        i = best
    return result


def _split_marker(part: str, *, leading: bool = False) -> list[str]:
    """Split particles off a kana run that is exactly [particle] marker [particle].

    Any other run is returned whole, so arbitrary interior kana is never cut.
    A run that starts the span (leading) keeps a particle joined to "だが":
    "からだが" and "はだが" are nouns (体, 肌) followed by "が", not a contrast.
    """
    if part in PROTECTED_JA or not HIRAGANA_RE.fullmatch(part):
        return [part]
    for before in ("", *PARTICLES_JA):
        for after in ("", *PARTICLES_JA):
            marker = part[len(before):len(part) - len(after)]
            if leading and before and marker == "だが":
                continue
            if marker in PROTECTED_JA and part == before + marker + after:
                return [unit for unit in (before, marker, after) if unit]
    return [part]


def _japanese_units(raw: str, backend: str) -> list[str]:
    if raw in PROTECTED_JA:
        return [raw]
    if backend == "sudachi":
        engine, mode = _sudachi()
        parts = [m.surface() for m in engine.tokenize(raw, mode)]
    else:
        # Conservative script-run fallback: never split arbitrary internal kana.
        # It cannot reliably identify words in continuous same-script spans.
        parts = [unit for i, part in enumerate(JP_RUN_RE.findall(raw))
                 for unit in _split_marker(part, leading=i == 0)]
    return _merge_protected(parts)


def token_sequences(text: str, *, backend: str = "auto") -> list[list[str]]:
    """Token sequences separated by punctuation, so phrases do not cross it."""
    backend = resolve_backend(backend)
    text = normalize_text(text).casefold()
    sequences: list[list[str]] = []
    current: list[str] = []
    end = 0
    for match in TOKEN_RE.finditer(text):
        if text[end:match.start()].strip() and current:
            sequences.append(current)
            current = []
        raw = match.group().translate(WORD_PUNCTUATION)
        current.extend(_japanese_units(raw, backend) if JP_RE.fullmatch(raw) else [raw])
        end = match.end()
    if current:
        sequences.append(current)
    return sequences


def tokenize(text: str, *, backend: str = "auto") -> list[str]:
    return [token for seq in token_sequences(text, backend=backend) for token in seq]


def content_tokens(text: str, *, backend: str = "auto") -> list[str]:
    return [t for t in tokenize(text, backend=backend) if t in ALL_MARKERS or (t not in STOPWORDS_EN and t not in STOPWORDS_JA)]


def sentences(text: str) -> list[str]:
    return [s.strip() for s in SENTENCE_RE.split(text) if s.strip()]


def lexical_diversity(text: str) -> float:
    tokens = tokenize(text)
    return len(set(tokens)) / len(tokens) if tokens else 0.0


def top_tokens(text: str, n: int = 8) -> list[str]:
    return [t for t, _ in Counter(tokenize(text)).most_common(n)]
