"""Whole-token matching, with explicit aliases and canonical concept counts."""
from __future__ import annotations

from collections import Counter
from typing import Iterable, Mapping, Sequence

from .text import HIRAGANA_RE, PARTICLES_JA, resolve_backend, token_sequences


def _matches(window: list[str], pattern: tuple[str, ...], allow_particle: bool) -> bool:
    if tuple(window) == pattern:
        return True
    # The fallback tokenizer keeps a kana run whole, so the particle in
    # "取り組みを" stays attached to the final kana of "取り組み".
    last = pattern[-1]
    if not allow_particle or len(window) != len(pattern) or not HIRAGANA_RE.fullmatch(last):
        return False
    if len(pattern) == 1 and len(last) < 2:
        return False
    return (tuple(window[:-1]) == pattern[:-1] and window[-1].startswith(last)
            and window[-1][len(last):] in PARTICLES_JA)


def lexicon_counts(text: str, terms: Iterable[str], *, aliases: Mapping[str, Sequence[str]] | None = None, backend: str = "auto") -> Counter:
    backend = resolve_backend(backend)
    allow_particle = backend == "fallback"
    sequences = token_sequences(text, backend=backend)
    counts: Counter = Counter()
    for term in sorted(set(terms)):
        variants = (term, *(aliases or {}).get(term, ()))
        patterns = set()
        for variant in variants:
            parts = token_sequences(variant, backend=backend)
            if len(parts) != 1:
                raise ValueError(f"Marker or alias must be a nonempty token sequence without internal punctuation: {variant!r}")
            patterns.add(tuple(parts[0]))
        patterns = sorted(patterns, key=lambda pattern: (-len(pattern), pattern))
        count = 0
        for seq in sequences:
            i = 0
            while i < len(seq):
                match = next((pat for pat in patterns if _matches(seq[i:i+len(pat)], pat, allow_particle)), None)
                if match:
                    count += 1
                    i += len(match)
                else:
                    i += 1
        if count:
            counts[term] = count
    return counts


def contains_term(text: str, term: str, *, backend: str = "auto") -> bool:
    return bool(lexicon_counts(text, [term], backend=backend))
