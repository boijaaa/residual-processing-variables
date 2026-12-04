"""Whole-token matching, with explicit aliases and canonical concept counts."""
from __future__ import annotations

from collections import Counter
from typing import Iterable, Mapping, Sequence

from .text import token_sequences


def lexicon_counts(text: str, terms: Iterable[str], *, aliases: Mapping[str, Sequence[str]] | None = None, backend: str = "auto") -> Counter:
    sequences = token_sequences(text, backend=backend)
    counts: Counter = Counter()
    for term in sorted(set(terms)):
        variants = (term, *(aliases or {}).get(term, ()))
        patterns = set()
        for variant in variants:
            parts = token_sequences(variant, backend=backend)
            if len(parts) != 1:
                raise ValueError(f"Marker or alias must be a nonempty token sequence: {variant!r}")
            patterns.add(tuple(parts[0]))
        patterns = sorted(patterns, key=lambda pattern: (-len(pattern), pattern))
        count = 0
        for seq in sequences:
            i = 0
            while i < len(seq):
                match = next((pat for pat in patterns if tuple(seq[i:i+len(pat)]) == pat), None)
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
