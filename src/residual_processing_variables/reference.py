"""Reference-conditioned lexical absence, separate from the original R score."""
from __future__ import annotations

from typing import Iterable, Mapping, Sequence

from .matching import lexicon_counts
from .models import ProjectionText
from .text import normalize_text


def reference_omission(source_text: str | None, items: list[ProjectionText], expected_terms: Iterable[str] | None, *, aliases: Mapping[str, Sequence[str]] | None = None, reference_id: str | None = None, backend: str = "auto") -> dict:
    if isinstance(expected_terms, str):
        raise ValueError("expected_terms must be a collection of strings, not a string")
    def key(term: str) -> str:
        if not isinstance(term, str) or not term.strip():
            raise ValueError("Expected terms and aliases must be nonempty strings")
        return normalize_text(term).casefold()
    terms = sorted({key(t) for t in expected_terms}) if expected_terms is not None else []
    if aliases is not None and not isinstance(aliases, Mapping):
        raise ValueError("Aliases must map an expected term to a sequence of strings")
    alias_map: dict[str, list[str]] = {}
    for term, variants in (aliases or {}).items():
        canonical = key(term)
        if canonical not in terms or isinstance(variants, str):
            raise ValueError("Aliases must map an expected term to a sequence of strings")
        # Keys such as "AI" and "ai" name the same term: combine their aliases.
        alias_map[canonical] = sorted({key(v) for v in variants} | set(alias_map.get(canonical, ())))
    output = {"evaluated": bool(terms), "score": None, "reference_id": reference_id,
              "expected_terms": terms, "aliases": alias_map,
              "absent_in_source": None, "absent_in_projections": None,
              "absent_in_both": None, "source_absence_rate": None, "per_projection": None,
              "interpretation": "Reference-conditioned lexical absence; not evidence of intentional exclusion."}
    if not terms:
        return output
    per_projection = {item.name: dict(lexicon_counts(item.text, terms, aliases=alias_map, backend=backend)) for item in items}
    present = set().union(*(set(hits) for hits in per_projection.values()))
    absent = sorted(set(terms) - present)
    source_absent = None if source_text is None else sorted(set(terms) - set(lexicon_counts(source_text, terms, aliases=alias_map, backend=backend)))
    output.update(score=len(absent)/len(terms), absent_in_projections=absent,
                  absent_in_source=source_absent, absent_in_both=None if source_absent is None else sorted(set(absent) & set(source_absent)),
                  source_absence_rate=None if source_absent is None else len(source_absent)/len(terms),
                  per_projection={name: {"hits": hits, "absent": sorted(set(terms)-set(hits))} for name, hits in per_projection.items()})
    return output
