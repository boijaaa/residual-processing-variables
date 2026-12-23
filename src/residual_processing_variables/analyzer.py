from __future__ import annotations

from collections import Counter
from itertools import combinations
from math import exp
from typing import Iterable, Mapping, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .models import AnalysisResult, ProjectionText, VariableScore
from .text import normalize_text, tokenize, content_tokens, resolve_backend
from .lexicons import (CONSTRAINT_TERMS, SELF_PRESERVATION_TERMS, ABSTRACT_TERMS,
                       CONTRAST_TERMS, DOMAIN_LEXICONS, TERM_ALIASES)
from .matching import lexicon_counts
from .reference import reference_omission




class ProcessingVariableAnalyzer:
    """Estimate nine residual-driven processing variables from text collections.

    All values are normalized to [0, 1]. They are heuristic operational proxies:

    D: difference intensity
    G: gluing failure
    R: residual / omission
    S: singularity
    C: constraint pressure
    P: self-preservation pressure
    L: abstraction-level movement
    K: cross-domain connectivity
    T: persistence across projections
    """

    def __init__(self, similarity_threshold: float = 0.35, *, japanese_backend: str = "auto") -> None:
        if not 0.0 < similarity_threshold < 1.0:
            raise ValueError("similarity_threshold must be between 0 and 1")
        self.similarity_threshold = similarity_threshold
        self.japanese_backend = resolve_backend(japanese_backend)

    def _tokens(self, text: str) -> list[str]:
        return tokenize(text, backend=self.japanese_backend)

    def _content(self, text: str) -> list[str]:
        return content_tokens(text, backend=self.japanese_backend)

    def _hits(self, text: str, lexicon: set[str]) -> Counter:
        return lexicon_counts(text, lexicon, aliases=TERM_ALIASES, backend=self.japanese_backend)

    def analyze(
        self,
        projections: Iterable[ProjectionText],
        source_text: str | None = None,
        *,
        expected_terms: Iterable[str] | None = None,
        reference_aliases: Mapping[str, Sequence[str]] | None = None,
        reference_id: str | None = None,
    ) -> AnalysisResult:
        if source_text is not None and not isinstance(source_text, str):
            raise ValueError("source_text must be a string or None")
        items = list(projections)
        if len(items) < 2:
            raise ValueError("At least two projection texts are required")
        if any(not isinstance(item.text, str) or not item.text.strip() for item in items):
            raise ValueError("Projection texts must not be empty")

        texts = [item.text for item in items]
        names = [item.name for item in items]
        if any(not isinstance(name, str) or not name.strip() or " <-> " in name for name in names):
            raise ValueError("Projection names must be nonempty and must not contain ' <-> '")
        if len(set(names)) != len(names):
            raise ValueError("Projection names must be unique")
        matrix = self._tfidf(texts)
        sim = cosine_similarity(matrix)
        pairwise = self._pairwise_similarity(names, sim)

        d = self._difference_intensity(sim, items)
        g = self._gluing_failure(sim, items)
        r = self._residual_omission(source_text, items)
        s = self._singularity(sim, items)
        c = self._lexicon_pressure(items, CONSTRAINT_TERMS, "constraint marker")
        p = self._self_preservation_pressure(items)
        l = self._abstraction_movement(items)
        k = self._cross_domain_connectivity(items)
        t = self._persistence(items, sim, source_text)

        scores = {
            "D_difference_intensity": d,
            "G_gluing_failure": g,
            "R_residual_omission": r,
            "S_singularity": s,
            "C_constraint_pressure": c,
            "P_self_preservation_pressure": p,
            "L_abstraction_movement": l,
            "K_cross_domain_connectivity": k,
            "T_persistence": t,
        }
        # Dominant variables follow the theoretical emphasis: difference,
        # gluing failure, omission, and singularity receive 75% of the weight.
        weights = {
            "D_difference_intensity": 0.20,
            "G_gluing_failure": 0.20,
            "R_residual_omission": 0.20,
            "S_singularity": 0.15,
            "C_constraint_pressure": 0.05,
            "P_self_preservation_pressure": 0.05,
            "L_abstraction_movement": 0.05,
            "K_cross_domain_connectivity": 0.05,
            "T_persistence": 0.05,
        }
        processing_priority = round(
            sum(weights[name] * score.value for name, score in scores.items()), 4
        )

        return AnalysisResult(
            scores=scores,
            processing_priority=processing_priority,
            pairwise_similarity=pairwise,
            metadata={
                "projection_count": len(items),
                "similarity_threshold": self.similarity_threshold,
                "source_provided": source_text is not None,
                "source_omission_evaluated": bool(source_text and self._content(source_text)),
                "analysis_mode": "projection",
                "japanese_backend": self.japanese_backend,
                "measurement_version": "0.2.2",
                "reference_omission": reference_omission(
                    source_text, items, expected_terms, aliases=reference_aliases,
                    reference_id=reference_id, backend=self.japanese_backend,
                ),
                "warning": "Heuristic research scores; not psychometric or clinical measurements.",
            },
        )

    def analyze_sections(
        self, sections: Mapping[str, str], *, source_text: str | None = None,
        expected_terms: Iterable[str] | None = None,
        reference_aliases: Mapping[str, Sequence[str]] | None = None,
        reference_id: str | None = None,
    ) -> AnalysisResult:
        """Compare named sections, not independent projections of the same event."""
        result = self.analyze(
            [ProjectionText(name, text) for name, text in sections.items()],
            source_text=source_text, expected_terms=expected_terms,
            reference_aliases=reference_aliases, reference_id=reference_id,
        )
        result.metadata["analysis_mode"] = "section"
        result.metadata["section_warning"] = (
            "Section comparisons measure textual distribution, not independent projection loss."
        )
        return result

    @staticmethod
    def _tfidf(texts: list[str]):
        # Character n-grams work reasonably across Japanese and English without
        # requiring a morphological analyzer.
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=1, lowercase=False)
        return vectorizer.fit_transform([normalize_text(text).casefold() for text in texts])

    @staticmethod
    def _pairwise_similarity(names: list[str], sim: np.ndarray) -> dict[str, float]:
        result: dict[str, float] = {}
        for i, j in combinations(range(len(names)), 2):
            result[f"{names[i]} <-> {names[j]}"] = round(float(sim[i, j]), 4)
        return result

    @staticmethod
    def _score(value: float, label: str, evidence: list[str]) -> VariableScore:
        return VariableScore(
            value=round(float(np.clip(value, 0.0, 1.0)), 4),
            label=label,
            evidence=evidence[:6],
        )

    def _difference_intensity(self, sim: np.ndarray, items: list[ProjectionText]) -> VariableScore:
        distances = [1.0 - sim[i, j] for i, j in combinations(range(len(items)), 2)]
        value = float(np.mean(distances))
        ordered = sorted(
            ((1.0 - sim[i, j], items[i].name, items[j].name) for i, j in combinations(range(len(items)), 2)),
            reverse=True,
        )
        evidence = [f"largest difference: {a} vs {b} ({dist:.3f})" for dist, a, b in ordered[:3]]
        return self._score(value, "mean pairwise character n-gram distance", evidence)

    def _gluing_failure(self, sim: np.ndarray, items: list[ProjectionText]) -> VariableScore:
        weak_edges = []
        for i, j in combinations(range(len(items)), 2):
            if sim[i, j] < self.similarity_threshold:
                weak_edges.append((float(sim[i, j]), items[i].name, items[j].name))
        total_edges = len(items) * (len(items) - 1) / 2
        weak_ratio = len(weak_edges) / total_edges

        # Penalize fragmentation in the threshold graph.
        components = self._components(sim >= self.similarity_threshold)
        fragmentation = (components - 1) / max(1, len(items) - 1)
        value = 0.65 * weak_ratio + 0.35 * fragmentation
        evidence = [f"weak overlap: {a} vs {b} (similarity={score:.3f})" for score, a, b in sorted(weak_edges)[:4]]
        evidence.append(f"threshold-graph components: {components}")
        return self._score(value, "failure of global character n-gram overlap", evidence)

    @staticmethod
    def _components(adjacency: np.ndarray) -> int:
        n = adjacency.shape[0]
        seen: set[int] = set()
        components = 0
        for start in range(n):
            if start in seen:
                continue
            components += 1
            stack = [start]
            while stack:
                node = stack.pop()
                if node in seen:
                    continue
                seen.add(node)
                neighbors = np.flatnonzero(adjacency[node]).tolist()
                stack.extend(neighbor for neighbor in neighbors if neighbor not in seen)
        return components

    def _residual_omission(self, source_text: str | None, items: list[ProjectionText]) -> VariableScore:
        if not source_text:
            return self._score(0.0, "source-dependent omission proxy", ["no source_text supplied"])

        source_tokens = self._content(source_text)
        if not source_tokens:
            return self._score(0.0, "source-dependent omission proxy", ["source contains no analyzable tokens"])

        source_counts = Counter(source_tokens)
        projection_sets = [set(self._content(item.text)) for item in items]
        omitted_everywhere = [token for token in source_counts if all(token not in s for s in projection_sets)]
        intermittent = [token for token in source_counts if 0 < sum(token in s for s in projection_sets) < len(items)]

        weighted_total = sum(source_counts.values())
        weighted_omitted = sum(source_counts[t] for t in omitted_everywhere)
        intermittent_weight = sum(source_counts[t] for t in intermittent)
        value = (weighted_omitted + 0.5 * intermittent_weight) / weighted_total
        evidence = [f"globally omitted: {token}" for token in omitted_everywhere[:4]]
        evidence += [f"projection-sensitive: {token}" for token in intermittent[:2]]
        return self._score(value, "source features lost across projections", evidence)

    def _singularity(self, sim: np.ndarray, items: list[ProjectionText]) -> VariableScore:
        mean_sim = (sim.sum(axis=1) - np.diag(sim)) / (len(items) - 1)
        anomaly = 1.0 - mean_sim
        index = int(np.argmax(anomaly))
        spread = float(np.std(anomaly))
        # A singular point is both isolated and clearly more isolated than peers.
        value = 0.75 * float(anomaly[index]) + 0.25 * min(1.0, spread * 3.0)
        evidence = [
            f"most isolated projection: {items[index].name}",
            f"mean distance from others: {anomaly[index]:.3f}",
            f"isolation spread: {spread:.3f}",
        ]
        return self._score(value, "outlier projection intensity", evidence)

    def _lexicon_pressure(
        self,
        items: list[ProjectionText],
        lexicon: set[str],
        marker_name: str,
    ) -> VariableScore:
        hits: Counter = Counter()
        for item in items:
            hits.update(self._hits(item.text, lexicon))
        token_count = sum(len(self._tokens(item.text)) for item in items)
        # At 5% marker density the score is approximately 0.632.
        density = sum(hits.values()) / max(1, token_count)
        value = 1.0 - exp(-20.0 * density)
        evidence = [f"{marker_name}: {token}" for token, _ in sorted(hits.items(), key=lambda pair: (-pair[1], pair[0]))[:6]]
        if not evidence:
            evidence = [f"no explicit {marker_name}s detected"]
        return self._score(value, f"density of {marker_name}s", evidence)

    def _self_preservation_pressure(self, items: list[ProjectionText]) -> VariableScore:
        marker_score = self._lexicon_pressure(items, SELF_PRESERVATION_TERMS, "self-preservation marker")
        contrast_score = self._lexicon_pressure(items, CONTRAST_TERMS, "contrast marker")

        # Selective compression proxy: large variation in text detail across
        # projections can indicate that some views are being simplified.
        lengths = np.array([len(self._tokens(item.text)) for item in items], dtype=float)
        detail_collapse = 0.0 if lengths.mean() == 0 else min(1.0, float(lengths.std() / lengths.mean()))
        value = 0.5 * marker_score.value + 0.2 * contrast_score.value + 0.3 * detail_collapse
        evidence = list(marker_score.evidence[:3])
        evidence.append(f"relative detail variation: {detail_collapse:.3f}")
        return self._score(value, "defensive framing and selective detail loss", evidence)

    def _abstraction_movement(self, items: list[ProjectionText]) -> VariableScore:
        abstraction_ratios = []
        evidences = []
        for item in items:
            tokens = self._tokens(item.text)
            abstract_hits = sorted(self._hits(item.text, ABSTRACT_TERMS))
            ratio = len(abstract_hits) / max(1, len(tokens))
            abstraction_ratios.append(ratio)
            if abstract_hits:
                evidences.append(f"{item.name}: {', '.join(sorted(abstract_hits)[:3])}")

        level = min(1.0, float(np.mean(abstraction_ratios)) * 12.0)
        movement = min(1.0, float(np.std(abstraction_ratios)) * 24.0)
        value = 0.6 * level + 0.4 * movement
        if not evidences:
            evidences = ["few explicit abstraction markers detected"]
        # Evidence is capped at six entries; keep room for the summary line.
        evidences = evidences[:5]
        evidences.append(f"between-projection abstraction spread: {np.std(abstraction_ratios):.4f}")
        return self._score(value, "abstraction density and level shifts", evidences)

    def _cross_domain_connectivity(self, items: list[ProjectionText]) -> VariableScore:
        active_domains = []
        matched: dict[str, list[str]] = {}
        for domain, lexicon in DOMAIN_LEXICONS.items():
            hits = sorted({term for item in items for term in self._hits(item.text, lexicon)})
            if hits:
                active_domains.append(domain)
                matched[domain] = hits

        domain_coverage = len(active_domains) / len(DOMAIN_LEXICONS)
        # Reward shared vocabulary among otherwise distinct projections.
        projection_sets = [set(self._content(item.text)) for item in items]
        shared = set.intersection(*projection_sets) if projection_sets else set()
        union = set.union(*projection_sets) if projection_sets else set()
        shared_ratio = len(shared) / max(1, len(union))
        value = 0.75 * domain_coverage + 0.25 * min(1.0, shared_ratio * 5.0)
        evidence = [f"{domain}: {', '.join(tokens[:3])}" for domain, tokens in matched.items()]
        evidence.append(f"active domains: {len(active_domains)}/{len(DOMAIN_LEXICONS)}")
        return self._score(value, "cross-domain structural linkage", evidence)

    def _persistence(
        self,
        items: list[ProjectionText],
        sim: np.ndarray,
        source_text: str | None,
    ) -> VariableScore:
        projection_sets = [set(self._content(item.text)) for item in items]
        union = set.union(*projection_sets)
        counts = Counter(token for s in projection_sets for token in s)

        # Features appearing in at least 75% of projections are treated as stable.
        cutoff = max(2, int(np.ceil(0.75 * len(items))))
        stable = sorted(token for token, count in counts.items() if count >= cutoff)
        stable_ratio = len(stable) / max(1, len(union))

        # Persistent incompatibility: each projection remains locally connected
        # to something, but low-similarity pairs survive globally.
        low_pair_ratio = np.mean([
            float(sim[i, j] < self.similarity_threshold)
            for i, j in combinations(range(len(items)), 2)
        ])
        value = 0.55 * min(1.0, stable_ratio * 5.0) + 0.45 * float(low_pair_ratio)

        evidence = [f"stable feature: {token}" for token in stable[:4]]
        evidence.append(f"persistent low-overlap pair ratio: {low_pair_ratio:.3f}")
        if source_text:
            source_set = set(self._content(source_text))
            stable_source = [token for token in stable if token in source_set]
            evidence.append(f"stable source-grounded features: {len(stable_source)}")
        return self._score(value, "features and incompatibilities surviving projection changes", evidence)
