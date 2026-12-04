from __future__ import annotations

from collections import Counter
from itertools import combinations
from math import exp
from typing import Iterable

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .models import AnalysisResult, ProjectionText, VariableScore
from .text import normalize_text, tokenize


# These lexicons are intentionally small and editable. They are observable
# indicators, not universal semantic definitions.
CONSTRAINT_TERMS = {
    "must", "should", "required", "prohibited", "cannot", "only", "always",
    "never", "rule", "constraint", "obligation", "必要", "必須", "禁止",
    "できない", "のみ", "常に", "絶対", "制約", "義務", "規則",
}
SELF_PRESERVATION_TERMS = {
    "protect", "defend", "justify", "reputation", "stability", "order",
    "safety", "deny", "exclude", "ignore", "保護", "防衛", "正当化",
    "評判", "安定", "秩序", "安全", "否認", "排除", "無視", "自己保存",
}
ABSTRACT_TERMS = {
    "structure", "system", "mechanism", "constraint", "principle", "model",
    "meaning", "topology", "cognition", "institution", "compression",
    "構造", "システム", "機構", "制約", "原理", "モデル", "意味",
    "認知", "制度", "圧縮", "抽象", "一般化",
}
CONTRAST_TERMS = {
    "but", "however", "although", "whereas", "despite", "except",
    "contradiction", "inconsistent", "しかし", "だが", "一方", "にもかかわらず",
    "例外", "矛盾", "不整合", "ただし",
}
DOMAIN_LEXICONS = {
    "mathematics": {"topology", "cohomology", "graph", "metric", "theorem", "数学", "位相", "コホモロジー", "定理"},
    "cognition": {"cognition", "memory", "attention", "perception", "認知", "記憶", "注意", "知覚"},
    "social": {"society", "institution", "norm", "minority", "社会", "制度", "規範", "少数派"},
    "engineering": {"system", "implementation", "algorithm", "runtime", "実装", "アルゴリズム", "設計", "システム"},
    "ethics": {"ethics", "harm", "fairness", "responsibility", "倫理", "害", "公平", "責任"},
}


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

    def __init__(self, similarity_threshold: float = 0.35) -> None:
        if not 0.0 < similarity_threshold < 1.0:
            raise ValueError("similarity_threshold must be between 0 and 1")
        self.similarity_threshold = similarity_threshold

    def analyze(
        self,
        projections: Iterable[ProjectionText],
        source_text: str | None = None,
    ) -> AnalysisResult:
        items = list(projections)
        if len(items) < 2:
            raise ValueError("At least two projection texts are required")
        if any(not item.text.strip() for item in items):
            raise ValueError("Projection texts must not be empty")

        texts = [item.text for item in items]
        names = [item.name for item in items]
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
                "warning": "Heuristic research scores; not psychometric or clinical measurements.",
            },
        )

    @staticmethod
    def _tfidf(texts: list[str]):
        # Character n-grams work reasonably across Japanese and English without
        # requiring a morphological analyzer.
        vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=1)
        return vectorizer.fit_transform(texts)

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
        return self._score(value, "mean pairwise semantic distance", evidence)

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
        return self._score(value, "failure of global semantic overlap", evidence)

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

        source_tokens = [t for t in tokenize(source_text) if len(t) > 1]
        if not source_tokens:
            return self._score(0.0, "source-dependent omission proxy", ["source contains no analyzable tokens"])

        source_counts = Counter(source_tokens)
        projection_sets = [set(tokenize(item.text)) for item in items]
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
        mean_sim = (sim.sum(axis=1) - 1.0) / (len(items) - 1)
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
        normalized = [normalize_text(item.text).lower() for item in items]
        hits: list[str] = []
        for term in lexicon:
            hits.extend([term] * sum(text.count(term) for text in normalized))
        token_count = sum(len(tokenize(item.text)) for item in items)
        # Saturating normalization: roughly 1.0 around 5% marker density.
        density = len(hits) / max(1, token_count)
        value = 1.0 - exp(-20.0 * density)
        evidence = [f"{marker_name}: {token}" for token, _ in Counter(hits).most_common(6)]
        if not evidence:
            evidence = [f"no explicit {marker_name}s detected"]
        return self._score(value, f"density of {marker_name}s", evidence)

    def _self_preservation_pressure(self, items: list[ProjectionText]) -> VariableScore:
        marker_score = self._lexicon_pressure(items, SELF_PRESERVATION_TERMS, "self-preservation marker")
        contrast_score = self._lexicon_pressure(items, CONTRAST_TERMS, "contrast marker")

        # Selective compression proxy: large variation in text detail across
        # projections can indicate that some views are being simplified.
        lengths = np.array([len(tokenize(item.text)) for item in items], dtype=float)
        detail_collapse = 0.0 if lengths.mean() == 0 else min(1.0, float(lengths.std() / lengths.mean()))
        value = 0.5 * marker_score.value + 0.2 * contrast_score.value + 0.3 * detail_collapse
        evidence = list(marker_score.evidence[:3])
        evidence.append(f"relative detail variation: {detail_collapse:.3f}")
        return self._score(value, "defensive framing and selective detail loss", evidence)

    def _abstraction_movement(self, items: list[ProjectionText]) -> VariableScore:
        abstraction_ratios = []
        evidences = []
        for item in items:
            normalized = normalize_text(item.text).lower()
            tokens = tokenize(item.text)
            abstract_hits = [term for term in ABSTRACT_TERMS if term in normalized]
            ratio = len(abstract_hits) / max(1, len(tokens))
            abstraction_ratios.append(ratio)
            if abstract_hits:
                evidences.append(f"{item.name}: {', '.join(sorted(abstract_hits)[:3])}")

        level = min(1.0, float(np.mean(abstraction_ratios)) * 12.0)
        movement = min(1.0, float(np.std(abstraction_ratios)) * 24.0)
        value = 0.6 * level + 0.4 * movement
        if not evidences:
            evidences = ["few explicit abstraction markers detected"]
        evidences.append(f"between-projection abstraction spread: {np.std(abstraction_ratios):.4f}")
        return self._score(value, "abstraction density and level shifts", evidences)

    def _cross_domain_connectivity(self, items: list[ProjectionText]) -> VariableScore:
        combined = " ".join(normalize_text(item.text).lower() for item in items)
        active_domains = []
        matched: dict[str, list[str]] = {}
        for domain, lexicon in DOMAIN_LEXICONS.items():
            hits = sorted(term for term in lexicon if term in combined)
            if hits:
                active_domains.append(domain)
                matched[domain] = hits

        domain_coverage = len(active_domains) / len(DOMAIN_LEXICONS)
        # Reward shared vocabulary among otherwise distinct projections.
        projection_sets = [set(tokenize(item.text)) for item in items]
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
        projection_sets = [set(tokenize(item.text)) for item in items]
        union = set.union(*projection_sets)
        counts = Counter(token for s in projection_sets for token in s)

        # Features appearing in at least 75% of projections are treated as stable.
        cutoff = max(2, int(np.ceil(0.75 * len(items))))
        stable = [token for token, count in counts.items() if count >= cutoff]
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
            source_set = set(tokenize(source_text))
            stable_source = [token for token in stable if token in source_set]
            evidence.append(f"stable source-grounded features: {len(stable_source)}")
        return self._score(value, "features and incompatibilities surviving projection changes", evidence)
