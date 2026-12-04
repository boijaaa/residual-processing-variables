from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ProjectionText:
    """One local description generated under a named projection condition."""

    name: str
    text: str


@dataclass(frozen=True)
class VariableScore:
    """A normalized score and the observable proxy used to compute it."""

    value: float
    label: str
    evidence: list[str]


@dataclass(frozen=True)
class AnalysisResult:
    """Complete output for the nine processing variables."""

    scores: dict[str, VariableScore]
    processing_priority: float
    pairwise_similarity: dict[str, float]
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
