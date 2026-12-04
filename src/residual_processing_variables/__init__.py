"""Residual Processing Variables.

A heuristic research prototype. Scores are operational proxies, not clinical or
psychometric measurements.
"""

from .analyzer import ProcessingVariableAnalyzer
from .models import AnalysisResult, ProjectionText

__all__ = ["ProcessingVariableAnalyzer", "AnalysisResult", "ProjectionText"]
__version__ = "0.2.0"
