# Residual Processing Variables

A heuristic research prototype for comparing multiple projection texts using nine residual-driven processing variables. Scores are operational proxies, not psychometric or clinical measurements.

## Variables

| Symbol | Variable |
|---|---|
| D | Difference intensity |
| G | Gluing failure |
| R | Residual / omission |
| S | Singularity |
| C | Constraint pressure |
| P | Self-preservation pressure |
| L | Abstraction-level movement |
| K | Cross-domain connectivity |
| T | Persistence across projections |

The analyzer uses character n-gram TF-IDF, cosine similarity, threshold graphs, token overlap and editable lexicons. The processing priority assigns 75% of its weight to D, G, R and S. At least two nonempty projections are required. R depends on an optional source text; without it R is returned as zero with an explanatory evidence message. These are text-based proxies, not proof of semantic or topological properties.

## Installation

Python 3.10 or newer.

```sh
python -m pip install -e ".[test]"
```

## Usage

```sh
rpv examples/input.json --output result.json
python -m pytest
```

Python API:

```python
from residual_processing_variables import ProcessingVariableAnalyzer, ProjectionText

result = ProcessingVariableAnalyzer().analyze([
    ProjectionText("a", "The system preserves exceptions."),
    ProjectionText("b", "The model detects contradictions."),
], source_text="Preserve exceptions and contradictions.")
print(result.to_dict())
```

## Restoration note

The six original Python files were restored from the supplied source export. Packaging, documentation, an example and CI were added. Japanese tokenization and marker matching were revised in v0.2.0 and v0.2.1; see [CHANGELOG.md](CHANGELOG.md). Licensed under the MIT License; see [LICENSE](LICENSE).

## Related repositories

- [Structural-Intervention-Engine](https://github.com/boijaaa/Structural-Intervention-Engine) (SIE): explores what to change next in a hand-built causal graph
