from __future__ import annotations

import argparse
import json
from pathlib import Path

from .analyzer import ProcessingVariableAnalyzer
from .models import ProjectionText


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rpv",
        description="Score residual-driven processing variables from multiple projection texts.",
    )
    parser.add_argument("input", type=Path, help="JSON input file")
    parser.add_argument("--output", "-o", type=Path, help="Write JSON result to this file")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.35,
        help="Similarity threshold used by the gluing graph (default: 0.35)",
    )
    parser.add_argument("--japanese-backend", choices=("auto", "sudachi", "fallback"), default="auto")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        payload = json.loads(args.input.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("Input must be a JSON object")
        if ("sections" in payload) == ("projections" in payload):
            raise ValueError("Supply exactly one of sections or projections")
        analyzer = ProcessingVariableAnalyzer(similarity_threshold=args.threshold, japanese_backend=args.japanese_backend)
        kwargs = dict(source_text=payload.get("source_text"), expected_terms=payload.get("expected_terms"),
                      reference_aliases=payload.get("reference_aliases"), reference_id=payload.get("reference_id"))
        if "sections" in payload:
            sections = payload["sections"]
            if not isinstance(sections, dict) or not all(isinstance(v, str) for v in sections.values()):
                raise ValueError("sections must be an object mapping names to strings")
            result = analyzer.analyze_sections(sections, **kwargs)
        else:
            projections = [ProjectionText(name=item["name"], text=item["text"]) for item in payload["projections"]]
            result = analyzer.analyze(projections, **kwargs)
        rendered = json.dumps(result.to_dict(), ensure_ascii=False, indent=2)
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise SystemExit(f"error: {exc}") from exc

    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)


if __name__ == "__main__":
    main()
