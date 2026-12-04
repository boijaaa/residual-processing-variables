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
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        payload = json.loads(args.input.read_text(encoding="utf-8"))
        projections = [
            ProjectionText(name=str(item["name"]), text=str(item["text"]))
            for item in payload["projections"]
        ]
        analyzer = ProcessingVariableAnalyzer(similarity_threshold=args.threshold)
        result = analyzer.analyze(projections, source_text=payload.get("source_text"))
        rendered = json.dumps(result.to_dict(), ensure_ascii=False, indent=2)
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise SystemExit(f"error: {exc}") from exc

    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)


if __name__ == "__main__":
    main()
