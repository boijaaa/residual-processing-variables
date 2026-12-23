from __future__ import annotations

import argparse
import json
import sys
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


def _unique_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    # json.loads silently keeps only the last duplicate, which would drop a section.
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Input JSON contains duplicate object keys")
    return result


def _load_projections(value: object) -> list[ProjectionText]:
    if not isinstance(value, list) or not all(
        isinstance(item, dict) and isinstance(item.get("name"), str) and isinstance(item.get("text"), str)
        for item in value
    ):
        raise ValueError("projections must be a list of objects with string name and text")
    return [ProjectionText(name=item["name"], text=item["text"]) for item in value]


def _render(result: dict, encoding: str) -> str:
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    try:
        rendered.encode(encoding)
    except UnicodeEncodeError:
        # Escaped JSON is equivalent and representable in every encoding.
        return json.dumps(result, indent=2)
    return rendered


def main() -> None:
    args = build_parser().parse_args()
    try:
        payload = json.loads(args.input.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_keys)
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
            result = analyzer.analyze(_load_projections(payload["projections"]), **kwargs)
        if args.output:
            args.output.write_text(_render(result.to_dict(), "utf-8") + "\n", encoding="utf-8")
        else:
            print(_render(result.to_dict(), sys.stdout.encoding or "utf-8"))
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise SystemExit(f"error: {exc}") from exc


if __name__ == "__main__":
    main()
