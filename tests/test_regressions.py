"""Regression tests for the defects fixed in 0.2.1."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

import residual_processing_variables
from residual_processing_variables import ProcessingVariableAnalyzer, ProjectionText
from residual_processing_variables.lexicons import CONSTRAINT_TERMS, CONTRAST_TERMS
from residual_processing_variables.matching import lexicon_counts
from residual_processing_variables.text import content_tokens, resolve_backend, tokenize

BACKENDS = ["fallback", pytest.param("sudachi", marks=pytest.mark.skipif(
    resolve_backend("auto") != "sudachi", reason="optional Sudachi dictionary unavailable"))]


def analyzer(backend="fallback"):
    return ProcessingVariableAnalyzer(japanese_backend=backend)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("text, expected", [
    ("AIはできない", ["ai", "できない"]),
    ("AI はできない", ["ai", "できない"]),
    ("「AI」はできない", ["ai", "できない"]),
    ("実行ではできない", ["実行", "できない"]),
    ("安全には規則が必要", ["安全", "規則", "必要"]),
    ("規則のみを確認", ["規則", "のみ", "確認"]),
    ("らーめん", ["らーめん"]),
])
def test_particles_do_not_hide_markers(text, expected, backend):
    assert content_tokens(text, backend=backend) == expected


@pytest.mark.parametrize("text", ["からだが弱い", "はだが荒れる", "心は強い。からだが弱い"])
def test_body_and_skin_are_not_contrast_markers(text):
    assert not lexicon_counts(text, CONTRAST_TERMS, backend="fallback")


def test_real_contrast_marker_is_still_found():
    for text in ("だが弱い", "強い。だが、弱い"):
        assert lexicon_counts(text, CONTRAST_TERMS, backend="fallback") == {"だが": 1}


def test_unknown_kana_is_not_cut():
    assert tokenize("ものがたり", backend="fallback") == ["ものがたり"]
    assert tokenize("はしかしら", backend="fallback") == ["はしかしら"]


@pytest.mark.parametrize("backend", BACKENDS)
def test_constraint_after_latin_word_is_scored(backend):
    result = analyzer(backend).analyze([ProjectionText("a", "AIはできない"), ProjectionText("b", "AIは速い")])
    assert result.scores["C_constraint_pressure"].evidence == ["constraint marker: できない"]
    assert lexicon_counts("AIはできない", CONSTRAINT_TERMS, backend=backend) == {"できない": 1}


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("term, text", [
    ("取り組み", "新しい取り組みを始める"), ("思いやり", "思いやりが必要"), ("学び", "学びの場"),
])
def test_expected_term_ending_in_kana_before_particle(term, text, backend):
    result = analyzer(backend).analyze(
        [ProjectionText("a", text), ProjectionText("b", "別の話")], expected_terms=[term])
    assert result.metadata["reference_omission"]["score"] == 0


def test_kana_suffix_that_is_not_a_particle_does_not_match():
    assert not lexicon_counts("学びたい", ["学び"], backend="fallback")
    assert not lexicon_counts("かが", ["か"], backend="fallback")


@pytest.mark.parametrize("source, projection", [
    ("The model's limits don't change", "The model’s limits don’t change"),
    ("open-weight", "open\u2011weight"), ("open-weight", "open\u2010weight"),
])
def test_typographic_variants_are_not_omissions(source, projection):
    items = [ProjectionText("a", projection), ProjectionText("b", projection)]
    assert analyzer().analyze(items, source_text=source).scores["R_residual_omission"].value == 0


def test_abstraction_summary_survives_many_projections():
    items = [ProjectionText(str(i), "model system") for i in range(8)]
    evidence = analyzer().analyze(items).scores["L_abstraction_movement"].evidence
    assert len(evidence) == 6
    assert evidence[-1].startswith("between-projection abstraction spread")


def test_aliases_for_the_same_term_are_combined():
    items = [ProjectionText("a", "foo"), ProjectionText("b", "bar")]
    ref = analyzer().analyze(items, expected_terms=["AI"], reference_aliases={"AI": ["foo"], "ai": ["bar"]},
                             ).metadata["reference_omission"]
    assert ref["aliases"] == {"ai": ["bar", "foo"]}
    assert all(p["hits"] == {"ai": 1} for p in ref["per_projection"].values())


@pytest.mark.parametrize("source", [0, False, ["x"]])
def test_non_string_source_is_rejected(source):
    with pytest.raises(ValueError, match="source_text"):
        analyzer().analyze([ProjectionText("a", "x"), ProjectionText("b", "y")], source_text=source)


def test_versions_agree():
    result = analyzer().analyze([ProjectionText("a", "x"), ProjectionText("b", "y")])
    version = residual_processing_variables.__version__
    assert result.metadata["measurement_version"] == version
    pyproject = (Path(__file__).parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r'^version = "(.+)"$', pyproject, re.M).group(1) == version


def run_cli(tmp_path, raw, *args, **env):
    path = tmp_path / "input.json"
    path.write_bytes(raw)
    return subprocess.run(
        [sys.executable, "-m", "residual_processing_variables.cli", str(path),
         "--japanese-backend", "fallback", *args],
        capture_output=True, env={**os.environ, **env})


SECTIONS = {"sections": {"a": "安全", "b": "safety"}}


def test_cli_accepts_utf8_bom(tmp_path):
    proc = run_cli(tmp_path, b"\xef\xbb\xbf" + json.dumps(SECTIONS).encode())
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize("raw, message", [
    (b'{"sections": {"a": "x", "a": "y", "b": "z"}}', b"duplicate"),
    (b'{"projections": [{"text": "x"}, {"name": "b", "text": "y"}]}', b"string name and text"),
    (b'{"projections": null}', b"string name and text"),
    (json.dumps({**SECTIONS, "expected_terms": ["x"], "reference_aliases": ["x"]}).encode(), b"Aliases"),
])
def test_cli_reports_bad_input_without_traceback(tmp_path, raw, message):
    proc = run_cli(tmp_path, raw)
    assert proc.returncode == 1
    assert proc.stderr.startswith(b"error:") and message in proc.stderr


def test_cli_reports_unwritable_output(tmp_path):
    proc = run_cli(tmp_path, json.dumps(SECTIONS).encode(), "-o", str(tmp_path / "missing" / "out.json"))
    assert proc.returncode == 1 and proc.stderr.startswith(b"error:")


def test_cli_writes_output_file(tmp_path):
    out = tmp_path / "out.json"
    assert run_cli(tmp_path, json.dumps(SECTIONS).encode(), "-o", str(out)).returncode == 0
    text = out.read_text(encoding="utf-8")
    assert "安全" in text and json.loads(text)["metadata"]["analysis_mode"] == "section"


def test_cli_stdout_that_cannot_encode_japanese(tmp_path):
    proc = run_cli(tmp_path, json.dumps(SECTIONS).encode(), PYTHONIOENCODING="ascii")
    assert proc.returncode == 0, proc.stderr
    assert "安全" in json.dumps(json.loads(proc.stdout), ensure_ascii=False)
