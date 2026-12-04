from residual_processing_variables import ProcessingVariableAnalyzer, ProjectionText


def sample_items():
    return [
        ProjectionText("a", "The system must preserve exceptions and unresolved contradictions."),
        ProjectionText("b", "A topology model detects global gluing failure across local descriptions."),
        ProjectionText("c", "The institution may ignore minority harm to protect stability and order."),
    ]


def test_all_scores_are_normalized():
    result = ProcessingVariableAnalyzer().analyze(
        sample_items(),
        source_text="Preserve exceptions, minority harm, and unresolved contradictions.",
    )
    assert len(result.scores) == 9
    for score in result.scores.values():
        assert 0.0 <= score.value <= 1.0


def test_pairwise_count():
    result = ProcessingVariableAnalyzer().analyze(sample_items())
    assert len(result.pairwise_similarity) == 3


def test_requires_two_projections():
    analyzer = ProcessingVariableAnalyzer()
    try:
        analyzer.analyze([ProjectionText("only", "one text")])
    except ValueError as exc:
        assert "At least two" in str(exc)
    else:
        raise AssertionError("ValueError was not raised")
