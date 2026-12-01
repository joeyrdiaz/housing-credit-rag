from src.metrics import citation_precision, faithful, is_correct, recall_at_k, relevant_chunks, summarize


def test_is_correct_normalizes_case_and_quotes():
    assert is_correct("It rose 2.5 Percent.", ["2.5 percent"])
    assert is_correct("a week’s wages", ["a week's wages"])
    assert not is_correct("It rose 2.4 percent.", ["2.5 percent"])


def test_recall_at_k():
    assert recall_at_k([5, 3, 9], {9}, 3) == 1.0
    assert recall_at_k([5, 3, 9], {9}, 2) == 0.0


def test_citation_precision():
    assert citation_precision([1, 2], {2}) == 0.5
    assert citation_precision([], {2}) is None


def test_faithful_requires_every_token_in_cited_text():
    src = ["House prices rose 2.5 percent in 2026."]
    assert faithful("prices rose 2.5 percent", src)
    assert not faithful("prices rose 3.5 percent", src)
    assert not faithful("anything", [])


def test_relevant_chunks_exact_and_fallback():
    chunks = [dict(doc_id="d", text="Alpha beta gamma delta 12 units."), dict(doc_id="d", text="gamma delta 12 units epsilon zeta.")]
    q = dict(answerable=True, gold_doc="d", gold_span="beta gamma delta 12 units", answers=["12"])
    assert relevant_chunks(q, chunks) == {0}
    q2 = dict(answerable=True, gold_doc="d", gold_span="beta gamma delta 12 units epsilon zeta", answers=["12"])
    assert relevant_chunks(q2, chunks) == {0, 1}


def test_summarize_counts_refusals_and_end_to_end():
    rows = [
        dict(answerable=True, refused=False, correct=True, cite_prec=1.0, faithful=True),
        dict(answerable=True, refused=True, correct=False, cite_prec=None, faithful=None),
        dict(answerable=False, refused=True, correct=False, cite_prec=None, faithful=None),
        dict(answerable=False, refused=False, correct=False, cite_prec=None, faithful=True),
    ]
    s = summarize(rows)
    assert s["answer_accuracy"] == 0.5
    assert s["refusal_recall"] == 0.5
    assert s["false_refusal_rate"] == 0.5
    assert s["refusal_precision"] == 0.5
    assert s["end_to_end_accuracy"] == 0.5
    assert s["citation_precision"] == 1.0
