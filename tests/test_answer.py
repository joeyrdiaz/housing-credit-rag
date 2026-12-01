import pytest

from src.answer import REFUSAL_TEXT, ExtractiveAnswerer, HostedLLMAnswerer, from_env
from src.retrieve import BM25, passage_texts


@pytest.fixture
def setup(chunks):
    bm = BM25().fit(passage_texts(chunks, False))
    return bm, chunks


def _ask(bm, chunks, q, **kw):
    idx = [i for i, _ in bm.search(q, 5)]
    return ExtractiveAnswerer(bm.idf, **kw).answer(q, [chunks[i] for i in idx])


def test_answers_with_the_supporting_sentence_and_cites_it(setup):
    bm, ch = setup
    a = _ask(bm, ch, "How many complaints did the bureau receive in 2031?", tau=0.3)
    assert not a.refused
    assert "812,300" in a.text
    assert a.citations == ["syn_complaints_2031#0000"]


def test_refuses_when_the_period_is_not_in_the_passage(setup):
    bm, ch = setup
    a = _ask(bm, ch, "How many complaints did the bureau receive in 2029?", tau=0.0)
    assert a.refused and a.text == REFUSAL_TEXT and a.reason.startswith("anchor_missing")


def test_without_gate_the_same_question_gets_a_wrong_answer(setup):
    bm, ch = setup
    a = _ask(bm, ch, "How many complaints did the bureau receive in 2029?", tau=0.0, use_anchor_gate=False)
    assert not a.refused


def test_refuses_below_threshold(setup):
    bm, ch = setup
    a = _ask(bm, ch, "What is the average credit score of residents?", tau=0.9)
    assert a.refused and a.reason == "low_support"


def test_encoder_blend_is_used_when_given(setup):
    import numpy as np
    bm, ch = setup

    def enc(texts):  # a fake encoder that likes sentences with 'Vermont'
        v = np.array([[1.0, 0.0] if ("Vermont" in t or "Which state" in t) else [0.0, 1.0] for t in texts])
        return v
    q = "Which state had the highest annual appreciation in the 2031 Q1 report?"
    idx = [i for i, _ in bm.search(q, 5)]
    a = ExtractiveAnswerer(bm.idf, tau=0.2, encoder=enc).answer(q, [ch[i] for i in idx])
    assert "Vermont" in a.text


def test_hosted_llm_is_off_without_keys(monkeypatch, setup):
    bm, _ = setup
    for k in ("LLM_PROVIDER", "LLM_MODEL", "LLM_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    assert isinstance(from_env(bm.idf, 0.5), ExtractiveAnswerer)
    with pytest.raises(RuntimeError):
        HostedLLMAnswerer()
