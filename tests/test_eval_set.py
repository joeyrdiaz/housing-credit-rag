"""Checks on the committed evaluation set. Runs offline; it does not need the corpus."""
import json

from src import config as C
from src.evaluate import split


def _load():
    return [json.loads(line) for line in open(C.EVAL / "questions.jsonl")]


def test_schema_and_unique_ids():
    qs = _load()
    assert len({q["qid"] for q in qs}) == len(qs)
    for q in qs:
        if q["answerable"]:
            assert q["gold_doc"] in {s["id"] for s in C.SOURCES}
            assert q["gold_span"] and q["answers"]
            assert any(a.lower() in q["gold_span"].lower() for a in q["answers"]), q["qid"]
        else:
            assert q["reason"] in {"wrong_period", "wrong_entity", "out_of_corpus", "near_miss"}
            assert not q["answers"]


def test_split_is_deterministic_disjoint_and_stratified():
    qs = _load()
    d1, t1 = split(qs)
    d2, t2 = split(qs)
    assert [q["qid"] for q in d1] == [q["qid"] for q in d2]
    assert not ({q["qid"] for q in d1} & {q["qid"] for q in t1})
    assert len(d1) + len(t1) == len(qs)
    share = sum(not q["answerable"] for q in t1) / len(t1)
    overall = sum(not q["answerable"] for q in qs) / len(qs)
    assert abs(share - overall) < 0.05
