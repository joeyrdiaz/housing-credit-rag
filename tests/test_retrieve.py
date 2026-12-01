import math

from src.retrieve import BM25, Hybrid, TfIdf, passage_texts


def test_bm25_ranks_the_matching_passage_first(chunks):
    texts = passage_texts(chunks, with_title=False)
    bm = BM25().fit(texts)
    top = bm.search("How many mortgage complaints were received in 2031?", 3)
    assert chunks[top[0][0]]["chunk_id"] == "syn_complaints_2031#0002"


def test_bm25_idf_is_higher_for_rare_terms():
    bm = BM25().fit(["alpha beta", "alpha gamma", "alpha delta"])
    assert bm.idf["beta"] > bm.idf["alpha"] > 0
    n, f = 3, 1
    assert math.isclose(bm.idf["beta"], math.log(1 + (n - f + 0.5) / (f + 0.5)))


def test_tfidf_returns_sorted_scores(chunks):
    r = TfIdf().fit(passage_texts(chunks, False))
    hits = r.search("average occupancy total portfolio", 4)
    scores = [s for _, s in hits]
    assert scores == sorted(scores, reverse=True)
    assert chunks[hits[0][0]]["chunk_id"] == "syn_reit_10k_2031#0001"


class _Stub:
    def __init__(self, name, order):
        self.name, self.order = name, order

    def fit(self, texts):
        return self

    def search(self, q, k):
        return [(i, 1.0) for i in self.order[:k]]


def test_hybrid_uses_reciprocal_rank_fusion():
    h = Hybrid([_Stub("a", [0, 1, 2]), _Stub("b", [1, 2, 0])], c=60)
    top = h.search("q", 3)
    assert top[0][0] == 1  # ranks 2 and 1 beat ranks 1 and 3
    assert math.isclose(top[0][1], 1 / 62 + 1 / 61)


def test_title_header_is_prefixed(chunks):
    t = passage_texts(chunks[:1], with_title=True)[0]
    assert t.startswith(chunks[0]["title"])
