"""The assistant: retrieve passages, answer with citations, or refuse."""
from .retrieve import BM25, passage_texts


class Assistant:
    def __init__(self, chunks, retriever, answerer, k=5, with_title=True):
        self.chunks, self.retriever, self.answerer, self.k = chunks, retriever, answerer, k
        self.with_title = with_title

    @classmethod
    def build(cls, chunks, retriever=None, answerer=None, tau=0.5, k=5, with_title=True):
        from .answer import ExtractiveAnswerer
        texts = passage_texts(chunks, with_title)
        bm = BM25().fit(texts)
        retriever = (retriever or bm)
        if retriever is not bm:
            retriever.fit(texts)
        answerer = answerer or ExtractiveAnswerer(bm.idf, tau=tau)
        return cls(chunks, retriever, answerer, k, with_title)

    def retrieve(self, question, k=None):
        return [i for i, _ in self.retriever.search(question, k or self.k)]

    def ask(self, question, tau=None):
        idx = self.retrieve(question)
        passages = [self.chunks[i] for i in idx]
        ans = self.answerer.answer(question, passages, tau=tau)
        return ans, idx

    def format(self, ans):
        if ans.refused:
            return f"{ans.text} ({ans.reason})"
        by_id = {c["chunk_id"]: c for c in self.chunks}
        cites = "; ".join(f"[{c}] {by_id[c]['title']}" + (f", p. {by_id[c]['page']}" if by_id[c].get("page") else "")
                          for c in ans.citations)
        return f"{ans.text}\n  Sources: {cites}"
