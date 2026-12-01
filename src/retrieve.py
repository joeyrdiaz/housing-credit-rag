"""Retrievers over passages. All run offline; the dense one needs a one time model download.

Every retriever has the same interface: fit(texts) then search(query, k) -> [(index, score), ...].
"""
import math
from collections import Counter

import numpy as np

from .text import tokens


class BM25:
    name = "bm25"

    def __init__(self, k1=1.5, b=0.75):
        self.k1, self.b = k1, b

    def fit(self, texts):
        self.docs = [Counter(tokens(t)) for t in texts]
        self.len = np.array([sum(d.values()) for d in self.docs], dtype=float)
        self.avg = self.len.mean() if len(self.len) else 0.0
        df = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.inv = {}
        for i, d in enumerate(self.docs):
            for t, c in d.items():
                self.inv.setdefault(t, []).append((i, c))
        return self

    def scores(self, query):
        s = np.zeros(len(self.docs))
        for t in set(tokens(query)):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, c in self.inv[t]:
                denom = c + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg)
                s[i] += idf * c * (self.k1 + 1) / denom
        return s

    def search(self, query, k=10):
        s = self.scores(query)
        idx = np.argsort(-s, kind="stable")[:k]
        return [(int(i), float(s[i])) for i in idx]


class TfIdf:
    name = "tfidf"

    def fit(self, texts):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(tokenizer=tokens, lowercase=False, token_pattern=None,
                                   ngram_range=(1, 2), sublinear_tf=True, min_df=1)
        self.m = self.vec.fit_transform(texts)
        return self

    def search(self, query, k=10):
        q = self.vec.transform([query])
        s = (self.m @ q.T).toarray().ravel()
        idx = np.argsort(-s, kind="stable")[:k]
        return [(int(i), float(s[i])) for i in idx]


class Dense:
    """Sentence embedding retriever. Default all-MiniLM-L6-v2 (Apache 2.0, about 90 MB, CPU friendly)."""
    name = "dense"

    def __init__(self, model="sentence-transformers/all-MiniLM-L6-v2", cache=None, batch_size=64):
        self.model_name, self.cache, self.batch_size = model, cache, batch_size

    def _model(self):
        if not hasattr(self, "_m"):
            from sentence_transformers import SentenceTransformer
            self._m = SentenceTransformer(self.model_name, device="cpu")
        return self._m

    def fit(self, texts):
        import hashlib
        key = hashlib.sha256(("\n".join(texts) + self.model_name).encode()).hexdigest()[:16]
        if self.cache is not None:
            self.cache = self.cache.with_name(f"{self.cache.stem}_{key}.npy")
            if self.cache.exists():
                self.emb = np.load(self.cache)
                return self
        self.emb = self._model().encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                        show_progress_bar=False).astype(np.float32)
        if self.cache is not None:
            self.cache.parent.mkdir(parents=True, exist_ok=True)
            np.save(self.cache, self.emb)
        return self

    def encode(self, texts):
        return self._model().encode(list(texts), normalize_embeddings=True, show_progress_bar=False, batch_size=self.batch_size)

    def search(self, query, k=10):
        q = self._model().encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
        s = self.emb @ q
        idx = np.argsort(-s, kind="stable")[:k]
        return [(int(i), float(s[i])) for i in idx]


class Hybrid:
    """Reciprocal rank fusion of several retrievers (Cormack et al. 2009), constant 60."""

    def __init__(self, parts, c=60, depth=50):
        self.parts, self.c, self.depth = parts, c, depth
        self.name = "hybrid_" + "+".join(p.name for p in parts)

    def fit(self, texts):
        for p in self.parts:
            p.fit(texts)
        return self

    def search(self, query, k=10):
        fused = Counter()
        for p in self.parts:
            for r, (i, _) in enumerate(p.search(query, self.depth)):
                fused[i] += 1.0 / (self.c + r + 1)
        return [(int(i), float(s)) for i, s in fused.most_common(k)]


def passage_texts(chunks, with_title=True):
    """Text that gets indexed. With a title header each passage carries its source and period,
    which matters when several reports share almost identical sentences."""
    if with_title:
        return [f"{c['title']}. {c['text']}" for c in chunks]
    return [c["text"] for c in chunks]
