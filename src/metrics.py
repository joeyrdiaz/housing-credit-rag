"""Evaluation metrics. Each function is small and tested on hand built cases."""
import re

from .text import tokens


def norm(s):
    s = (s or "").lower().replace("’", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", s).strip()


def is_correct(answer_text, aliases):
    a = norm(answer_text)
    return any(norm(x) in a for x in aliases)


def relevant_chunks(question, chunks, min_cover=0.6):
    """Indices of passages that contain the gold span. If the span straddles a passage boundary,
    fall back to passages of the gold document that hold at least `min_cover` of the span's tokens
    and the answer string."""
    if not question.get("answerable"):
        return set()
    span = norm(question["gold_span"])
    hits = {i for i, c in enumerate(chunks) if span in norm(c["text"])}
    if hits:
        return hits
    st = set(tokens(span))
    out = set()
    for i, c in enumerate(chunks):
        if c["doc_id"] != question["gold_doc"]:
            continue
        ct = set(tokens(c["text"]))
        if st and len(st & ct) / len(st) >= min_cover and is_correct(c["text"], question["answers"]):
            out.add(i)
    return out


def recall_at_k(ranked, relevant, k):
    return float(any(i in relevant for i in ranked[:k]))


def citation_precision(cited_idx, relevant):
    if not cited_idx:
        return None
    return sum(i in relevant for i in cited_idx) / len(cited_idx)


def faithful(answer_text, cited_texts):
    """True if every content token and every number in the answer appears in the cited passages."""
    if not cited_texts:
        return False
    a = set(tokens(answer_text))
    if not a:
        return True
    support = set()
    for t in cited_texts:
        support |= set(tokens(t))
    return a <= support


def summarize(rows):
    """rows: dicts with answerable, refused, correct, cite_prec, faithful. Returns the headline metrics."""
    ans = [r for r in rows if r["answerable"]]
    una = [r for r in rows if not r["answerable"]]
    answered = [r for r in rows if not r["refused"]]
    answered_ans = [r for r in ans if not r["refused"]]
    cps = [r["cite_prec"] for r in answered_ans if r["cite_prec"] is not None]
    out = dict(
        n=len(rows), n_answerable=len(ans), n_unanswerable=len(una),
        answer_accuracy=_mean([r["correct"] for r in ans]),
        accuracy_when_answered=_mean([r["correct"] for r in answered_ans]),
        citation_precision=_mean(cps),
        faithfulness=_mean([r["faithful"] for r in answered]),
        refusal_recall=_mean([r["refused"] for r in una]),
        false_refusal_rate=_mean([r["refused"] for r in ans]),
        refusal_precision=_mean([not r["answerable"] for r in rows if r["refused"]]),
        end_to_end_accuracy=_mean([(r["correct"] and not r["refused"]) if r["answerable"] else r["refused"] for r in rows]),
    )
    return out


def _mean(xs):
    xs = [float(x) for x in xs]
    return sum(xs) / len(xs) if xs else None
