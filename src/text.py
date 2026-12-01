"""Tokenization shared by the retrievers, the answerer, and the metrics."""
import re

STOP = set("""a an the of in on at to for from by with and or but is are was were be been being
this that these those it its as into than then there their they them we our you your he she his her
what which who whom whose when where why how much many did do does done has have had having will would
can could should may might shall about over under between during after before since according per
also not no any all each both more most other some such only own same so very just than up down out
""".split())

_ORD = {"q1": "first", "q2": "second", "q3": "third", "q4": "fourth"}
_TOKEN = re.compile(r"\bq[1-4]\b|\d+(?:[.,]\d+)*|[a-z]+")
MONTHS = {"january", "february", "march", "april", "may", "june", "july", "august",
          "september", "october", "november", "december"}
ORDINAL_Q = {"first", "second", "third", "fourth"}


def raw_tokens(text):
    """Lowercased word and number tokens. '2025Q4' and 'Q4 2025' both yield 2025, fourth, quarter."""
    text = text.lower().replace("’", "'")
    text = re.sub(r"(\d{4})q([1-4])", r"\1 q\2", text)
    out = []
    for t in _TOKEN.findall(text):
        if t in _ORD:
            out.extend([_ORD[t], "quarter"])
            continue
        t = t.rstrip(".,")
        out.append(t)
    return out


def _stem(t):
    if t.isdigit() or len(t) <= 4 or not t.isalpha():
        return t
    for suf in ("ies", "es", "s"):
        if t.endswith(suf) and len(t) - len(suf) >= 4:
            return t[: -len(suf)] + ("y" if suf == "ies" else "")
    return t


def tokens(text):
    """Content tokens with a light plural stem, stopwords removed."""
    return [_stem(t) for t in raw_tokens(text) if t not in STOP]


def anchors(question):
    """Terms the cited passage must contain for an answer to be about the right thing:
    four digit years, month names, quarter ordinals, and capitalized names that are not generic."""
    generic = {"what", "which", "how", "who", "when", "where", "in", "on", "the", "a", "according",
               "fhfa", "fhfa's", "u.s", "u.s.", "cfpb", "cfpb's", "acs", "hpi", "u.s.", "us", "census", "by", "among",
               "is", "was", "did", "does", "from", "for", "of", "about", "at", "to", "under", "and"}
    toks = raw_tokens(question)
    out = set()
    for t in toks:
        if re.fullmatch(r"(19|20)\d{2}", t) or t in MONTHS:
            out.add(t)
    q = question.replace("’", "'")
    for i, w in enumerate(q.split()):
        w0 = re.sub(r"[^A-Za-z'.-]", "", w)
        if i == 0 or not w0 or not w0[0].isupper():
            continue
        for base in w0.lower().removesuffix("'s").strip(".'").split("-"):
            if base in generic or base in MONTHS or len(base) < 3:
                continue
            out.add(_stem(base))
    for o in ORDINAL_Q:
        if re.search(rf"\b{o} quarter\b", question.lower()) or (o in toks and "quarter" in toks):
            if o in toks:
                out.add(o)
    return out
