"""Answerers. Each takes a question and retrieved passages and returns an Answer.

* ExtractiveAnswerer (default): picks the best supported sentence from the retrieved passages,
  cites the passage it came from, and refuses when the support is weak or when the question's
  anchors (years, months, quarters, names) are not in the passage. Free, offline, deterministic.
* LocalSeq2SeqAnswerer (optional): a small local instruction model (google/flan-t5-base, Apache 2.0)
  that writes a short answer from the top passages. Offline after a one time download.
* HostedLLMAnswerer (optional, off by default): any OpenAI compatible chat endpoint configured in
  .env. Never called unless LLM_PROVIDER is set. See .env.example.
"""
import json
import os
import re
import urllib.request
from dataclasses import dataclass, field

from .ingest import split_sentences
from .period import is_period_anchor, passage_period_terms
from .text import anchors, raw_tokens, tokens, _stem

REFUSAL_TEXT = "I can't answer that from the indexed sources."
_QUANT = re.compile(r"^(how (many|much)|what (share|percent|percentage|was|were|is|rate|ratio))", re.I)


@dataclass
class Answer:
    text: str
    citations: list = field(default_factory=list)
    refused: bool = False
    support: float = 0.0
    reason: str = ""


def _stemmed_set(text):
    return {_stem(t) for t in raw_tokens(text)}


def _window(sentence, q_toks, idf, max_words=60, width=40):
    words = sentence.split()
    if len(words) <= max_words:
        return sentence
    best, best_i = -1.0, 0
    for i in range(0, len(words) - width + 1, 5):
        seg = set(tokens(" ".join(words[i:i + width])))
        s = sum(idf.get(t, 1.0) for t in q_toks & seg)
        if s > best:
            best, best_i = s, i
    return " ".join(words[best_i:best_i + width])


def _prefixes(toks, n=5):
    return {t[:n] for t in toks if t.isalpha() and len(t) >= n}


def _is_table(sentence):
    toks = raw_tokens(sentence)
    if len(toks) < 25:
        return False
    return sum(t[0].isdigit() for t in toks) / len(toks) > 0.35


class ExtractiveAnswerer:
    """Support score of a sentence = IDF weighted share of question terms it covers (exact or
    sharing a five letter prefix, so 'metro' meets 'metropolitan'), optionally blended 50/50 with
    the cosine similarity from a sentence encoder. Table rows are down weighted, and quantity
    questions prefer sentences with a number."""
    name = "extractive"

    def __init__(self, idf, tau=0.5, use_anchor_gate=True, encoder=None, gate_scope="local"):
        """gate_scope 'local': anchors must appear in the sentence, the sentence before it, or the
        document title. 'passage': anywhere in the passage (looser)."""
        self.idf, self.tau, self.use_anchor_gate, self.encoder = idf, tau, use_anchor_gate, encoder
        self.gate_scope = gate_scope

    def score_candidates(self, question, passages):
        """All candidate sentences with their support score, best first. Used for threshold sweeps."""
        q_toks = set(tokens(question))
        denom = sum(self.idf.get(t, 1.0) for t in q_toks) or 1.0
        need = anchors(question) if self.use_anchor_gate else set()
        quant = bool(_QUANT.match(question.strip()))
        cands = []
        for rank, p in enumerate(passages):
            header = p.get("title", "")
            ptoks = _stemmed_set(header + " " + p["text"])
            htoks_raw = _stemmed_set(header)
            htoks = set(tokens(header))
            sents = split_sentences(p["text"])
            for j, s in enumerate(sents):
                if self.gate_scope == "local":
                    scope = s + " " + (sents[j - 1] if j else "")
                    names = htoks_raw | _stemmed_set(scope)
                else:
                    scope = p["text"]
                    names = ptoks
                periods = passage_period_terms(p, scope)
                missing = {a for a in need
                           if a not in (periods if is_period_anchor(a) else names)}
                stoks = set(tokens(s)) | htoks
                spre = _prefixes(stoks)
                hit = {t for t in q_toks if t in stoks or (t.isalpha() and len(t) >= 5 and t[:5] in spre)}
                cov = sum(self.idf.get(t, 1.0) for t in hit) / denom
                cands.append(dict(sentence=s, chunk_id=p["chunk_id"], lex=cov, missing=missing, rank=rank))
        if self.encoder is not None and cands:
            e = self.encoder([question] + [c["sentence"] for c in cands])
            cos = e[1:] @ e[0]
            for c, x in zip(cands, cos):
                c["cos"] = float(max(0.0, x))
        for c in cands:
            sup = 0.5 * c["lex"] + 0.5 * c["cos"] if "cos" in c else c["lex"]
            if quant and not re.search(r"\d", c["sentence"]):
                sup *= 0.6
            if _is_table(c["sentence"]):
                sup *= 0.5
            c["support"] = sup + 0.01 * (len(passages) - c["rank"]) / len(passages)
        cands.sort(key=lambda c: (len(c["missing"]) > 0, -c["support"]))
        return cands

    def decide(self, question, cands, tau=None):
        tau = self.tau if tau is None else tau
        if not cands:
            return Answer(REFUSAL_TEXT, refused=True, reason="no_passages")
        best = cands[0]
        if best["missing"]:
            return Answer(REFUSAL_TEXT, refused=True, support=best["support"], reason="anchor_missing:" + ",".join(sorted(best["missing"])))
        if best["support"] < tau:
            return Answer(REFUSAL_TEXT, refused=True, support=best["support"], reason="low_support")
        q_toks = set(tokens(question))
        return Answer(_window(best["sentence"], q_toks, self.idf), citations=[best["chunk_id"]], support=best["support"])

    def answer(self, question, passages, tau=None):
        return self.decide(question, self.score_candidates(question, passages), tau)


PROMPT = ("Answer the question using only the context. Give a short answer. "
          "If the context does not contain the answer, reply exactly: unanswerable.\n\n"
          "Context: {ctx}\n\nQuestion: {q}\nAnswer:")


class LocalSeq2SeqAnswerer:
    """Small local generator. It is not grounded by construction, which is the point of measuring it."""
    name = "flan_t5_base"

    def __init__(self, model="google/flan-t5-base", n_passages=3, max_input_tokens=512):
        self.model_name, self.n, self.max_in = model, n_passages, max_input_tokens

    def _load(self):
        if not hasattr(self, "_tok"):
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            self._tok = AutoTokenizer.from_pretrained(self.model_name)
            self._mdl = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
            self._mdl.eval()

    def answer(self, question, passages, tau=None):
        import torch
        self._load()
        use = passages[: self.n]
        ctx = " ".join(f"[{p['title']}] {p['text']}" for p in use)
        enc = self._tok(PROMPT.format(ctx=ctx, q=question), return_tensors="pt", truncation=True, max_length=self.max_in)
        with torch.no_grad():
            out = self._mdl.generate(**enc, max_new_tokens=32, do_sample=False, num_beams=1)
        text = self._tok.decode(out[0], skip_special_tokens=True).strip()
        if not text or "unanswerable" in text.lower():
            return Answer(REFUSAL_TEXT, refused=True, reason="model_refused")
        a_toks = set(tokens(text))
        # cite the passage that shares the most answer tokens
        best = max(use, key=lambda p: len(a_toks & set(tokens(p["text"]))))
        return Answer(text, citations=[best["chunk_id"]], support=1.0)


class HostedLLMAnswerer:
    """OpenAI compatible chat completions. Configure LLM_PROVIDER, LLM_MODEL, LLM_API_KEY, LLM_BASE_URL."""
    name = "hosted_llm"

    SYSTEM = ("You answer questions about housing and consumer credit using only the numbered passages. "
              "Return JSON: {\"answer\": str, \"citations\": [passage ids]}. If the passages do not "
              "support an answer, return {\"answer\": \"UNSUPPORTED\", \"citations\": []}.")

    def __init__(self, model=None, base_url=None, api_key=None, n_passages=5):
        self.model = model or os.environ.get("LLM_MODEL")
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key or os.environ.get("LLM_API_KEY")
        self.n = n_passages
        if not (self.model and self.api_key):
            raise RuntimeError("HostedLLMAnswerer needs LLM_MODEL and LLM_API_KEY; it is off by default")

    def answer(self, question, passages, tau=None):
        use = passages[: self.n]
        ctx = "\n\n".join(f"[{p['chunk_id']}] ({p['title']}) {p['text']}" for p in use)
        body = dict(model=self.model, temperature=0, response_format={"type": "json_object"},
                    messages=[{"role": "system", "content": self.SYSTEM},
                              {"role": "user", "content": f"Passages:\n{ctx}\n\nQuestion: {question}"}])
        req = urllib.request.Request(f"{self.base_url}/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            msg = json.loads(r.read())["choices"][0]["message"]["content"]
        try:
            out = json.loads(msg)
        except json.JSONDecodeError:
            return Answer(REFUSAL_TEXT, refused=True, reason="bad_json")
        if out.get("answer", "").strip().upper() == "UNSUPPORTED":
            return Answer(REFUSAL_TEXT, refused=True, reason="model_refused")
        ids = {p["chunk_id"] for p in use}
        return Answer(out.get("answer", ""), citations=[c for c in out.get("citations", []) if c in ids], support=1.0)


def from_env(idf, tau):
    """Pick the answerer from the environment. Default is the free extractive one."""
    provider = os.environ.get("LLM_PROVIDER", "").strip().lower()
    if provider in ("", "none", "extractive"):
        return ExtractiveAnswerer(idf, tau=tau)
    if provider == "local_t5":
        return LocalSeq2SeqAnswerer()
    return HostedLLMAnswerer()
