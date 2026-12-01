"""Ask the assistant a question from the command line.

Usage: python -m src.ask "How many mortgage complaints did the CFPB receive in 2025?"
Uses the configuration and refusal threshold chosen on the dev split (reports/results.json).
Set LLM_PROVIDER in .env to swap the answerer (see .env.example); the default needs no key.
"""
import argparse
import json
import os
import sys

from . import config as C
from .answer import ExtractiveAnswerer, from_env
from .ingest import read_jsonl
from .pipeline import Assistant
from .retrieve import BM25, Dense, Hybrid, passage_texts


def load_env(path=C.ROOT / ".env"):
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def build_from_results(chunks):
    res_path = C.REPORTS / "results.json"
    cfg = json.loads(res_path.read_text())["main_config"] if res_path.exists() else \
        dict(retriever="bm25", title_header=False, gate="passage", scoring="lexical", tau=0.5)
    texts = passage_texts(chunks, cfg["title_header"])
    bm = BM25().fit(texts)
    dense = None
    if cfg["retriever"] == "hybrid" or cfg["scoring"] == "blend":
        try:
            dense = Dense(cache=C.PROCESSED / f"emb_minilm_{'title' if cfg['title_header'] else 'plain'}.npy").fit(texts)
        except ImportError:
            print("sentence-transformers not installed; falling back to lexical scoring", file=sys.stderr)
    retriever = Hybrid([bm, dense]) if (cfg["retriever"] == "hybrid" and dense) else bm
    if os.environ.get("LLM_PROVIDER", "").strip().lower() not in ("", "none", "extractive"):
        answerer = from_env(bm.idf, cfg["tau"])
    else:
        answerer = ExtractiveAnswerer(bm.idf, tau=cfg["tau"], use_anchor_gate=cfg["gate"] != "none",
                                      gate_scope=cfg["gate"] if cfg["gate"] != "none" else "local",
                                      encoder=dense.encode if (dense and cfg["scoring"] == "blend") else None)
    return Assistant(chunks, retriever, answerer, k=C.TOP_K_CONTEXT, with_title=cfg["title_header"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--chunks", default=str(C.PROCESSED / "chunks.jsonl"))
    a = ap.parse_args(argv)
    load_env()
    chunks = read_jsonl(a.chunks)
    bot = build_from_results(chunks)
    ans, _ = bot.ask(a.question)
    print(bot.format(ans))


if __name__ == "__main__":
    main()
