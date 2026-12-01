"""What one evaluation run would cost with a hosted LLM as the answerer. Nothing is called.

Counts the real prompts the HostedLLMAnswerer would send (system message, top 5 passages from the
main retriever, question) at about 4 characters per token, plus an assumed 80 output tokens.
Prices are list prices per million tokens, retrieved 2026-12-01 from the providers' pricing pages;
check them before relying on this.
Usage: python -m src.cost_estimate
"""
import json

from . import config as C
from .answer import HostedLLMAnswerer
from .ingest import read_jsonl
from .retrieve import BM25, passage_texts

PRICES = {  # model: (input $/M tokens, output $/M tokens, source)
    "OpenAI gpt-5-mini": (0.25, 2.00, "developers.openai.com/api/docs/pricing"),
    "OpenAI gpt-6-luna": (0.10, 0.50, "developers.openai.com/api/docs/pricing"),
    "OpenAI gpt-6.1-terra": (1.00, 5.00, "developers.openai.com/api/docs/pricing"),
    "Anthropic Claude Haiku 5.5": (0.10, 0.50, "platform.claude.com/docs/en/about-claude/pricing"),
    "Google Gemini 2.5 Flash-Lite": (0.10, 0.40, "ai.google.dev pricing, via search"),
}
OUTPUT_TOKENS = 80


def main():
    chunks = read_jsonl(C.PROCESSED / "chunks.jsonl")
    qs = read_jsonl(C.EVAL / "questions.jsonl")
    bm = BM25().fit(passage_texts(chunks, False))
    chars = []
    for q in qs:
        idx = [i for i, _ in bm.search(q["question"], C.TOP_K_CONTEXT)]
        ctx = "\n\n".join(f"[{chunks[i]['chunk_id']}] ({chunks[i]['title']}) {chunks[i]['text']}" for i in idx)
        chars.append(len(HostedLLMAnswerer.SYSTEM) + len(ctx) + len(q["question"]) + 40)
    in_tok = sum(chars) / 4
    out_tok = OUTPUT_TOKENS * len(qs)
    rows = []
    for m, (pi, po, src) in PRICES.items():
        run = in_tok / 1e6 * pi + out_tok / 1e6 * po
        rows.append(dict(model=m, input_per_m=pi, output_per_m=po, usd_per_eval_run=round(run, 4),
                         usd_per_1000_questions=round(run / len(qs) * 1000, 3), source=src))
    out = dict(questions=len(qs), avg_input_tokens=round(in_tok / len(qs)), output_tokens_assumed=OUTPUT_TOKENS,
               total_input_tokens=round(in_tok), rows=rows)
    (C.REPORTS / "llm_cost_estimate.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
