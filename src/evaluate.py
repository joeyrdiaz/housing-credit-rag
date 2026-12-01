"""Run the full evaluation and write reports/.

Usage: python -m src.evaluate [--no-dense] [--t5] [--chunks PATH] [--questions PATH] [--out DIR]

1. Split the hand written questions into dev (tuning) and test (held out), stratified, seed 42.
2. Retrieval: recall@k for BM25, TF-IDF, dense, and hybrid, with and without title headers.
3. Pick the retriever with the best dev recall@5, tune the refusal threshold on dev, report on test.
4. Ablations on test: no anchor gate, no title headers, and optionally a small local generator.
5. Error analysis of every test failure.
"""
import argparse
import json
import random
from collections import Counter, defaultdict

import numpy as np

from . import config as C
from .answer import ExtractiveAnswerer
from .ingest import read_jsonl
from .metrics import citation_precision, faithful, is_correct, recall_at_k, relevant_chunks, summarize
from .retrieve import BM25, Dense, Hybrid, TfIdf, passage_texts

TAUS = [round(x, 2) for x in np.arange(0.0, 1.01, 0.02)]


def split(questions, frac=C.DEV_FRACTION, seed=C.SEED):
    rng = random.Random(seed)
    groups = defaultdict(list)
    for q in questions:
        key = (q["answerable"], (q["gold_doc"] or "").split("_")[0] if q["answerable"] else q["reason"])
        groups[key].append(q)
    dev, test = [], []
    for key in sorted(groups, key=str):
        g = sorted(groups[key], key=lambda q: q["qid"])
        rng.shuffle(g)
        n_dev = int(round(len(g) * frac))
        dev += g[:n_dev]
        test += g[n_dev:]
    return sorted(dev, key=lambda q: q["qid"]), sorted(test, key=lambda q: q["qid"])


def build_retrievers(chunks, with_title, dense=True, cache_dir=None):
    texts = passage_texts(chunks, with_title)
    bm = BM25().fit(texts)
    rs = {"bm25": bm, "tfidf": TfIdf().fit(texts)}
    if dense:
        try:
            cache = (cache_dir / f"emb_minilm_{'title' if with_title else 'plain'}.npy") if cache_dir else None
            d = Dense(cache=cache).fit(texts)
            rs["dense"] = d
            h = Hybrid([bm, d])
            rs["hybrid"] = h  # parts already fitted
        except ImportError:
            print("sentence-transformers not installed; skipping dense retrieval")
    return rs, bm


def retrieval_table(retrievers, questions, chunks, rel):
    out = {}
    for name, r in retrievers.items():
        rec = {k: [] for k in C.KS}
        ranks = {}
        for q in questions:
            if not q["answerable"]:
                continue
            ranked = [i for i, _ in r.search(q["question"], max(C.KS))]
            ranks[q["qid"]] = ranked
            for k in C.KS:
                rec[k].append(recall_at_k(ranked, rel[q["qid"]], k))
        out[name] = {f"recall@{k}": float(np.mean(v)) for k, v in rec.items()}
        out[name]["_ranks"] = ranks
    return out


def run_answers(questions, chunks, retriever, answerer, rel, k=C.TOP_K_CONTEXT):
    """Score candidates once per question so that the refusal threshold can be swept cheaply."""
    by_id = {c["chunk_id"]: i for i, c in enumerate(chunks)}
    cache = []
    for q in questions:
        idx = [i for i, _ in retriever.search(q["question"], k)]
        passages = [chunks[i] for i in idx]
        cands = answerer.score_candidates(q["question"], passages) if hasattr(answerer, "score_candidates") else None
        cache.append((q, idx, passages, cands))

    def at(tau):
        rows = []
        for q, idx, passages, cands in cache:
            ans = answerer.decide(q["question"], cands, tau) if cands is not None else answerer.answer(q["question"], passages)
            cited = [by_id[c] for c in ans.citations if c in by_id]
            relv = rel.get(q["qid"], set())
            rows.append(dict(
                qid=q["qid"], question=q["question"], answerable=q["answerable"], reason_gold=q["reason"],
                gold_doc=q["gold_doc"], refused=ans.refused, refusal_reason=ans.reason, support=round(ans.support, 4),
                answer=ans.text, cited=";".join(ans.citations),
                correct=bool(q["answerable"] and not ans.refused and is_correct(ans.text, q["answers"])),
                cite_prec=citation_precision(cited, relv) if (q["answerable"] and not ans.refused) else None,
                faithful=faithful(ans.text, [chunks[i]["text"] for i in cited]) if not ans.refused else None,
                gold_in_top5=any(i in relv for i in idx[:5]) if q["answerable"] else None,
                gold_rank=next((r + 1 for r, i in enumerate(idx) if i in relv), None) if q["answerable"] else None,
            ))
        return rows
    return at


def tune_tau(at, objective="end_to_end_accuracy"):
    best = None
    sweep = []
    for t in TAUS:
        s = summarize(at(t))
        sweep.append(dict(tau=t, **s))
        if best is None or s[objective] > best[1] + 1e-12:
            best = (t, s[objective])
    return best[0], sweep


def _memo_encoder(dense):
    memo = {}

    def enc(texts):
        todo = [t for t in dict.fromkeys(texts) if t not in memo]
        if todo:
            for t, e in zip(todo, dense.encode(todo)):
                memo[t] = e
        return np.stack([memo[t] for t in texts])
    return enc


def bootstrap_ci(rows, n_boot=2000, seed=C.SEED):
    """Percentile bootstrap over questions, resampling answerable and unanswerable separately."""
    rng = np.random.default_rng(seed)
    ans = [r for r in rows if r["answerable"]]
    una = [r for r in rows if not r["answerable"]]
    keys = ["answer_accuracy", "citation_precision", "refusal_recall", "false_refusal_rate", "end_to_end_accuracy"]
    draws = {k: [] for k in keys}
    for _ in range(n_boot):
        sample = [ans[i] for i in rng.integers(0, len(ans), len(ans))] + [una[i] for i in rng.integers(0, len(una), len(una))]
        s = summarize(sample)
        for k in keys:
            if s[k] is not None:
                draws[k].append(s[k])
    return {k: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)] for k, v in draws.items()}


def classify_error(r):
    if r["answerable"]:
        if r["correct"]:
            return None
        if r["refused"]:
            return "false_refusal_gold_retrieved" if r["gold_in_top5"] else "false_refusal_retrieval_miss"
        if not r["gold_in_top5"]:
            return "wrong_answer_retrieval_miss"
        return "wrong_answer_gold_retrieved"
    return None if r["refused"] else f"answered_unanswerable_{r['reason_gold']}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-dense", action="store_true")
    ap.add_argument("--t5", action="store_true", help="also evaluate the local flan-t5-base generator")
    ap.add_argument("--chunks", default=str(C.PROCESSED / "chunks.jsonl"))
    ap.add_argument("--questions", default=str(C.EVAL / "questions.jsonl"))
    ap.add_argument("--out", default=str(C.REPORTS))
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args(argv)
    from pathlib import Path
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    chunks = read_jsonl(a.chunks)
    questions = read_jsonl(a.questions)
    dev, test = split(questions)
    rel = {q["qid"]: relevant_chunks(q, chunks) for q in questions}
    n_fallback = sum(1 for q in questions if q["answerable"] and not any(
        q["gold_span"].lower() in c["text"].lower() for c in chunks))
    missing_rel = [q["qid"] for q in questions if q["answerable"] and not rel[q["qid"]]]
    if missing_rel:
        raise SystemExit(f"no relevant passage found for {missing_rel}")

    cache_dir = Path(a.chunks).parent
    results = dict(corpus=dict(n_passages=len(chunks), n_docs=len({c["doc_id"] for c in chunks}),
                               passages_per_doc=dict(Counter(c["doc_id"] for c in chunks))),
                   eval_set=dict(n=len(questions), n_dev=len(dev), n_test=len(test),
                                 answerable=sum(q["answerable"] for q in questions),
                                 unanswerable=sum(not q["answerable"] for q in questions),
                                 unanswerable_by_reason=dict(Counter(q["reason"] for q in questions if not q["answerable"])),
                                 spans_straddling_passages=n_fallback))

    # 1. retrieval
    retr_rows, retrievers_by_setting = [], {}
    for with_title in (True, False):
        rs, bm = build_retrievers(chunks, with_title, dense=not a.no_dense, cache_dir=cache_dir)
        retrievers_by_setting[with_title] = (rs, bm)
        for split_name, qs in (("dev", dev), ("test", test)):
            tab = retrieval_table(rs, qs, chunks, rel)
            for name, v in tab.items():
                retr_rows.append(dict(retriever=name, title_header=with_title, split=split_name,
                                      **{k: round(x, 4) for k, x in v.items() if not k.startswith("_")}))
    results["retrieval"] = retr_rows
    dev_r5 = {(r["retriever"], r["title_header"]): r["recall@5"] for r in retr_rows if r["split"] == "dev"}
    best_key = max(dev_r5, key=lambda k: (dev_r5[k], k[0] == "bm25"))
    results["best_dev_recall_at_5"] = dict(retriever=best_key[0], title_header=best_key[1], dev_recall_at_5=dev_r5[best_key])
    print("best dev recall@5:", best_key, dev_r5[best_key])

    # 2. answering configurations. Every configuration gets its refusal threshold tuned on dev; the
    # configuration with the best dev end to end accuracy becomes "main" (ties go to the simpler one).
    systems, rows_by_cfg = {}, {}
    encs = {}
    for wt in (True, False):
        rs_, _ = retrievers_by_setting[wt]
        encs[wt] = _memo_encoder(rs_["dense"]) if "dense" in rs_ else None
    grid = []
    for retr_name in [n for n in ("bm25", "hybrid") if n in retrievers_by_setting[True][0]]:
        for wt in (False, True):
            for gate in ("none", "passage", "local"):
                for scoring in (["lexical", "blend"] if encs[wt] else ["lexical"]):
                    grid.append(dict(retriever=retr_name, title_header=wt, gate=gate, scoring=scoring))

    def label(cfg):
        return f"{cfg['retriever']}|title={int(cfg['title_header'])}|gate={cfg['gate']}|{cfg['scoring']}"

    def complexity(cfg):
        return (cfg["retriever"] != "bm25") + cfg["title_header"] + (cfg["gate"] != "none") + (cfg["scoring"] != "lexical")

    for cfg in grid:
        rs_, bm_ = retrievers_by_setting[cfg["title_header"]]
        ans_ = ExtractiveAnswerer(bm_.idf, use_anchor_gate=cfg["gate"] != "none",
                                  gate_scope=cfg["gate"] if cfg["gate"] != "none" else "local",
                                  encoder=encs[cfg["title_header"]] if cfg["scoring"] == "blend" else None)
        at_dev = run_answers(dev, chunks, rs_[cfg["retriever"]], ans_, rel)
        at_test = run_answers(test, chunks, rs_[cfg["retriever"]], ans_, rel)
        tau, sweep_dev = tune_tau(at_dev)
        _, sweep_test = tune_tau(at_test)
        rd, rt = at_dev(tau), at_test(tau)
        systems[label(cfg)] = dict(config=cfg, tau=tau, dev=summarize(rd), test=summarize(rt),
                                   sweep_dev=sweep_dev, sweep_test=sweep_test)
        rows_by_cfg[label(cfg)] = (rd, rt)
        print(f"{label(cfg):<44} tau={tau:.2f} dev e2e={systems[label(cfg)]['dev']['end_to_end_accuracy']:.3f} "
              f"test e2e={systems[label(cfg)]['test']['end_to_end_accuracy']:.3f}")
    best = max(grid, key=lambda c: (round(systems[label(c)]["dev"]["end_to_end_accuracy"], 6), -complexity(c)))
    main_label = label(best)
    results["main_config"] = dict(label=main_label, **best, tau=systems[main_label]["tau"])
    main_dev, main_test = rows_by_cfg[main_label]
    print("main:", main_label)

    # one factor ablations around the selected configuration
    ablations = {}
    for factor, values in (("retriever", ["bm25", "hybrid"]), ("title_header", [False, True]),
                           ("gate", ["none", "passage", "local"]), ("scoring", ["lexical", "blend"])):
        for v in values:
            cfg = dict(best, **{factor: v})
            if label(cfg) in systems and cfg != best:
                ablations[f"{factor}={v}"] = label(cfg)
    results["ablations"] = ablations
    # baseline a reader would expect: plain BM25, no title, no gate, lexical
    results["baseline_label"] = label(dict(retriever="bm25", title_header=False, gate="none", scoring="lexical"))
    if a.t5:
        from .answer import LocalSeq2SeqAnswerer
        t5 = LocalSeq2SeqAnswerer()
        rs_, _ = retrievers_by_setting[best["title_header"]]
        at_t5 = run_answers(test, chunks, rs_[best["retriever"]], t5, rel)
        rows_t5 = at_t5(None)
        systems["flan_t5_base"] = dict(tau=None, test=summarize(rows_t5))
        _write_csv(out / "per_question_test_flan_t5.csv", rows_t5)
        results["main_config"]["t5_note"] = "flan-t5-base uses the main configuration's retriever"
        print("flan_t5_base test", systems["flan_t5_base"]["test"])

    results["systems"] = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("sweep")} for k, v in systems.items()}
    results["main_all_questions"] = summarize(main_dev + main_test)
    results["main_test_ci95"] = bootstrap_ci(main_test)

    # 3. error analysis on test
    errs = []
    for r in main_test:
        e = classify_error(r)
        if e:
            errs.append(dict(category=e, **{k: r[k] for k in ("qid", "question", "gold_doc", "answer", "cited", "refusal_reason", "support", "gold_rank")}))
    results["error_counts_test"] = dict(Counter(e["category"] for e in errs))
    refusal_by_reason = defaultdict(list)
    for r in main_test:
        if not r["answerable"]:
            refusal_by_reason[r["reason_gold"]].append(r["refused"])
    results["refusal_recall_by_reason_test"] = {k: round(float(np.mean(v)), 4) for k, v in refusal_by_reason.items()}
    results["unanswerable_test_counts"] = {k: len(v) for k, v in refusal_by_reason.items()}
    refused_reasons = Counter(r["refusal_reason"].split(":")[0] for r in main_test if r["refused"])
    results["refusal_triggers_test"] = dict(refused_reasons)

    _write_csv(out / "per_question_test.csv", main_test)
    _write_csv(out / "per_question_dev.csv", main_dev)
    _write_csv(out / "errors_test.csv", errs)
    _write_csv(out / "retrieval_recall.csv", retr_rows)
    sweeps = []
    for label, s in systems.items():
        for sp in ("sweep_dev", "sweep_test"):
            for row in s.get(sp, []):
                sweeps.append(dict(system=label, split=sp.split("_")[1], **row))
    _write_csv(out / "threshold_sweep.csv", sweeps)
    (out / "results.json").write_text(json.dumps(results, indent=2, default=float))
    if not a.no_figures:
        from .plots import make_figures
        make_figures(out, results, sweeps)
    return results


def _write_csv(path, rows):
    import csv
    if not rows:
        path.write_text("")
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


if __name__ == "__main__":
    main()
