"""Figures for the README and memo."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COL = {"bm25": "#1f4e79", "tfidf": "#7f7f7f", "dense": "#c55a11", "hybrid": "#548235"}
NICE = {"bm25": "BM25", "tfidf": "TF-IDF", "dense": "Dense (MiniLM)", "hybrid": "Hybrid (BM25 + dense, RRF)"}


def make_figures(out, results, sweeps):
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    _main(fig_dir / "retrieval_and_refusal.png", results, sweeps)
    _errors(fig_dir / "error_analysis.png", results)


def _main(path, results, sweeps):
    main = results["main_config"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    # left: recall@k on the held out test split, passages without title headers
    for r in results["retrieval"]:
        if r["split"] != "test" or r["title_header"] != main["title_header"]:
            continue
        ks = [1, 3, 5, 10]
        ax[0].plot(ks, [r[f"recall@{k}"] for k in ks], marker="o", color=COL.get(r["retriever"], "k"),
                   label=NICE.get(r["retriever"], r["retriever"]), lw=2)
    ax[0].set_xticks([1, 3, 5, 10])
    ax[0].set_ylim(0, 1)
    ax[0].set_xlabel("k (passages retrieved)")
    ax[0].set_ylabel("Recall@k (gold passage in top k)")
    ax[0].set_title("Retrieval on held out questions")
    ax[0].grid(alpha=0.3)
    ax[0].legend(frameon=False, loc="lower right")

    # right: threshold sweep, answer accuracy on answerable vs correct refusals on unanswerable
    gate_off = dict(main, gate="none")
    lab_on = results["main_config"]["label"]
    lab_off = f"{gate_off['retriever']}|title={int(gate_off['title_header'])}|gate=none|{gate_off['scoring']}"
    for lab, name, c in ((lab_off, "Support threshold only", "#7f7f7f"), (lab_on, "Threshold + anchor check", "#1f4e79")):
        pts = sorted([(s["tau"], s["refusal_recall"], s["answer_accuracy"]) for s in sweeps
                      if s["system"] == lab and s["split"] == "test"])
        ax[1].plot([p[1] for p in pts], [p[2] for p in pts], color=c, lw=2, label=name)
        tau = results["systems"][lab]["tau"]
        sel = min(pts, key=lambda p: abs(p[0] - tau))
        ax[1].scatter([sel[1]], [sel[2]], color=c, s=60, zorder=3, edgecolor="white")
    ax[1].set_xlim(0, 1.02)
    ax[1].set_ylim(0, 1)
    ax[1].set_xlabel("Unanswerable questions correctly refused")
    ax[1].set_ylabel("Answerable questions answered correctly")
    ax[1].set_title("Refusal tradeoff as the threshold moves (dot = dev chosen)")
    ax[1].grid(alpha=0.3)
    ax[1].legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _errors(path, results):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    names = {
        "wrong_answer_gold_retrieved": "Wrong sentence, gold passage retrieved",
        "wrong_answer_retrieval_miss": "Wrong answer, gold passage not retrieved",
        "false_refusal_gold_retrieved": "Refused, gold passage retrieved",
        "false_refusal_retrieval_miss": "Refused, gold passage not retrieved",
        "answered_unanswerable_wrong_period": "Answered unanswerable: wrong period",
        "answered_unanswerable_wrong_entity": "Answered unanswerable: wrong entity",
        "answered_unanswerable_near_miss": "Answered unanswerable: near miss",
        "answered_unanswerable_out_of_corpus": "Answered unanswerable: out of corpus",
    }
    ec = results["error_counts_test"]
    items = sorted(ec.items(), key=lambda kv: kv[1])
    ax[0].barh([names.get(k, k) for k, _ in items], [v for _, v in items], color="#1f4e79")
    ax[0].set_xlabel("Test questions")
    ax[0].set_title("Where the main system fails (held out test)")
    for i, (_, v) in enumerate(items):
        ax[0].text(v + 0.2, i, str(v), va="center")
    rr = results["refusal_recall_by_reason_test"]
    counts = results.get("unanswerable_test_counts", {})
    order = ["out_of_corpus", "wrong_entity", "wrong_period", "near_miss"]
    order = [o for o in order if o in rr]
    ax[1].bar([o.replace("_", " ") + (f"\n(n={counts[o]})" if o in counts else "") for o in order],
              [rr[o] for o in order], color="#c55a11")
    ax[1].set_ylim(0, 1.12)
    ax[1].set_ylabel("Share correctly refused")
    ax[1].set_title("Refusal by kind of unanswerable question (test)")
    for i, o in enumerate(order):
        ax[1].text(i, rr[o] + 0.02, f"{rr[o]:.2f}", ha="center")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    import csv
    import json

    from . import config as C
    results = json.loads((C.REPORTS / "results.json").read_text())
    sweeps = []
    with open(C.REPORTS / "threshold_sweep.csv") as f:
        for r in csv.DictReader(f):
            sweeps.append(dict(system=r["system"], split=r["split"], tau=float(r["tau"]),
                               refusal_recall=float(r["refusal_recall"]), answer_accuracy=float(r["answer_accuracy"])))
    make_figures(C.REPORTS, results, sweeps)


if __name__ == "__main__":
    main()
