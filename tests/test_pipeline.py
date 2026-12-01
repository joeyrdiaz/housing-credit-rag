import json

from src import evaluate
from src.answer import ExtractiveAnswerer
from src.pipeline import Assistant


def test_end_to_end_on_fixture(tmp_path, fixdir):
    res = evaluate.main(["--no-dense", "--no-figures", "--chunks", str(fixdir / "chunks.jsonl"),
                         "--questions", str(fixdir / "questions.jsonl"), "--out", str(tmp_path)])
    saved = json.loads((tmp_path / "results.json").read_text())
    assert saved["main_config"]["label"] == res["main_config"]["label"]
    main = saved["systems"][saved["main_config"]["label"]]
    assert main["test"]["end_to_end_accuracy"] >= 0.7
    assert main["test"]["faithfulness"] == 1.0  # extractive answers are verbatim
    for name in ("per_question_test.csv", "errors_test.csv", "retrieval_recall.csv", "threshold_sweep.csv"):
        assert (tmp_path / name).exists()
    rec = {(r["retriever"], r["title_header"], r["split"]): r for r in saved["retrieval"]}
    assert rec[("bm25", False, "test")]["recall@10"] == 1.0


def test_assistant_formats_citations(chunks):
    bot = Assistant.build(chunks, tau=0.3, with_title=False)
    bot.answerer = ExtractiveAnswerer(bot.retriever.idf, tau=0.3)
    ans, _ = bot.ask("What was the same store turnover rate for the REIT?")
    out = bot.format(ans)
    assert "21.5%" in out and "Sources: [syn_reit_10k_2031#0003]" in out
    ans2, _ = bot.ask("How many homes does Acme Rentals own?")
    assert ans2.refused
