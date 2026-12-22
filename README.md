# housing-credit-rag

A research assistant for public housing and consumer credit documents that answers with citations, refuses when the sources do not support an answer, and is judged by a held out evaluation instead of demos. It runs fully offline at zero cost.

![Retrieval recall and the refusal tradeoff](reports/figures/retrieval_and_refusal.png)

*Left: share of held out questions whose gold passage is in the top k. Right: as the support threshold moves, correct refusals trade against correct answers; adding a cheap "anchor" check lifts the curve across most thresholds. Names in the question must appear in the cited passage; years, quarters, and months must match the passage's reporting period metadata or its text after publication stamp dates are removed.*

## What it does

```text
$ python -m src.ask "How many mortgage complaints did the CFPB receive in 2025?"
4.6 Mortgage The CFPB received approximately 30,400 mortgage complaints in 2025.
  Sources: [cfpb_cr_2025#0085] CFPB Consumer Response Annual Report, 2025, p. 38

$ python -m src.ask "How many homes for lease did American Homes 4 Rent own at the end of 2025?"
I can't answer that from the indexed sources. (anchor_missing:rent)

$ python -m src.ask "What was the national median household income in 2024 according to the ACS?"
The District of Columbia’s median household income ($109,707) was the highest in the nation.
  Sources: [census_acs1y_2024#0007] Census Bureau press release on 2024 ACS 1 year estimates
```

The third answer is wrong: the corpus has no national figure, and the system returned a true, cited sentence about a different geography. That failure type, the near miss, is the main finding below.

## Main result

Held out test split: 91 questions (70 answerable, 21 unanswerable). Every configuration had its refusal threshold tuned on the 60 question dev split; the main configuration was the one with the best dev end to end accuracy.

| System (test split) | Answer accuracy | Citation precision | Faithfulness | Correct refusals | False refusals | End to end accuracy |
|---|---|---|---|---|---|---|
| **Main**: BM25, extractive answer, lexical plus embedding sentence score, anchor check | **0.63** | **0.76** | **1.00** | **0.71** | **0.04** | **0.65** (95% CI 0.55 to 0.75) |
| Baseline: BM25, lexical sentence score, threshold only | 0.60 | 0.68 | 1.00 | 0.38 | 0.07 | 0.55 |
| Main without the anchor check | 0.59 | 0.73 | 1.00 | 0.43 | 0.06 | 0.55 |
| Main with lexical sentence score only | 0.61 | 0.73 | 1.00 | 0.71 | 0.11 | 0.64 |
| Main with hybrid retrieval (BM25 plus dense, RRF) | 0.61 | 0.74 | 1.00 | 0.57 | 0.01 | 0.60 |
| Main with document title prepended to passages | 0.57 | 0.71 | 1.00 | 0.71 | 0.03 | 0.60 |
| Local generator (flan-t5-base) on the main retriever | 0.23 | 0.52 | 0.94 | 0.71 | 0.40 | 0.34 |

| Retrieval, test split (70 answerable) | Recall@1 | Recall@3 | Recall@5 | Recall@10 |
|---|---|---|---|---|
| BM25 | **0.66** | 0.84 | **0.89** | 0.90 |
| TF-IDF (word 1 and 2 grams) | 0.51 | 0.81 | 0.84 | 0.90 |
| Dense, all-MiniLM-L6-v2 | 0.41 | 0.61 | 0.74 | 0.86 |
| Hybrid, BM25 plus dense with reciprocal rank fusion | 0.54 | 0.84 | **0.89** | **0.93** |

**Reading.** Retrieval is not the bottleneck: the gold passage is in the top five for 89% of answerable test questions, but only 63% get a correct answer. Of the 32 test failures, 17 had the gold passage among the five retrieved and the reader picked the wrong sentence; 8 were retrieval misses, 6 of them answered and 2 of them refused. Faithfulness is 1.00 by construction because answers are verbatim sentences, and that turns out to be the least informative number here: a sentence can be faithful to its citation and still answer a different question. Refusal works for questions plainly outside the corpus (5 of 5 refused) but still fails on **near misses**, questions on the right topic with a different geography or scope (1 of 5 refused). Wrong period questions are now refused 6 of 7 times, up from 4 of 7. The earlier version matched the year in a question against raw passage text, so "2026" matched "As of March 2, 2026" in the 2025 CFPB report and "2025" matched the edition year in the title of the 2025 credit card market report, which reports 2024 data. Each passage now carries its document's reporting period as metadata, and a year, quarter, or month in the question must match that reporting period or a period mentioned in the passage text after publication stamp dates ("For Immediate Release", "Released", "Published", "Updated", "current as of", and "As of" dates followed by a pending status) are removed. Names are still checked against the passage text and title. The remaining wrong period miss, "Which state had the highest annual house price appreciation between the third quarter of 2024 and the third quarter of 2025?", asks for a quarter that is not in the corpus, but its years and quarter ordinal each appear separately in the 2025 Q4 report. The anchors are checked one at a time, not as a quarter and year pair.

The change has a cost. False refusals rose from 1 to 3 of 70 answerable test questions. Both new ones are 2025 CFPB complaint questions whose gold passage was not retrieved. The system used to answer them, wrongly, from the 2024 report, because the 2024 report's "As of March 3, 2025" status date satisfied the 2025 check. Now it refuses them. Refusing is the safer failure, but it is still scored as wrong. Two versions of the "As of" rule, one that ignores every "As of" date and one that ignores only status dates, gave identical results on the dev split, and the status date version was kept on principle, because an "As of" date in a 10-K is usually the date a fact was measured. To be fully transparent, the held out test results for the blanket rule had already been seen when that choice was made, and they were slightly worse (end to end accuracy 0.637 against 0.648), so readers can judge for themselves.

The small local generator shows why "faithfulness" needs care: its token level faithfulness is 0.94, yet it answered 6 of 21 unanswerable questions, for example giving Invitation Homes' 86,192 homes as the answer for American Homes 4 Rent. Every token was in the cited passage; the answer was still wrong.

Write up for a hiring manager: [MEMO.md](MEMO.md). Per question outputs: [reports/per_question_test.csv](reports/per_question_test.csv), failures: [reports/errors_test.csv](reports/errors_test.csv), everything else: [reports/results.json](reports/results.json).

## Evaluation design

* **Questions.** 151 hand written questions in [eval/questions.jsonl](eval/questions.jsonl) (source of truth: [eval/author_questions.py](eval/author_questions.py)): 116 answerable, each with a gold document, an exact gold span quoted from the cleaned source text, and accepted answer strings; 35 unanswerable, labeled wrong period (11), wrong entity (6), out of corpus (9), or near miss (9). They were written by reading the sources before any retriever was run, are paraphrased rather than copied, and deliberately target near duplicate documents (four quarterly FHFA reports, two years of CFPB complaint reports).
* **Split.** Stratified by source and unanswerable type, seed 42: 60 dev questions for choosing the configuration and the refusal threshold, 91 test questions for reporting.
* **Recall@k.** Share of answerable questions where a passage containing the gold span is among the top k.
* **Citation precision.** For answered, answerable questions, the share of cited passages that contain the gold span.
* **Answer accuracy.** Share of answerable questions answered (not refused) with a string containing an accepted answer.
* **Faithfulness.** Share of answers whose every content token and number appears in the cited passages.
* **Refusal correctness.** Correct refusals (share of unanswerable questions refused), false refusals (share of answerable questions refused), refusal precision, and end to end accuracy (answerable answered correctly plus unanswerable refused, over all questions).
* **Uncertainty.** 95% percentile bootstrap over test questions, 2,000 draws, resampling answerable and unanswerable separately.

## Corpus

13 public documents, 2,398 passages of about 120 words with 30 words of overlap. Exact URLs, byte counts, and SHA256 of what was retrieved on 2026-12-01 are in [reports/corpus_manifest.csv](reports/corpus_manifest.csv).

| Source | Documents | License or terms |
|---|---|---|
| [FHFA House Price Index](https://www.fhfa.gov/reports/house-price-index) | Quarterly reports for 2025 Q4 to 2026 Q3; monthly reports with data through July and August 2026 | U.S. Government work, public domain |
| [Census Bureau ACS](https://www.census.gov/newsroom/press-kits/2025/acs-1-year-estimates.html) | Press releases for the 2024 and 2025 ACS 1 year estimates | U.S. Government work, public domain |
| [CRS R48945](https://www.congress.gov/crs-product/R48945) | Housing Cost Burdens in 2024 (built on ACS 2024 microdata) | U.S. Government work, public domain |
| [CFPB](https://www.consumerfinance.gov/data-research/research-reports/) | Consumer Response Annual Reports for 2024 and 2025; Consumer Credit Card Market Report 2025 | U.S. Government work, public domain |
| SEC filing | Invitation Homes Inc. Form 10-K for fiscal 2025 (single family rental REIT) | Public filing; full text is not redistributed here, only short quotes in the eval set |

**SEC access.** `src/download_data.py` asks EDGAR first with a declared User-Agent (`Joey Diaz portfolio research joeyrdiaz@users.noreply.github.com`) and at most one request per second, well inside SEC's fair access limit of ten per second. On 2026-12-01 EDGAR answered HTTP 403 to the build machine, so the script stopped after one attempt rather than retrying, and used the PDF of the same filing that Invitation Homes links from its investor relations site. On a machine EDGAR accepts, the EDGAR copy is used.

Raw downloads (about 36 MB) and the full text passages built from them stay in `data/`, which is gitignored. Only the question set, short gold quotes, and derived reports are committed.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
make setup          # core requirements, Python 3.11
make setup-models   # optional: dense retrieval and flan-t5-base, CPU only, about 1 GB, free
make data corpus    # 13 public documents, no keys
make eval           # about 6 minutes on 8 CPU cores; `make eval-lite` skips all models
make cost           # what a hosted LLM answerer would cost; makes no calls
make test           # 40 tests on a synthetic corpus, no downloads
```

Seed 42 throughout. PDF text comes from poppler's `pdftotext` when installed (cleaner word spacing) and from `pypdf` otherwise; the reported numbers used `pdftotext`.

## Swapping in a hosted LLM

The answerer is pluggable (`src/answer.py`). The default is the free extractive answerer. `LLM_PROVIDER=local_t5` uses the offline generator above. `LLM_PROVIDER=openai_compatible` plus `LLM_MODEL`, `LLM_API_KEY`, and `LLM_BASE_URL` in `.env` sends the top five passages to any OpenAI compatible chat endpoint and asks for JSON with citations or "UNSUPPORTED". It is never called by default, and no key is in this repo ([.env.example](.env.example)).

Estimated cost of one full evaluation run (151 questions, about 1,025 input tokens each measured from the real prompts, 80 output tokens assumed), at list prices read from the providers' pricing pages on 2026-12-01 ([reports/llm_cost_estimate.json](reports/llm_cost_estimate.json)):

| Model | $ per 1M input / output tokens | One eval run | Per 1,000 questions |
|---|---|---|---|
| Google Gemini 2.5 Flash-Lite | 0.10 / 0.40 | $0.02 | $0.14 |
| Anthropic Claude Haiku 5.5 | 0.10 / 0.50 | $0.02 | $0.14 |
| OpenAI gpt-6-luna | 0.10 / 0.50 | $0.02 | $0.14 |
| OpenAI gpt-5-mini | 0.25 / 2.00 | $0.06 | $0.42 |
| OpenAI gpt-6.1-terra | 1.00 / 5.00 | $0.22 | $1.43 |

## Repository layout

```
src/config.py          sources, paths, chunking and eval settings
src/download_data.py   polite downloads with a declared User-Agent and a manifest
src/ingest.py          PDF and HTML to clean text, sentence splitting, overlapping passages
src/text.py            tokenizer, quarter normalization, anchor terms
src/period.py          reporting period metadata and publication stamp handling for the anchor check
src/retrieve.py        BM25, TF-IDF, dense (MiniLM), hybrid by reciprocal rank fusion
src/answer.py          extractive answerer with refusal, local generator, hosted LLM adapter
src/pipeline.py        retrieve, answer, format with citations
src/metrics.py         recall@k, citation precision, faithfulness, refusal metrics
src/evaluate.py        dev and test split, configuration grid, threshold tuning, ablations, errors
src/cost_estimate.py   hosted LLM cost from the real prompts
src/plots.py           the two figures
src/make_fixture.py    synthetic corpus and questions for tests and CI
src/ask.py             command line assistant
eval/                  the question set and the script that writes it
tests/                 unit tests and an end to end run on the synthetic fixture
```

## Limitations

* **Small test set.** 91 questions; the 95% interval on end to end accuracy is 0.55 to 0.75, so most ablation differences of a few points are within noise. The large effects (the anchor check on refusals, the near miss gap, reader versus retrieval errors) are the ones to trust.
* **One author.** I wrote the questions after reading the sources, which can leave more word overlap than real users would. Paraphrasing limits this but does not remove it.
* **Extractive answers are sentences, not syntheses.** Questions that need two facts combined, or arithmetic, are out of scope by design.
* **Period anchors are still checked term by term.** Each passage now carries its document's reporting period, and publication stamp dates no longer count as periods. But the year, quarter, and month in a question are matched separately, so "the third quarter of 2025" can be satisfied by "third" from one sentence and "2025" from another. Periods mentioned in the text still count, so a footnote date or a citation year can still satisfy a period anchor. The reporting period is assigned per document, not per passage, so a passage that only discusses an earlier year still carries the document's period.
* **One SEC filer.** Only one 10-K is indexed; more filers would make wrong entity questions harder.
* **One labeling ambiguity.** One test question asks how much funding the FHFA regulated enterprises provide without naming a report; older FHFA reports say $8.5 trillion and the gold span says $8.7 trillion. It is scored as wrong and left in.
* Educational project on public documents. Not financial or housing advice.

## License

Code: MIT. Source documents are U.S. Government works except the Invitation Homes 10-K, which is quoted only in short excerpts and not redistributed.
