# Memo: Can a free, offline assistant answer housing and credit questions with citations, and know when to refuse?

**To:** Hiring manager, data science
**Re:** A grounded question answering system over public FHFA, Census, CFPB, and SEC documents, and an evaluation built to find where it fails
**Data:** 13 public documents, 2,398 passages, 151 hand written questions with gold spans. No API keys, no spend.

## Bottom line

* On 91 held out questions, the assistant answers **63%** correctly with a supporting citation (95% CI 0.51 to 0.74 for answer accuracy), cites a passage containing the gold span **76%** of the time, refuses **71%** of unanswerable questions, and wrongly refuses **4%** of answerable ones. End to end accuracy is **0.65** (95% CI 0.55 to 0.75), against 0.55 for a plain BM25 plus threshold baseline.
* **Retrieval is not the bottleneck.** The gold passage is in the top five for 89% of answerable test questions. More than half of all failures (17 of 32) happen after a correct retrieval, when the reader picks the wrong sentence.
* **The dangerous failure is the near miss, not the hallucination.** Answers are verbatim sentences, so faithfulness is 1.00, yet the system still answered 4 of 5 near miss questions with a true, cited sentence about the wrong scope: the District of Columbia's median income for a question about the national median, a state poverty range for a question about the national rate. Out of corpus questions were refused 5 of 5 times.
* **A rule beat a model on refusals.** Requiring the question's year, quarter, month, and names to appear in the cited passage raised correct refusals from 0.43 to 0.62 and cut false refusals from 0.06 to 0.01. Matching period anchors against each passage's reporting period, and ignoring publication stamp dates, then raised correct refusals to 0.71 and wrong period refusals from 4 of 7 to 6 of 7, at the cost of false refusals rising from 1 to 3 of 70 answerable questions. Swapping BM25 for hybrid BM25 plus dense retrieval did not improve end to end accuracy on test (0.60).

![Where the system fails](reports/figures/error_analysis.png)

## Why it matters

Housing and credit questions are full of near duplicates: four FHFA quarterly reports with the same sentence templates and different numbers, two years of CFPB complaint reports with the same section structure, national versus state versus metro versions of the same statistic. A research assistant that is fluent but answers the 2024 figure for a 2025 question, or the DC figure for a national one, is worse than one that says it does not know. The evaluation was designed around those traps: 35 of the 151 questions have no answer in the corpus, and 20 of those are wrong period or near miss questions on topics the corpus does cover.

## What I built

* **Corpus.** FHFA HPI quarterly reports (2025 Q4 to 2026 Q3) and two monthly reports; Census press releases for the 2024 and 2025 ACS 1 year estimates; the CRS report on 2024 housing cost burdens; CFPB Consumer Response reports for 2024 and 2025 and the 2025 credit card market report; the Invitation Homes 10-K for fiscal 2025. PDFs go through `pdftotext`; passages are about 120 words with 30 words of overlap.
* **Retrievers.** BM25 (written in numpy), TF-IDF, a dense retriever (all-MiniLM-L6-v2 on CPU), and a hybrid by reciprocal rank fusion, each with and without the document title prepended.
* **Answerer.** Extractive: score every sentence of the top five passages by the IDF weighted share of question terms it covers, blended 50/50 with embedding similarity; down weight table rows; prefer sentences with numbers for quantity questions. Refuse if the best score is under a threshold or the anchor check fails. Answers are the sentence plus a passage level citation with page number.
* **Swappable backends.** A local flan-t5-base generator and an adapter for any OpenAI compatible hosted model, both behind one interface and configured through `.env`. The hosted adapter is off by default; at December 2026 list prices a full evaluation run would cost about $0.02 to $0.22 depending on the model.

## How it was evaluated

* 151 questions written from the sources before any retriever ran, paraphrased, each answerable one tied to an exact gold span. Stratified split, seed 42: 60 dev, 91 test.
* 24 configurations (retriever, title header, anchor check, sentence scoring), each with its refusal threshold tuned on dev. The best dev configuration is the main system; test numbers are reported once.
* Metrics: recall@k, citation precision, answer accuracy, faithfulness (every answer token in the cited text), correct refusals, false refusals, refusal precision, end to end accuracy, and bootstrap intervals.

| Test split | Answer accuracy | Citation precision | Correct refusals | False refusals | End to end |
|---|---|---|---|---|---|
| Main system | 0.63 | 0.76 | 0.71 | 0.04 | 0.65 |
| BM25 with threshold only (baseline) | 0.60 | 0.68 | 0.38 | 0.07 | 0.55 |
| Main without anchor check | 0.59 | 0.73 | 0.43 | 0.06 | 0.55 |
| Main with hybrid retrieval | 0.61 | 0.74 | 0.57 | 0.01 | 0.60 |
| Local generator, flan-t5-base | 0.23 | 0.52 | 0.71 | 0.40 | 0.34 |

## Error analysis (test split, 32 failures)

| Failure | Count | Typical example |
|---|---|---|
| Gold passage retrieved, wrong sentence chosen | 17 | "Which metro had the steepest decline as of Q4 2025?" answered with "House prices rose in 66 of the 100 largest metropolitan areas", a neighboring sentence in the right passage |
| Gold passage not retrieved | 8 (6 answered, 2 refused) | "How many credit card complaints did the CFPB receive in 2025?" was answered with the 2024 report's 92,100 before the period fix and is now refused |
| Unanswerable question answered: near miss | 4 | National median household income answered with the DC figure; national poverty rate answered with the range across states |
| Unanswerable question answered: wrong period | 1 | "Which state had the highest annual house price appreciation between the third quarter of 2024 and the third quarter of 2025?" answered from the 2025 Q4 report, because "third" and "2025" each appear there separately. Before the period fix there were 3, including "How many complaints did the CFPB receive in 2026?", which matched "As of March 2, 2026" in a 2025 report |
| Unanswerable question answered: wrong entity | 1 | Capital One complaint count answered with a footnote citing a Capital One card agreement |
| Answerable question refused | 3 | The Brooke Amendment's 25% rent cap, retrieved at rank 1 but scored under the threshold; two 2025 CFPB questions whose gold passage was not retrieved, which were answered wrongly from the 2024 report before the period fix |

Three patterns explain most of this:

1. **Template collisions.** FHFA reports put the state, metro, and division findings in adjacent sentences with almost the same words. The reader matches "metro" and "decline" and lands one sentence early. Entity type matching (a "which metro" question needs a place name in the answer) is the next fix.
2. **Dates are not periods, and periods are pairs.** Each passage now carries its document's reporting period as metadata, and publication stamp dates no longer count as periods, which fixed the 2026 CFPB question and the 2024 versus 2025 card report confusion. The remaining wrong period miss treats "third" and "2025" as separate anchors, so a quarter and its year need to be matched as a pair.
3. **Scope words are cheap to miss.** "National", "without a mortgage", and "Texas" carry the meaning of a near miss question but little IDF weight. A scope check (geography and population qualifiers must match) is the analogue of the anchor check for near misses.

The local generator illustrates the faithfulness trap. Its token level faithfulness is 0.94, but it answered 6 of 21 unanswerable test questions, each time with words copied from the context, for example "86,192 homes for lease" for a question about American Homes 4 Rent. A faithfulness metric that only checks the answer against its citation would have scored that as grounded.

## What I would do next

Match a quarter and its year as a pair, so "the third quarter of 2025" cannot be satisfied by "third" from one period and "2025" from another; add geography metadata to every passage and filter on it before ranking; add answer type checks for "which state" and "which metro" questions; add a second SFR REIT and a mortgage lender so wrong entity questions become realistic; grow the test set to a few hundred questions written by someone other than the builder; and, with a small budget, run the hosted adapter on the same split to measure how much a strong model helps on the reader errors while keeping the anchor and scope checks as a guard.

## Process notes

* During the reporting period fix, held out results for an alternative "As of" rule (ignore every "As of" date) were seen before the choice between it and the status date rule was final. The two rules were identical on dev, and the status date rule was kept on principle; the blanket rule scored 0.637 end to end on test against 0.648 for the status date rule.
* The test split was looked at once, after the first end to end run, which exposed generic bugs (bullets not split into sentences, "Q1" tokenized as "q" and "1", "U.S." treated as a name). After those fixes every choice, including the configuration and thresholds, was made on dev only.
* One test question is ambiguous (enterprise funding is $8.5 trillion in older FHFA reports and $8.7 trillion in the gold span); it is scored as wrong and kept.
* EDGAR refused the build machine with HTTP 403 despite a declared User-Agent; the downloader made one attempt and then used the same filing from the issuer's investor relations site.
