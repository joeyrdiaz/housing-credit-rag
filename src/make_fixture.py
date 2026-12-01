"""Write a small synthetic corpus and question set for tests and CI. No real data, no network.

The documents mimic the real ones in shape (near duplicate periodic reports, an annual complaints
report, a company filing) so the tests exercise the same failure modes: period confusion and
near miss questions. Every number below is invented.
"""
import json
from pathlib import Path

FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures"

DOCS = [
    ("syn_hpi_2031q1", "Synthetic house price report, 2031 Q1", [
        "Synthetic house prices rose 3.1 percent between the first quarter of 2030 and the first quarter of 2031.",
        "House prices for the first quarter of 2031 rose 0.4 percent compared to the fourth quarter of 2030.",
        "The state with the highest annual appreciation was Vermont at 7.7 percent.",
        "The metro area with the steepest decline was Lakeview at 5.5 percent.",
    ]),
    ("syn_hpi_2031q2", "Synthetic house price report, 2031 Q2", [
        "Synthetic house prices rose 2.2 percent between the second quarter of 2030 and the second quarter of 2031.",
        "House prices for the second quarter of 2031 rose 0.9 percent compared to the first quarter of 2031.",
        "The state with the highest annual appreciation was Oregon at 6.1 percent.",
        "The metro area with the steepest decline was Riverbend at 4.4 percent.",
    ]),
    ("syn_complaints_2031", "Synthetic complaints annual report, 2031", [
        "The bureau received approximately 812,300 complaints in 2031.",
        "It sent 91% of complaints to companies for review and response.",
        "The bureau received approximately 12,400 mortgage complaints in 2031.",
        "Companies closed 70% of card complaints with an explanation and 11% with monetary relief.",
    ]),
    ("syn_reit_10k_2031", "Synthetic Homes REIT annual report, fiscal 2031", [
        "As of December 31, 2031, we wholly own 41,250 homes for lease in 12 core markets.",
        "Average occupancy for the total portfolio was 96.1% in 2031.",
        "We had 880 dedicated full-time associates at year end.",
        "The annual turnover rate for the same store portfolio was 21.5%.",
    ]),
]

QUESTIONS = [
    ("A000", "How much did synthetic house prices rise year over year in the first quarter of 2031?", "syn_hpi_2031q1", "3.1 percent",
     "Synthetic house prices rose 3.1 percent between the first quarter of 2030 and the first quarter of 2031"),
    ("A001", "What was the quarterly house price change in the second quarter of 2031?", "syn_hpi_2031q2", "0.9 percent",
     "House prices for the second quarter of 2031 rose 0.9 percent"),
    ("A002", "Which state had the highest annual appreciation in the 2031 Q1 report?", "syn_hpi_2031q1", "Vermont",
     "The state with the highest annual appreciation was Vermont at 7.7 percent"),
    ("A003", "Which metro had the steepest price decline in the second quarter of 2031?", "syn_hpi_2031q2", "Riverbend",
     "The metro area with the steepest decline was Riverbend at 4.4 percent"),
    ("A004", "How many complaints did the bureau receive in 2031?", "syn_complaints_2031", "812,300",
     "The bureau received approximately 812,300 complaints in 2031"),
    ("A005", "How many mortgage complaints were received in 2031?", "syn_complaints_2031", "12,400",
     "The bureau received approximately 12,400 mortgage complaints in 2031"),
    ("A006", "How many homes does Synthetic Homes REIT wholly own?", "syn_reit_10k_2031", "41,250",
     "we wholly own 41,250 homes for lease"),
    ("A007", "What was average occupancy for the REIT's total portfolio in 2031?", "syn_reit_10k_2031", "96.1%",
     "Average occupancy for the total portfolio was 96.1% in 2031"),
    ("A008", "What was the same store turnover rate for the REIT?", "syn_reit_10k_2031", "21.5%",
     "The annual turnover rate for the same store portfolio was 21.5%"),
    ("A009", "How many full-time associates did the REIT have?", "syn_reit_10k_2031", "880",
     "We had 880 dedicated full-time associates at year end"),
]
UNANSWERABLE = [
    ("U000", "How much did synthetic house prices rise in the third quarter of 2031?", "wrong_period"),
    ("U001", "How many complaints did the bureau receive in 2029?", "wrong_period"),
    ("U002", "How many homes does Acme Rentals own?", "wrong_entity"),
    ("U003", "What is the average credit score of residents?", "out_of_corpus"),
    ("U004", "What was the national poverty rate in 2031?", "out_of_corpus"),
    ("U005", "What was average occupancy for the REIT in 2032?", "wrong_period"),
]


def chunks():
    out = []
    for doc_id, title, sents in DOCS:
        for j, s in enumerate(sents):
            out.append(dict(chunk_id=f"{doc_id}#{j:04d}", doc_id=doc_id, page=None, publisher="Synthetic",
                            title=title, text=s))
    return out


def questions():
    rows = [dict(qid=q, question=t, answerable=True, gold_doc=d, gold_span=sp, answers=[a], reason=None)
            for q, t, d, a, sp in QUESTIONS]
    rows += [dict(qid=q, question=t, answerable=False, gold_doc=None, gold_span=None, answers=[], reason=r)
             for q, t, r in UNANSWERABLE]
    return rows


def main():
    FIXTURES.mkdir(parents=True, exist_ok=True)
    for name, rows in (("chunks.jsonl", chunks()), ("questions.jsonl", questions())):
        with open(FIXTURES / name, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    (FIXTURES / "sample_page.html").write_text(
        "<html><head><script>var x=1;</script><style>p{}</style></head><body><nav>Menu</nav>"
        "<main><h1>Synthetic release</h1><p>Median gross rent was $9,999 in 2031.</p>"
        "<div style=\"display:none\">hidden text</div><table><tr><td>12</td><td>34</td></tr></table></main>"
        "<footer>Footer</footer></body></html>")
    print(f"wrote fixtures to {FIXTURES}")


if __name__ == "__main__":
    main()
