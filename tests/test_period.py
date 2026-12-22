"""Reporting period metadata and publication stamps in the period anchor check."""
from src.answer import REFUSAL_TEXT, ExtractiveAnswerer
from src.ingest import build_chunks
from src.period import reporting_period, strip_publication_stamps
from src.retrieve import BM25, passage_texts

# Short excerpts in the shape of the 2025 CFPB Consumer Response report: the complaint counts are
# for 2025, and "As of March 2, 2026" is the date the pending counts were checked.
CFPB_2025_TITLE = "CFPB Consumer Response Annual Report, 2025"
CFPB_2025_PASSAGE = (
    "4.13 Title loan The CFPB received approximately 1,100 title loan complaints in 2025. "
    "It sent approximately 890 (or 79%) of them to companies for review and response, referred 16% "
    "to other regulatory agencies, and found 4% to be not actionable. "
    "As of March 2, 2026, less than 0.01% of title loan complaints were pending with the consumer "
    "and 0.9% were pending with the CFPB."
)


def _answerer(chunks, tau):
    bm = BM25().fit(passage_texts(chunks, False))
    return bm, ExtractiveAnswerer(bm.idf, tau=tau, gate_scope="passage")


def _ask(bm, answerer, chunks, question):
    idx = [i for i, _ in bm.search(question, 5)]
    return answerer.answer(question, [chunks[i] for i in idx])


def _cfpb_chunks():
    return [dict(chunk_id="cfpb_cr_2025#0166", doc_id="cfpb_cr_2025", page=70, publisher="CFPB",
                 title=CFPB_2025_TITLE, reporting_period=reporting_period("cfpb_cr_2025"),
                 text=CFPB_2025_PASSAGE)]


def test_publication_stamp_does_not_satisfy_a_later_year():
    chunks = _cfpb_chunks()
    bm, ans = _answerer(chunks, tau=0.0)
    a = _ask(bm, ans, chunks, "How many complaints did the CFPB receive in 2026?")
    assert a.refused and a.text == REFUSAL_TEXT
    assert a.reason == "anchor_missing:2026"


def test_same_passage_still_answers_its_own_reporting_year():
    chunks = _cfpb_chunks()
    bm, ans = _answerer(chunks, tau=0.0)
    a = _ask(bm, ans, chunks, "How many title loan complaints did the CFPB receive in 2025?")
    assert not a.refused
    assert "1,100" in a.text


def test_as_of_date_that_states_a_fact_still_counts(chunks):
    # The synthetic REIT passage says "As of December 31, 2031, we wholly own 41,250 homes".
    # That date is when the count was measured, not a publication stamp.
    bm, ans = _answerer(chunks, tau=0.0)
    a = _ask(bm, ans, chunks, "How many homes did the REIT wholly own as of December 2031?")
    assert not a.refused
    assert "41,250" in a.text


def test_release_month_in_a_title_is_not_a_reporting_period():
    title = "FHFA HPI monthly report, data through August 2026 (released October 27, 2026)"
    chunks = [dict(chunk_id="fhfa_hpi_m_2026_10#0000", doc_id="fhfa_hpi_m_2026_10", page=1, publisher="FHFA",
                   title=title, reporting_period=reporting_period("fhfa_hpi_m_2026_10"),
                   text="FHFA House Price Index (HPI) Monthly Report Data through August 2026 "
                        "Released on October 27, 2026. House prices rose 2.4 percent from August 2025 "
                        "to August 2026.")]
    bm, ans = _answerer(chunks, tau=0.0)
    a = _ask(bm, ans, chunks, "What was the monthly house price change for October 2026?")
    assert a.refused and a.reason.startswith("anchor_missing")
    b = _ask(bm, ans, chunks, "What was the monthly house price change for August 2026?")
    assert not b.refused


def test_strip_publication_stamps_keeps_reporting_dates():
    assert "2026" not in strip_publication_stamps("For Immediate Release February 24, 2026 Contact:")
    assert "2026" not in strip_publication_stamps("Released on October 27, 2026")
    assert "2026" not in strip_publication_stamps(
        "As of March 2, 2026, 0.03% of complaints were pending with the consumer.")
    assert "2025" in strip_publication_stamps("As of December 31, 2025, we wholly own 86,192 homes.")


def test_build_chunks_attaches_reporting_period():
    docs = [dict(doc_id="cfpb_card_2025", publisher="CFPB", title="CFPB Consumer Credit Card Market Report, 2025",
                 pages=["One two three four five six seven eight nine ten."], text="")]
    ch = build_chunks(docs)
    assert ch[0]["reporting_period"] == "2024"
