"""Reporting period metadata and publication stamp handling for the period anchor check.

The anchor check asks whether the year, quarter, or month named in a question is supported by a
passage. Matching against raw text lets a publication or data currency date count as a period, for
example "As of March 2, 2026" in the 2025 CFPB Consumer Response report. This module gives every
passage a reporting period taken from its source document, and removes publication stamp dates from
the text before period terms are read from it.
"""
import re

from .text import MONTHS, ORDINAL_Q, raw_tokens

# Reporting period of each source document: the period the document reports on, not the date it was
# published. Quarterly FHFA reports also carry the monthly index for the last month of the quarter.
# The 2025 CFPB credit card market report (published December 2025) reports card market data for 2024.
REPORTING_PERIODS = {
    "fhfa_hpi_2025q4": "2025 Q4 and December 2025",
    "fhfa_hpi_2026q1": "2026 Q1 and March 2026",
    "fhfa_hpi_2026q2": "2026 Q2 and June 2026",
    "fhfa_hpi_2026q3": "2026 Q3 and September 2026",
    "fhfa_hpi_m_2026_09": "July 2026",
    "fhfa_hpi_m_2026_10": "August 2026",
    "census_acs1y_2024": "2024",
    "census_acs1y_2025": "2025",
    "crs_cost_burden_2024": "2024",
    "cfpb_cr_2024": "2024",
    "cfpb_cr_2025": "2025",
    "cfpb_card_2025": "2024",
    "sec_invh_10k_2025": "fiscal year 2025",
}

_MONTH = r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
_DATE = rf"(?:{_MONTH}\s+\d{{1,2}},?\s+\d{{4}}|{_MONTH}\s+\d{{4}}|\d{{4}})"
_WEEKDAY = r"(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday),?\s*"

# Publication stamp phrasing. Each pattern removes the stamp and the date that follows it.
STAMP_PATTERNS = [
    # "For Immediate Release February 24, 2026", "For Immediate Release: Thursday, October 29, 2026"
    rf"\bfor immediate release\b\s*:?\s*(?:{_WEEKDAY})?(?:{_DATE})?",
    # "Released on October 27, 2026", "will be released on November 24, 2026", "(released September 29, 2026)"
    rf"\breleased(?:\s+on)?\s+{_DATE}",
    rf"\bpublished(?:\s+(?:on|in))?\s+{_DATE}",
    rf"\bupdated(?:\s+(?:on|in))?\s+{_DATE}",
    # "Complaint data in this report are current as of March 2, 2026"
    rf"\bcurrent as of\s+{_DATE}",
    # news release headers: "September 11, 2025 Press Release Number: CB25-147", a Census release date line such as "11, 2025" before its opening sentence
    rf"\b{_MONTH}\s+\d{{1,2}},\s+\d{{4}}\s+press release number",
]
_STAMP = re.compile("|".join(f"(?:{p})" for p in STAMP_PATTERNS), re.I)
_RELEASED_PAREN = re.compile(r"\(released[^)]*\)", re.I)
# "As of March 2, 2026, 0.03% of complaints were pending ...": a data currency date that says how
# many items were still open when the report was prepared, not the period the data describes.
_AS_OF_STATUS = re.compile(rf"\bas of\s+{_DATE}(?=(?:[^.]|\.\d){{0,160}}\bpending\b)", re.I)


def is_period_anchor(a):
    """True for anchors that name a time period: four digit years, month names, quarter ordinals."""
    return bool(re.fullmatch(r"(19|20)\d{2}", a)) or a in MONTHS or a in ORDINAL_Q


def period_terms(text):
    """Year, month, and quarter ordinal terms in a piece of text, normalized like the anchors."""
    return {t for t in raw_tokens(text) if is_period_anchor(t)}


def reporting_period(doc_id, title=""):
    """Reporting period label for a document. Documents not in the table (such as the synthetic test
    corpus) fall back to their title with any "(released ...)" note removed."""
    if doc_id in REPORTING_PERIODS:
        return REPORTING_PERIODS[doc_id]
    return _RELEASED_PAREN.sub(" ", title).strip()


def strip_publication_stamps(text):
    """Blank out publication stamp phrases and the dates attached to them."""
    return _AS_OF_STATUS.sub(" ", _STAMP.sub(" ", text))


def passage_period_terms(passage, scope_text):
    """Period terms a passage can support: its reporting period metadata, plus period terms in
    scope_text after publication stamps are removed. The document title is not read as text here,
    because titles can carry a release month or an edition year instead of the reporting period."""
    label = passage.get("reporting_period") or reporting_period(passage["doc_id"], passage.get("title", ""))
    return period_terms(label) | period_terms(strip_publication_stamps(scope_text))
