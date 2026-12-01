"""Paths, corpus sources, and evaluation settings. Everything here is public and needs no key."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
EVAL = ROOT / "eval"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
SEED = 42

# SEC asks automated tools to declare who they are and to stay under 10 requests per second.
# We declare a contact and sleep between every request to any host (about 1 request per second).
USER_AGENT = "Joey Diaz portfolio research joeyrdiaz@users.noreply.github.com"
MIN_SECONDS_BETWEEN_REQUESTS = 1.0

# Each source: id, publisher, title, kind (pdf or html), url, optional fallback url, license note.
# SEC filings try EDGAR first; if EDGAR refuses (it returned HTTP 403 to the build machine on
# 2026-12-01), the downloader uses the PDF of the same filing that the issuer links from its investor
# relations site (invh.com, SEC filings, Form 10-K filed 2026-02-19).
SOURCES = [
    # FHFA House Price Index reports (U.S. Government work)
    dict(id="fhfa_hpi_2025q4", publisher="FHFA", title="FHFA House Price Index quarterly report, 2025 Q4",
         kind="pdf", url="https://www.fhfa.gov/document/d/hpi/fhfa-house-price-index-report-2025q4"),
    dict(id="fhfa_hpi_2026q1", publisher="FHFA", title="FHFA House Price Index quarterly report, 2026 Q1",
         kind="pdf", url="https://www.fhfa.gov/document/d/hpi/fhfa-house-price-index-report-2026q1"),
    dict(id="fhfa_hpi_2026q2", publisher="FHFA", title="FHFA House Price Index quarterly report, 2026 Q2",
         kind="pdf", url="https://www.fhfa.gov/document/d/hpi/fhfa-house-price-index-report-2026q2"),
    dict(id="fhfa_hpi_2026q3", publisher="FHFA", title="FHFA House Price Index quarterly report, 2026 Q3",
         kind="pdf", url="https://www.fhfa.gov/document/d/hpi/fhfa-house-price-index-report-2026q3"),
    dict(id="fhfa_hpi_m_2026_09", publisher="FHFA", title="FHFA HPI monthly report, data through July 2026 (released September 29, 2026)",
         kind="pdf", url="https://www.fhfa.gov/document/d/hpi/fhfa-hpi-monthly-september-2026"),
    dict(id="fhfa_hpi_m_2026_10", publisher="FHFA", title="FHFA HPI monthly report, data through August 2026 (released October 27, 2026)",
         kind="pdf", url="https://www.fhfa.gov/document/d/hpi/fhfa-hpi-monthly-october-2026"),
    # Census ACS releases (U.S. Government work)
    dict(id="census_acs1y_2024", publisher="Census", title="Census Bureau press release on 2024 ACS 1 year estimates",
         kind="html", url="https://www.census.gov/newsroom/press-releases/2025/acs-1-year-estimates.html"),
    dict(id="census_acs1y_2025", publisher="Census", title="Census Bureau press release on 2025 ACS 1 year estimates",
         kind="html", url="https://www.census.gov/newsroom/press-releases/2026/acs-1-year-estimates.html"),
    dict(id="crs_cost_burden_2024", publisher="CRS", title="CRS R48945, Housing Cost Burdens in 2024: In Brief (ACS 2024 PUMS)",
         kind="pdf", url="https://www.congress.gov/crs_external_products/R/PDF/R48945/R48945.3.pdf"),
    # CFPB reports (U.S. Government work)
    dict(id="cfpb_cr_2024", publisher="CFPB", title="CFPB Consumer Response Annual Report, 2024",
         kind="pdf", url="https://files.consumerfinance.gov/f/documents/cfpb_cr-annual-report_2025-05.pdf"),
    dict(id="cfpb_cr_2025", publisher="CFPB", title="CFPB Consumer Response Annual Report, 2025",
         kind="pdf", url="https://files.consumerfinance.gov/f/documents/cfpb_2025-cr-annual-report_2026-03.pdf"),
    dict(id="cfpb_card_2025", publisher="CFPB", title="CFPB Consumer Credit Card Market Report, 2025",
         kind="pdf", url="https://files.consumerfinance.gov/f/documents/cfpb_consumer-credit-card-market-report_2025.pdf"),
    # SEC filing of a single family rental REIT (public filing; text is not redistributed)
    dict(id="sec_invh_10k_2025", publisher="SEC filing", title="Invitation Homes Inc. Form 10-K for fiscal year 2025",
         kind="html",
         url="https://www.sec.gov/Archives/edgar/data/1687229/000168722926000016/invh-20251231.htm",
         fallback="https://d18rn0p25nwr6d.cloudfront.net/CIK-0001687229/78184bbd-f77f-4587-9adb-0fcdbe950fb3.pdf"),
]

# chunking
CHUNK_WORDS = 120
CHUNK_OVERLAP = 30

# evaluation
KS = (1, 3, 5, 10)
TOP_K_CONTEXT = 5          # passages handed to the answerer
DEV_FRACTION = 0.4         # share of questions used to tune the refusal threshold; the rest is held out
