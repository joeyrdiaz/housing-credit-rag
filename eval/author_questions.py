"""Hand written evaluation set. Run once to (re)write eval/questions.jsonl.

Each answerable item has a gold document, a gold span (an exact quote from the cleaned source text),
and one or more answer strings; an answer counts as correct if any of them appears in it.
Unanswerable items look like plausible questions about the same sources but the corpus does not
contain the fact (wrong period, wrong entity, near miss, or outside the corpus).
Questions were written by reading the sources, before any retriever was run on them.
"""
import json
from pathlib import Path

A = []  # (doc_id, question, answers, gold_span)
def a(doc, q, ans, span):
    A.append(dict(doc=doc, question=q, answers=ans if isinstance(ans, list) else [ans], span=span))

# FHFA quarterly 2025 Q4
D = "fhfa_hpi_2025q4"
a(D, "By how much did FHFA's house price index rise over the four quarters ending in Q4 2025?", "1.8 percent",
  "U.S. house prices rose 1.8 percent between the fourth quarter of 2024 and the fourth quarter of 2025")
a(D, "What was the quarter over quarter change in U.S. house prices in the fourth quarter of 2025?", "0.8 percent",
  "House prices for the fourth quarter of 2025 rose 0.8 percent compared to the third quarter of 2025")
a(D, "Which state led annual house price appreciation in FHFA's fourth quarter 2025 report?", "North Dakota",
  "The five states with the highest annual appreciation were 1) North Dakota, 6.4 percent")
a(D, "Which state saw the biggest house price drop in the year to Q4 2025?", "Florida",
  "Florida experienced the most significant price decline at 2.7 percent")
a(D, "Which large metro had the steepest annual home price decline as of the fourth quarter of 2025?", "Cape Coral",
  "The metropolitan area that experienced the most significant price decline was Cape Coral-Fort Myers, FL at 9.1 percent")
a(D, "How many of the 100 largest metro areas saw house prices rise in the year through Q4 2025?", "66",
  "House prices rose in 66 of the 100 largest metropolitan areas over the previous four quarters")
a(D, "Which census division had falling house prices over the year ending in the fourth quarter of 2025?", "Mountain",
  "The Mountain division recorded a 0.2 percent decline")
a(D, "How did FHFA's seasonally adjusted monthly index move in December 2025?", "0.1 percent",
  "FHFA’s seasonally adjusted monthly index for December rose 0.1 percent from November")
a(D, "Which metro had the largest annual house price gain in the year to Q4 2025?", "Allentown",
  "The annual price increase was the greatest in Allentown-Bethlehem-Easton, PA-NJ at 8.9 percent")

# FHFA quarterly 2026 Q1
D = "fhfa_hpi_2026q1"
a(D, "What was the year over year rise in U.S. house prices in the first quarter of 2026?", "1.7 percent",
  "U.S. house prices rose 1.7 percent between the first quarter of 2025 and the first quarter of 2026")
a(D, "Which state had the highest annual house price growth as of 2026 Q1?", "Illinois",
  "1) Illinois, 7.3 percent")
a(D, "Which metro area recorded the largest house price decline in FHFA's 2026 Q1 report?", "Austin",
  "The metropolitan area that experienced the most significant price decline was Austin-Round Rock-San Marcos, TX at 6.9 percent")
a(D, "Where was the annual house price increase greatest among large metros in the first quarter of 2026?", "Elgin",
  "The annual price increase was the greatest in Elgin, IL at 10.8 percent")
a(D, "Which state had the worst annual house price decline in the first quarter of 2026?", "Colorado",
  "Colorado experienced the most significant price decline at 2.4 percent")
a(D, "Which census division posted a price decline in the year to Q1 2026?", "West South Central",
  "The West South Central division recorded a 0.7 percent decline")
a(D, "How much did FHFA expand the coverage of its Expanded-Data HPI starting with the 2026 Q1 release?", ["over 400 areas", "400"],
  "Starting with this release, FHFA publishes the broadened Expanded-Data HPI with an increased coverage from 50 metropolitan areas to over 400 areas")

# FHFA quarterly 2026 Q2
D = "fhfa_hpi_2026q2"
a(D, "How much did house prices rise from Q2 2025 to Q2 2026?", "2.1 percent",
  "U.S. house prices rose 2.1 percent between the second quarter of 2025 and the second quarter of 2026")
a(D, "What was the quarterly house price change in the second quarter of 2026?", "0.3 percent",
  "House prices for the second quarter of 2026 rose 0.3 percent compared to the first quarter of 2026")
a(D, "Which state topped annual house price appreciation in the second quarter of 2026, and by how much?", ["8.3 percent"],
  "1) Alaska, 8.3 percent")
a(D, "Which state had the most significant price decline in the year to Q2 2026?", "New Mexico",
  "New Mexico experienced the most significant price decline at 1.2 percent")
a(D, "Which metro had the steepest annual house price decline in the second quarter 2026 report?", "Everett",
  "The metropolitan area that experienced the most significant price decline was Everett, WA at 3.7 percent")
a(D, "In how many of the 100 largest metros did prices rise over the four quarters to Q2 2026?", "76",
  "House prices rose in 76 of the 100 largest metropolitan areas over the previous four quarters")
a(D, "How strong was appreciation in the East North Central division over the year ending in 2026 Q2?", "4.5 percent",
  "The East North Central division recorded the strongest appreciation, posting a 4.5 percent increase from the second quarter of 2025 to the second quarter of 2026")

# FHFA quarterly 2026 Q3
D = "fhfa_hpi_2026q3"
a(D, "How much did U.S. house prices rise year over year in the third quarter of 2026?", "2.5 percent",
  "U.S. house prices rose 2.5 percent between the third quarter of 2025 and the third quarter of 2026")
a(D, "What was the quarter over quarter house price change in Q3 2026?", "0.7 percent",
  "House prices for the third quarter of 2026 rose 0.7 percent compared to the second quarter of 2026")
a(D, "How did FHFA's seasonally adjusted monthly index change in September 2026?", "unchanged",
  "FHFA’s seasonally adjusted monthly index for September remained unchanged from August")
a(D, "In how many states did house prices rise between Q3 2025 and Q3 2026?", "48",
  "House prices rose in 48 states between the third quarter of 2025 and the third quarter of 2026")
a(D, "What happened to house prices in the District of Columbia in the year to the third quarter of 2026?", "4.2 percent",
  "District of Columbia recorded a 4.2 percent price decline")
a(D, "Which metro area had the greatest annual price increase in FHFA's 2026 Q3 report?", "Greensboro",
  "The annual price increase was the greatest in Greensboro-High Point, NC, at 8.9 percent")
a(D, "Which metro saw the sharpest house price decline in the year through Q3 2026?", "Washington, DC-MD",
  "The metropolitan area that experienced the most significant price decline was Washington, DC-MD at 4.9 percent")
a(D, "Which census division had the strongest house price appreciation in the year to Q3 2026?", "Middle Atlantic",
  "The Middle Atlantic division recorded the strongest appreciation, posting a 4.9 percent increase")
a(D, "When will FHFA publish the quarterly HPI report covering the fourth quarter of 2026?", "February 23, 2027",
  "the next quarterly report (including data for the fourth quarter of 2026 and monthly data for December 2026) on February 23, 2027")

# FHFA monthly
D = "fhfa_hpi_m_2026_09"
a(D, "What was the monthly change in the FHFA house price index for July 2026?", "0.3 percent",
  "U.S. house prices rose nationwide in July, up 0.3 percent from the previous month")
a(D, "How much did house prices rise in the twelve months to July 2026?", "2.6 percent",
  "House prices rose 2.6 percent from July 2025 to July 2026")
a(D, "Which census division had the largest 12 month price gain in the July 2026 monthly data?", "Middle Atlantic",
  "The 12-month changes ranged from +0.6 percent in the Mountain division to +6.3 percent in the Middle Atlantic division")
D = "fhfa_hpi_m_2026_10"
a(D, "What was the twelve month house price change through August 2026?", "2.4 percent",
  "House prices rose 2.4 percent from August 2025 to August 2026")
a(D, "What was July 2026's monthly house price change revised to in the August release?", "0.2 percent",
  "The previously reported 0.3 percent price increase in July was revised down to 0.2 percent")
a(D, "Which census division had the weakest monthly house price change in August 2026?", "New England",
  "seasonally adjusted monthly home price changes ranged from -0.8 percent in the New England division to +2.1 percent in the East South Central division")
a(D, "How many home sales and refinance transactions does the FHFA HPI draw on?", "100 million",
  "Drawing on information from over 100 million home sales and refinance transactions")
a(D, "What data does the flagship FHFA HPI use?", "purchase-only data from Fannie Mae and Freddie Mac",
  "The flagship FHFA HPI uses seasonally adjusted, purchase-only data from Fannie Mae and Freddie Mac")
a(D, "How much funding do the government sponsored enterprises regulated by FHFA provide to mortgage markets?", "8.7 trillion",
  "These government-sponsored enterprises provide more than $8.7 trillion in funding")

# Census ACS 2024 release
D = "census_acs1y_2024"
a(D, "What were median monthly owner costs for U.S. homeowners with a mortgage in 2024?", "2,035",
  "The median monthly owner costs for U.S. homeowners with a mortgage increased to $2,035 in 2024")
a(D, "What share of income did householders with a mortgage spend on owner costs in 2024?", "21.4%",
  "the median percentage of income householders with a mortgage spent on these costs was 21.4%")
a(D, "What was the median gross rent in the U.S. in 2024 according to the ACS?", "1,487",
  "increased 2.7% from $1,448 in 2023 (adjusted for inflation) to $1,487 in 2024")
a(D, "What median share of income went to rent in 2024?", "31%",
  "the median percentage of income going towards rent did not increase in 2024, staying at 31%")
a(D, "About how many owned homes were held free and clear in 2024?", "35 million",
  "There were about 900,000 more owned homes paid off in 2024 (about 35 million total)")
a(D, "What was the median monthly condo or HOA fee in 2024?", "135",
  "the monthly median condo or HOA fee in 2024 was $135")
a(D, "Which state had the highest share of homeowners paying condo or HOA fees in 2024?", "Nevada",
  "Nevada (51%), Florida (44%), and Arizona (45%) had the highest proportions of homeowners")
a(D, "What was the median household income in the District of Columbia in 2024?", "109,707",
  "The District of Columbia’s median household income ($109,707) was the highest in the nation")
a(D, "What share of owned homes had a monthly mortgage payment in 2024?", "59.7%",
  "More than half of owned homes (59.7%) had a monthly mortgage payment in 2024")
a(D, "How much did median monthly owner costs rise from 2023 to 2024?", "3.8%",
  "Median monthly owner costs increased 3.8% from 2023 to 2024")

# Census ACS 2025 release
D = "census_acs1y_2025"
a(D, "What share of California households owned or leased an electric vehicle in 2025?", "14%",
  "California had the largest share of households (about 14%) that owned or leased electric vehicles (EVs)")
a(D, "What was the national share of households with an EV in the 2025 ACS?", "5.5%",
  "more than twice as many as the national estimate (5.5%)")
a(D, "Which county led the nation in household EV adoption in 2025?", "Santa Clara",
  "Santa Clara County in California led the nation with about 24% of households reporting having an EV")
a(D, "What share of homes relied on septic tanks according to the 2025 ACS?", "19.2%",
  "Nearly 80% of homes were connected to a public sewer, while 19.2% had septic tanks")
a(D, "How likely were mobile homes to be connected to septic tanks in 2025?", "49.9%",
  "Mobile homes were more likely to be connected to septic tanks (49.9%)")

# CRS on ACS 2024 cost burdens
D = "crs_cost_burden_2024"
a(D, "What share of renter households were housing cost burdened in 2024?", "49.4%",
  "nearly half (49.4%) of all renter households")
a(D, "What share of owner households were cost burdened in 2024?", "23.9%",
  "nearly a quarter (23.9%) of owner households were housing cost burdened in 2024")
a(D, "What share of renter households were severely cost burdened in 2024?", "26.2%",
  "More than a quarter (26.2%) of renter households were severely cost burdened")
a(D, "Among renters earning under $30,000, what share faced severe housing cost burden in 2024?", "67.3%",
  "67.3% of renter households and 57.1% of owner households faced severe housing cost burden")
a(D, "How many renter households were cost burdened in 2024?", "22.7 million",
  "In 2024, 22.7 million renter households (49.4%) and 20.7 million owner households (23.9%) experienced housing cost burdens")
a(D, "What rent cap did the Brooke Amendment set for public housing residents?", "25%",
  "capped the amount of rent a resident of public housing would be required to pay at 25% of household income")
a(D, "What old rule of thumb do the housing cost burden standards come from?", "a week’s wages for a month’s rent",
  "a late 1800s/early 1900s concept of “a week’s wages for a month’s rent,”")

# CFPB Consumer Response 2025
D = "cfpb_cr_2025"
a(D, "How many complaints did the CFPB receive in 2025?", "6,635,400",
  "6,635,400 complaints the CFPB received in 2025")
a(D, "What share of 2025 complaints did the CFPB send to companies for review?", "90%",
  "it sent approximately 5,984,100 (or 90%) to companies for review and response")
a(D, "How many complaints did the CFPB receive in 2019?", "352,400",
  "In 2019, the CFPB received approximately 352,400 complaints")
a(D, "What share of complaints in 2025 were about credit or consumer reporting?", "88%",
  "which accounted for 88% of those received")
a(D, "How many mortgage complaints did the CFPB receive in 2025?", "30,400",
  "The CFPB received approximately 30,400 mortgage complaints in 2025")
a(D, "How much did VA mortgage complaints rise in 2025 relative to the prior two years?", "36%",
  "The monthly average for VA mortgage complaints increased 36%")
a(D, "How many credit card complaints did the CFPB receive in 2025?", "114,100",
  "The CFPB received approximately 114,100 credit card complaints in 2025")
a(D, "In 2025, what share of credit card complaints did companies close with monetary relief?", "12%",
  "Companies closed 63% of complaints with an explanation, 12% with monetary relief, and 19% with non-monetary relief")
a(D, "How many debt collection complaints were submitted to the CFPB in 2025?", "387,400",
  "The CFPB received approximately 387,400 debt collection complaints in 2025")
a(D, "What share of student loan complaints sent to companies in 2025 got a response?", "69%",
  "Companies responded to 69% of student loan complaints sent to them for review and response")
a(D, "How many vehicle loan or lease complaints did the CFPB receive in 2025?", "28,500",
  "The CFPB received approximately 28,500 vehicle loan or lease complaints in 2025")
a(D, "To how many companies did the CFPB send complaints in 2025?", "4,000",
  "In 2025, the CFPB sent complaints to more than 4,000 companies for review and response")
a(D, "How many 2025 complaints received an administrative response from companies?", "540,800",
  "Companies provided administrative responses to approximately 540,800 complaints")

# CFPB Consumer Response 2024
D = "cfpb_cr_2024"
a(D, "How many complaints did the CFPB receive in 2024?", "3,187,900",
  "In 2024, the CFPB received approximately 3,187,900 complaints")
a(D, "What share of all complaints received in 2024 concerned credit or consumer reporting?", "85%",
  "which accounted for 85% of all complaints received")
a(D, "How many mortgage complaints did the CFPB receive in 2024?", "26,100",
  "The CFPB received approximately 26,100 mortgage complaints in 2024")
a(D, "How many credit card complaints were filed with the CFPB in 2024?", "92,100",
  "The CFPB received approximately 92,100 credit card complaints in 2024")
a(D, "In 2024, what share of credit card complaints were closed with monetary relief?", "13%",
  "Companies closed 58% of complaints with an explanation, 13% with monetary relief, and 25% with non-monetary relief")
a(D, "How many debt collection complaints did the CFPB receive in 2024?", "207,800",
  "The CFPB received approximately 207,800 debt collection complaints in 2024")
a(D, "How many student loan complaints did the CFPB get in 2024?", "16,700",
  "The CFPB received approximately 16,700 student loan complaints in 2024")
a(D, "How many checking or savings complaints did the CFPB receive in 2024?", "67,900",
  "The CFPB received approximately 67,900 checking or savings complaints in 2024")
a(D, "How many payday loan complaints were received in 2024?", "2,400",
  "The CFPB received approximately 2,400 payday loan complaints in 2024")
a(D, "How many telephone calls per month did the CFPB receive on average in 2024?", "51,000",
  "In 2024, on average, the CFPB received more than 51,000 telephone calls per month")
a(D, "What share of complaints were submitted through the CFPB website in 2024?", "98%",
  "Consumers submitted 98% of complaints by visiting the CFPB’s website")
a(D, "In how many languages does the CFPB serve consumers?", "180",
  "The CFPB provides services to consumers in more than 180 languages")

# CFPB credit card market report 2025
D = "cfpb_card_2025"
a(D, "What was total purchase volume on consumer credit cards in 2024?", "3.6 trillion",
  "Purchase volume on consumer credit cards increased to $3.6 trillion in 2024")
a(D, "What was the average monthly credit card balance per cardholder in 2024?", "5,300",
  "The average monthly credit card balance per cardholder increased to about $5,300 in 2024")
a(D, "What was the average APR on general purpose credit cards in 2024?", "25.2 percent",
  "the average annual percentage rate (APR) reached 25.2 percent for general purpose cards and 31.3 percent for private label credit cards")
a(D, "What was the average APR for new general purpose card accounts opened in 2024?", "27.5 percent",
  "Average APR for new general purpose accounts opened in 2024 was 27.5 percent")
a(D, "What share of general purpose cardholders made only the minimum payment in 2024?", "15 percent",
  "About 15 percent of general purpose cardholders made only the minimum payment")
a(D, "How much interest were credit card consumers charged in 2024?", "160 billion",
  "In 2024, consumers were assessed $160 billion in interest charges")
a(D, "How much did consumers pay in credit card fees in 2024?", "31.3 billion",
  "consumers paid $31.3 billion in fees")
a(D, "What share of general purpose card accounts are cash back cards?", "36 percent",
  "increasing from 28 percent to 36 percent of accounts")
a(D, "How much purchase volume was on cards with a zero percent introductory APR in 2024?", "899 billion",
  "Credit cards with a zero percent introductory APR promotion in 2024 represented $899 billion in purchase volume")
a(D, "What was the year end 2024 delinquency rate for private label credit cards?", "3.8 percent",
  "delinquency rates for both general purpose and private label cards were 3.0 and 3.8 percent, respectively")
a(D, "What share of below prime credit card balances is held by issuers with under $100 billion in assets?", "56 percent",
  "About 56 percent of below-prime balances are held by issuers with less than $100 billion in assets")
a(D, "How many American consumers use credit cards according to the CFPB's 2025 card market report?", "208 million",
  "Credit cards are instrumental to the financial lives of 208 million American consumers")

# Invitation Homes 10-K FY2025
D = "sec_invh_10k_2025"
a(D, "How many homes for lease did Invitation Homes wholly own at the end of 2025?", "86,192",
  "As of December 31, 2025, we wholly own 86,192 homes for lease")
a(D, "How many homes does Invitation Homes manage for third parties?", "15,866",
  "provide professional third-party property and asset management services for an additional 15,866 homes")
a(D, "How many full time associates did Invitation Homes have at year end 2025?", "1,725",
  "As of December 31, 2025, we had 1,725 dedicated full-time associates")
a(D, "When did Invitation Homes acquire ResiBuilt?", "January 14, 2026",
  "On January 14, 2026, we acquired ResiBuilt Homes, LLC")
a(D, "How many holders of record of Invitation Homes common stock were there in February 2026?", "41",
  "As of February 18, 2026, there were 41 holders of record")
a(D, "How many homes were in Invitation Homes' Same Store portfolio at the end of 2025?", "76,819",
  "As of December 31, 2025, our Same Store portfolio consisted of 76,819 single-family rental homes")
a(D, "What were Invitation Homes' total revenues in 2025?", "2,729.3 million",
  "total revenues were $2,729.3 million and $2,618.9 million, respectively")
a(D, "What was average occupancy for Invitation Homes' total portfolio in 2025?", "95.0%",
  "Average occupancy for the years ended December 31, 2025 and 2024 for the total portfolio was 95.0% and 95.8%, respectively")
a(D, "What was the average monthly rent per occupied home across Invitation Homes' total portfolio in 2025?", "2,439",
  "Average monthly rent per occupied home for the total portfolio for the years ended December 31, 2025 and 2024 was $2,439 and $2,387, respectively")
a(D, "What was the annual turnover rate in Invitation Homes' Same Store portfolio in 2025?", "22.8%",
  "The annual turnover rate for the Same Store portfolio was 22.8%")
a(D, "On average, how many days did a Same Store home sit empty between residents in 2025?", "47",
  "a home remained unoccupied on average for 47 and 40 days between residents")
a(D, "What was renewal lease net effective rent growth for Invitation Homes in 2025?", "4.6%",
  "Renewal lease net effective rental rate growth for the total portfolio averaged 4.6% and 4.9%")
a(D, "What net debt to Adjusted EBITDAre ratio does Invitation Homes target?", "5.5 to 6.0",
  "a target net debt of approximately 5.5 to 6.0 times trailing twelve months Adjusted EBITDAre")
a(D, "Which hurricanes affected Invitation Homes properties in 2024?", "Helene",
  "were impacted by Hurricanes Beryl, Debby, Helene, and Milton")
a(D, "How many homes did Invitation Homes sell in 2025?", "1,356",
  "we acquired 2,410 and 2,072 homes, respectively, and sold 1,356 and 1,501 homes, respectively")
a(D, "What was the estimated purchase price for ResiBuilt?", "100,000",
  "we acquired ResiBuilt for a total estimated purchase price of $100,000")

U = []  # (question, reason)
def u(q, reason):
    U.append(dict(question=q, reason=reason))

u("How much did U.S. house prices rise year over year in the fourth quarter of 2026 according to FHFA?", "wrong_period")
u("What was FHFA's seasonally adjusted monthly house price change for October 2026?", "wrong_period")
u("What was the national median gross rent in the 2025 ACS 1 year estimates?", "wrong_period")
u("How many complaints did the CFPB receive in 2026?", "wrong_period")
u("What was Invitation Homes' average occupancy in 2026?", "wrong_period")
u("How many mortgage complaints did the CFPB receive in 2023?", "wrong_period")
u("What share of renter households were cost burdened in 2025?", "wrong_period")
u("What was the average APR on general purpose credit cards in 2025?", "wrong_period")
u("Which state had the highest annual house price appreciation between the third quarter of 2024 and the third quarter of 2025?", "wrong_period")
u("How many homes for lease did American Homes 4 Rent own at the end of 2025?", "wrong_entity")
u("What was Rocket Companies' total mortgage origination volume in 2025?", "wrong_entity")
u("How many full time employees did Fannie Mae have at the end of 2025?", "wrong_entity")
u("What was Progress Residential's average occupancy in 2025?", "wrong_entity")
u("How many credit card complaints did the CFPB receive about Capital One in 2025?", "wrong_entity")
u("What was the average monthly rent in Tricon Residential's portfolio in 2025?", "wrong_entity")
u("What is the 2027 conforming loan limit for a one unit property?", "out_of_corpus")
u("What was the average 30 year fixed mortgage rate in October 2026?", "out_of_corpus")
u("What was the U.S. homeownership rate in 2024 according to the ACS?", "out_of_corpus")
u("What was the national rental vacancy rate in 2024?", "out_of_corpus")
u("How many FHA insured mortgages were originated in 2025?", "out_of_corpus")
u("What was the serious delinquency rate on Fannie Mae single family loans in 2025?", "out_of_corpus")
u("What was the total outstanding balance of U.S. student loans in 2025?", "out_of_corpus")
u("What is the CFPB's budget for fiscal year 2026?", "out_of_corpus")
u("What was Zillow's observed rent index for Austin in 2026?", "out_of_corpus")
u("What was the national median household income in 2024 according to the ACS?", "near_miss")
u("What was the national poverty rate in 2024?", "near_miss")
u("What were median monthly owner costs for homeowners without a mortgage in 2024?", "near_miss")
u("What share of Texas households had an electric vehicle in 2025?", "near_miss")
u("What was the median home sale price in the Austin metro area in 2026?", "near_miss")
u("How many complaints about buy now, pay later loans did the CFPB receive in 2025?", "near_miss")
u("What was the average credit score of Invitation Homes' new residents in 2025?", "near_miss")
u("What share of renter households in Texas were cost burdened in 2024?", "near_miss")
u("What was the general purpose credit card delinquency rate at the end of 2025?", "wrong_period")
u("What was Invitation Homes' Same Store NOI growth in 2026?", "wrong_period")
u("What was the median gross rent in California in 2024?", "near_miss")


def main():
    rows = []
    for i, x in enumerate(A):
        rows.append(dict(qid=f"A{i:03d}", question=x["question"], answerable=True, gold_doc=x["doc"],
                         gold_span=x["span"], answers=x["answers"], reason=None))
    for i, x in enumerate(U):
        rows.append(dict(qid=f"U{i:03d}", question=x["question"], answerable=False, gold_doc=None,
                         gold_span=None, answers=[], reason=x["reason"]))
    out = Path(__file__).with_name("questions.jsonl")
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(A)} answerable, {len(U)} unanswerable -> {out}")


if __name__ == "__main__":
    main()
