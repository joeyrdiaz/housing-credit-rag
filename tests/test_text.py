from src.text import anchors, raw_tokens, tokens


def test_quarter_forms_normalize_to_the_same_tokens():
    assert raw_tokens("Q4 2025") == ["fourth", "quarter", "2025"]
    assert raw_tokens("2025Q4") == ["2025", "fourth", "quarter"]
    assert set(raw_tokens("the fourth quarter of 2025")) >= {"fourth", "quarter", "2025"}


def test_numbers_keep_commas_and_decimals():
    assert "6,635,400" in raw_tokens("received 6,635,400 complaints")
    assert "2.5" in raw_tokens("rose 2.5 percent.")


def test_tokens_drop_stopwords_and_stem_plurals():
    t = tokens("How many complaints did the CFPB receive?")
    assert "how" not in t and "the" not in t
    assert "complaint" in t


def test_anchors_pick_years_months_quarters_and_names():
    a = anchors("What was Invitation Homes' average occupancy in 2026?")
    assert {"2026", "invitation"} <= a
    assert "what" not in a
    assert {"august", "2026"} <= anchors("What was the price change through August 2026?")
    assert "third" in anchors("How much did prices rise in Q3 2026?")
    assert "u.s" not in anchors("What were costs for U.S. homeowners in 2024?")


def test_hyphenated_names_split():
    assert {"expanded", "data"} <= anchors("What is the Expanded-Data HPI coverage in 2026?")
