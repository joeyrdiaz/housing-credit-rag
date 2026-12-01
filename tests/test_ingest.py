from src.ingest import build_chunks, chunk_sentences, html_text, normalize, split_sentences


def test_split_sentences_keeps_abbreviations_and_bullets():
    s = split_sentences("Findings • Prices rose in the U.S. last year. • Prices fell in 9 states. Done.")
    assert s == ["Findings", "Prices rose in the U.S. last year.", "Prices fell in 9 states.", "Done."]


def test_normalize_joins_hyphenated_line_breaks_and_whitespace():
    assert normalize("house-\nhold   income\n\n") == "household income"


def test_chunks_respect_size_and_overlap():
    sents = [f"Sentence number {i} has exactly seven words." for i in range(60)]
    ch = chunk_sentences(sents, words=50, overlap=14)
    assert all(len(c.split()) <= 56 for c in ch)
    # consecutive chunks share the overlap sentences
    assert ch[0].split(".")[-2].strip() in ch[1]


def test_html_text_drops_scripts_nav_and_hidden(fixdir):
    t = html_text((fixdir / "sample_page.html").read_bytes(), "census_test")
    assert "Median gross rent was $9,999 in 2031." in t
    assert "var x" not in t and "hidden text" not in t and "Menu" not in t
    assert "12" in t and "34" in t and "1234" not in t


def test_build_chunks_ids_and_pages():
    docs = [dict(doc_id="d1", publisher="P", title="T", pages=["One two three four five six seven eight nine.", "Ten eleven twelve thirteen fourteen fifteen sixteen seventeen."], text="")]
    ch = build_chunks(docs)
    assert [c["chunk_id"] for c in ch] == ["d1#0000", "d1#0001"]
    assert [c["page"] for c in ch] == [1, 2]
