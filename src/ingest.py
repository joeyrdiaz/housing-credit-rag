"""Turn raw PDFs and HTML into clean text and overlapping passages.

Usage: python -m src.ingest
Writes data/processed/docs.jsonl (one record per document) and data/processed/chunks.jsonl
(one record per passage). Both are gitignored because they contain full source text.
"""
import json
import re
import unicodedata

from . import config as C
from .download_data import raw_path
from .period import reporting_period

_WS = re.compile(r"\s+")
# split after . ? ! followed by space and a capital, digit, or quote; keeps "U.S." and "1.5%" intact
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“(])")
_ABBREV = ("U.S.", "No.", "Inc.", "Co.", "Corp.", "L.P.", "e.g.", "i.e.", "vs.", "Mr.", "Ms.", "Dr.", "St.", "approx.")


def normalize(text):
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u00ad", "").replace("\u2010", "-").replace("\u2011", "-")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # de hyphenate line breaks in PDFs
    return _WS.sub(" ", text).strip()


_BULLET = re.compile(r"\s*[•▪\uf0b7\uf0a7]\s*")


def split_sentences(text):
    parts = []
    for piece in _BULLET.split(text):
        parts.extend(_SENT.split(piece))
    out = []
    for p in parts:
        if out and out[-1].endswith(_ABBREV):
            out[-1] = out[-1] + " " + p
        else:
            out.append(p)
    return [s.strip() for s in out if s.strip()]


def pdf_pages(path):
    """Text per page. Uses poppler's pdftotext when installed (cleaner word spacing), else pypdf."""
    import shutil
    import subprocess
    if shutil.which("pdftotext"):
        out = subprocess.run(["pdftotext", "-enc", "UTF-8", str(path), "-"], capture_output=True, check=True).stdout
        pages = out.decode("utf-8", errors="ignore").split("\f")
        if pages and not pages[-1].strip():
            pages = pages[:-1]
        return [normalize(p) for p in pages]
    from pypdf import PdfReader
    reader = PdfReader(str(path))
    return [normalize(p.extract_text() or "") for p in reader.pages]


def html_text(raw, source_id=""):
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(raw, "html.parser")
    for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "ix:header"]):
        tag.decompose()
    for tag in soup.select('[style*="display:none"]'):
        tag.decompose()
    root = soup
    if source_id.startswith("census"):
        root = soup.find("main") or soup.find("article") or soup
    # table cells and block elements become separate lines so numbers do not glue together
    for br in root.find_all(["br", "p", "div", "tr", "li", "h1", "h2", "h3", "h4", "td"]):
        br.append(" \n")
    return normalize(root.get_text(" "))


def chunk_sentences(sentences, words=C.CHUNK_WORDS, overlap=C.CHUNK_OVERLAP):
    """Greedy sentence packing into windows of about `words` words with about `overlap` words carried over."""
    chunks, cur, n = [], [], 0
    for s in sentences:
        w = len(s.split())
        if cur and n + w > words:
            chunks.append(" ".join(cur))
            keep, kn = [], 0
            for prev in reversed(cur):
                kn += len(prev.split())
                if kn > overlap:
                    break
                keep.insert(0, prev)
            cur, n = keep, sum(len(x.split()) for x in keep)
        # very long "sentences" (tables) are cut into word windows
        if w > words * 2:
            toks = s.split()
            for i in range(0, len(toks), words):
                chunks.append(" ".join(toks[i:i + words]))
            cur, n = [], 0
            continue
        cur.append(s)
        n += w
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def build_chunks(docs):
    out = []
    for d in docs:
        units = d["pages"] if d.get("pages") else [d["text"]]
        k = 0
        for page_no, page in enumerate(units, start=1):
            for ch in chunk_sentences(split_sentences(page)):
                if len(ch.split()) < 8:
                    continue
                out.append(dict(chunk_id=f"{d['doc_id']}#{k:04d}", doc_id=d["doc_id"], page=page_no if d.get("pages") else None,
                                publisher=d["publisher"], title=d["title"],
                                reporting_period=reporting_period(d["doc_id"], d["title"]), text=ch))
                k += 1
    return out


def load_docs():
    docs = []
    for src in C.SOURCES:
        p = raw_path(src)
        if p is None:
            raise FileNotFoundError(f"{src['id']} missing from data/raw; run `make data` first")
        if p.suffix == ".pdf":
            pages = pdf_pages(p)
            docs.append(dict(doc_id=src["id"], publisher=src["publisher"], title=src["title"], url=src["url"],
                             pages=pages, text=" ".join(pages)))
        else:
            docs.append(dict(doc_id=src["id"], publisher=src["publisher"], title=src["title"], url=src["url"],
                             pages=None, text=html_text(p.read_bytes(), src["id"])))
    return docs


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    docs = load_docs()
    chunks = build_chunks(docs)
    write_jsonl(C.PROCESSED / "docs.jsonl", docs)
    write_jsonl(C.PROCESSED / "chunks.jsonl", chunks)
    for d in docs:
        n = sum(c["doc_id"] == d["doc_id"] for c in chunks)
        print(f"{d['doc_id']:<22} {len(d['text'].split()):>7} words {n:>5} passages")
    print(f"total passages: {len(chunks)}")
    write_manifest_csv(docs, chunks)


def write_manifest_csv(docs, chunks):
    """Small, committed record of exactly which public documents the corpus was built from."""
    import csv
    man_path = C.RAW / "manifest.json"
    man = json.loads(man_path.read_text()) if man_path.exists() else {}
    C.REPORTS.mkdir(parents=True, exist_ok=True)
    with open(C.REPORTS / "corpus_manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["doc_id", "publisher", "title", "url_used", "bytes", "sha256", "retrieved_utc", "words", "passages"])
        for d in docs:
            m = man.get(d["doc_id"], {})
            w.writerow([d["doc_id"], d["publisher"], d["title"], m.get("url_used", d["url"]), m.get("bytes", ""),
                        m.get("sha256", ""), m.get("retrieved_utc", ""), len(d["text"].split()),
                        sum(c["doc_id"] == d["doc_id"] for c in chunks)])


if __name__ == "__main__":
    main()
