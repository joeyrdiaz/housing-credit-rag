import urllib.error

import pytest

from src import config as C
from src import download_data as D


def test_cached_file_is_used_without_network(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "RAW", tmp_path)
    (tmp_path / "x.pdf").write_bytes(b"%PDF-1.4 cached")
    monkeypatch.setattr(D, "_polite_get", lambda url: pytest.fail("network used"))
    p, used = D.fetch(dict(id="x", kind="pdf", url="https://example.invalid/x"))
    assert used == "cached" and p.name == "x.pdf"


def test_sec_refusal_falls_back_to_issuer_copy(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "RAW", tmp_path)
    calls = []

    def fake(url):
        calls.append(url)
        if "sec.gov" in url:
            raise urllib.error.HTTPError(url, 403, "refused", None, None)
        return b"%PDF-1.7 issuer copy"
    monkeypatch.setattr(D, "_polite_get", fake)
    p, used = D.fetch(dict(id="f", kind="html", url="https://www.sec.gov/a.htm", fallback="https://issuer.example/a.pdf"))
    assert used == "https://issuer.example/a.pdf"
    assert p.suffix == ".pdf"  # format is sniffed from the bytes
    assert calls == ["https://www.sec.gov/a.htm", "https://issuer.example/a.pdf"]  # no retry hammering after 403


def test_user_agent_declares_a_contact():
    assert "@" in C.USER_AGENT and "Joey Diaz" in C.USER_AGENT
    assert C.MIN_SECONDS_BETWEEN_REQUESTS >= 0.1  # SEC limit is 10 requests per second
