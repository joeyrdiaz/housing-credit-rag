"""Scripted, polite downloads of every public source into data/raw (gitignored).

Usage: python -m src.download_data [--only id1,id2]
Writes data/raw/manifest.json with the URL actually used, size, SHA256, and retrieval time.
"""
import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

from . import config as C

_last = [0.0]


def _polite_get(url, timeout=120):
    wait = C.MIN_SECONDS_BETWEEN_REQUESTS - (time.time() - _last[0])
    if wait > 0:
        time.sleep(wait)
    req = urllib.request.Request(url, headers={"User-Agent": C.USER_AGENT, "Accept-Encoding": "identity"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read()
    finally:
        _last[0] = time.time()
    if b"Undeclared Automated Tool" in body[:4000]:
        raise urllib.error.HTTPError(url, 403, "SEC fair access refusal", None, None)
    return body


def raw_path(src):
    """Existing raw file for a source, whichever format it arrived in, else None."""
    for ext in ("pdf", "html"):
        p = C.RAW / f"{src['id']}.{ext}"
        if p.exists() and p.stat().st_size > 0:
            return p
    return None


def fetch(src, retries=2):
    cached = raw_path(src)
    if cached:
        return cached, "cached"
    urls = [src["url"]] + ([src["fallback"]] if src.get("fallback") else [])
    last = None
    for url in urls:
        for i in range(retries):
            try:
                body = _polite_get(url)
                ext = "pdf" if body[:5] == b"%PDF-" else "html"
                dest = C.RAW / f"{src['id']}.{ext}"
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(body)
                return dest, url
            except urllib.error.HTTPError as e:
                last = e
                print(f"  {src['id']}: HTTP {e.code} from {url}", file=sys.stderr)
                if e.code in (403, 404):
                    break  # do not hammer a refusal
            except Exception as e:  # network hiccup
                last = e
                time.sleep(3 * (i + 1))
    raise RuntimeError(f"could not download {src['id']}: {last}")


def sha256(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    a = ap.parse_args(argv)
    want = set(filter(None, a.only.split(",")))
    manifest_path = C.RAW / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    for src in C.SOURCES:
        if want and src["id"] not in want:
            continue
        dest, used = fetch(src)
        if used != "cached" or src["id"] not in manifest:
            manifest[src["id"]] = dict(file=dest.name, url_used=used, bytes=dest.stat().st_size,
                                       sha256=sha256(dest),
                                       retrieved_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        print(f"{src['id']:<22} {dest.stat().st_size/1e6:6.2f} MB  {manifest[src['id']]['url_used']}")
    manifest_path.write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
