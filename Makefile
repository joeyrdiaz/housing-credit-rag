PY ?= python

.PHONY: setup setup-models data corpus eval eval-lite cost ask fixture test all clean

setup:           ## core requirements (BM25, extractive answerer, tests)
	$(PY) -m pip install -r requirements.txt

setup-models:    ## optional local models: dense retrieval and flan-t5-base (CPU, about 1 GB, free)
	$(PY) -m pip install -r requirements-local-models.txt

data:            ## download the 13 public documents (about 36 MB) into data/raw
	$(PY) -m src.download_data

corpus:          ## clean text and overlapping passages into data/processed
	$(PY) -m src.ingest

eval:            ## full evaluation with dense retrieval and the local generator, writes reports/
	$(PY) -m src.evaluate --t5

eval-lite:       ## evaluation without any model download (BM25 and TF-IDF only)
	$(PY) -m src.evaluate --no-dense

cost:            ## what a hosted LLM answerer would cost for one eval run (no calls made)
	$(PY) -m src.cost_estimate

ask:             ## make ask Q="How many mortgage complaints did the CFPB receive in 2025?"
	$(PY) -m src.ask "$(Q)"

fixture:         ## regenerate the synthetic test fixture
	$(PY) -m src.make_fixture

test:
	$(PY) -m pytest -q

all: data corpus eval cost

clean:
	rm -rf data/processed
