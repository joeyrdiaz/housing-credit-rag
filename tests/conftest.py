import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FIX = ROOT / "tests" / "fixtures"


def _read(name):
    return [json.loads(line) for line in open(FIX / name) if line.strip()]


@pytest.fixture
def chunks():
    return _read("chunks.jsonl")


@pytest.fixture
def questions():
    return _read("questions.jsonl")


@pytest.fixture
def fixdir():
    return FIX
