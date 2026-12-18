from pathlib import Path

import pytest

SAMPLE_CSV_PATH = Path(__file__).parent / "fixtures" / "returns.csv"


@pytest.fixture
def sample_csv_bytes() -> bytes:
    return SAMPLE_CSV_PATH.read_bytes()
