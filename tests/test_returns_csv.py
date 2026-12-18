import pytest

from portfolio_api.returns_csv import InvalidReturnsFile, TooManyAssets, parse_returns


def to_csv_bytes(text: str) -> bytes:
    return text.strip().encode()


def test_parses_sample_file(sample_csv_bytes):
    returns = parse_returns(sample_csv_bytes)

    assert returns.shape == (501, 12)
    assert returns.columns[0] == "SPY US Equity"
    assert returns.index.min().date().isoformat() == "2023-05-16"


def test_drops_rows_without_any_return():
    returns = parse_returns(
        to_csv_bytes(
            """
,A,B
2024-01-01,,
2024-01-02,0.01,0.02
2024-01-03,0.0,-0.01
"""
        )
    )

    assert list(returns.index.strftime("%Y-%m-%d")) == ["2024-01-02", "2024-01-03"]


def test_keeps_zero_returns():
    returns = parse_returns(to_csv_bytes(",A,B\n2024-01-02,0,0\n2024-01-03,0,0.01"))

    assert returns.loc["2024-01-02"].tolist() == [0.0, 0.0]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (",A,B\n2024-01-02,0.01,\n2024-01-03,0.01,0.02", "some returns missing"),
        (",A,B\n2024-01-02,0.01,abc\n2024-01-03,0.01,0.02", "must be a number"),
        (",A,B\n2024-01-02,0.01,inf\n2024-01-03,0.01,0.02", "must be finite"),
        (",A,A\n2024-01-02,0.01,0.02\n2024-01-03,0.01,0.02", "must not repeat"),
        (",A,\n2024-01-02,0.01,0.02\n2024-01-03,0.01,0.02", "needs a name"),
        (",A,B\n2024-01-02,0.01,0.02\n2024-01-02,0.01,0.02", "Dates must not repeat"),
        (",A,B\nnot-a-date,0.01,0.02\n2024-01-03,0.01,0.02", "valid date"),
        (",A,B\n2024-01-02,0.01,0.02", "at least 2 dates"),
        (",A,B\n2024-01-02,0.01,0.02,0.03\n2024-01-03,0.01,0.02", "more values than the header"),
        (",A,B\n2024-01-02,0.01\n2024-01-03,0.01,0.02", "some returns missing"),
        (",A,B\n2024-01-02T00:00:00+00:00,0.01,0.02\n2024-01-03,0.01,0.02", "time zone"),
        ("date\n2024-01-02", "at least one ticker"),
        ("", "at least one ticker"),
    ],
)
def test_rejects_malformed_file(text, message):
    with pytest.raises(InvalidReturnsFile, match=message):
        parse_returns(text.encode())


def test_rejects_too_many_assets(monkeypatch):
    monkeypatch.setattr("portfolio_api.returns_csv.MAX_ASSETS", 2)

    with pytest.raises(TooManyAssets):
        parse_returns(to_csv_bytes(",A,B,C\n2024-01-02,0.01,0.02,0\n2024-01-03,0.01,0.02,0"))


def test_rejects_file_that_is_not_utf8():
    with pytest.raises(InvalidReturnsFile, match="UTF-8"):
        parse_returns(",A,B\n2024-01-02,0.01,0.02\n".encode("utf-16"))


def test_ignores_byte_order_mark():
    returns = parse_returns(
        b"\xef\xbb\xbf" + to_csv_bytes(",A,B\n2024-01-02,0.01,0.02\n2024-01-03,0.0,0.01")
    )

    assert list(returns.columns) == ["A", "B"]


def test_rejects_too_many_assets_before_reading_rows(monkeypatch):
    monkeypatch.setattr("portfolio_api.returns_csv.MAX_ASSETS", 2)
    oversized_row = "2024-01-02," + ",".join(["0.1"] * 1_000_000)

    with pytest.raises(TooManyAssets):
        parse_returns(to_csv_bytes(",A,B,C\n" + oversized_row))
