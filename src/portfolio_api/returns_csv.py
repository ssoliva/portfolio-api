import csv
import io

import numpy as np
import pandas as pd

MAX_ASSETS = 250
MIN_DATES = 2


class InvalidReturnsFile(ValueError):
    pass


class TooManyAssets(ValueError):
    pass


def parse_returns(csv_bytes: bytes) -> pd.DataFrame:
    csv_rows = csv.reader(io.StringIO(_decode(csv_bytes)))
    header = _read_header(csv_rows)
    if len(header) < 2:
        raise InvalidReturnsFile("The file needs a date column and at least one ticker column.")
    tickers = _parse_tickers(header[1:])
    rows_below_header = _read_rows_below_header(csv_rows, n_columns=len(header))

    is_empty = rows_below_header.iloc[:, 1:].eq("")
    has_any_return = ~is_empty.all(axis=1)
    rows_with_returns, is_empty = rows_below_header[has_any_return], is_empty[has_any_return]
    date_texts = rows_with_returns.iloc[:, 0]
    if is_empty.any(axis=None):
        first_date = date_texts[is_empty.any(axis=1)].iloc[0]
        raise InvalidReturnsFile(f"The row dated {first_date!r} has some returns missing.")

    returns = rows_with_returns.iloc[:, 1:].apply(pd.to_numeric, errors="coerce")
    returns.columns = tickers
    if returns.isna().any(axis=None):
        raise InvalidReturnsFile("Every return must be a number.")
    if not np.isfinite(returns.to_numpy()).all():
        raise InvalidReturnsFile("Every return must be finite.")

    returns.index = _parse_dates(date_texts)
    if len(returns) < MIN_DATES:
        raise InvalidReturnsFile(f"The file needs at least {MIN_DATES} dates with returns.")
    return returns.astype(float)


def _decode(csv_bytes: bytes) -> str:
    try:
        return csv_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise InvalidReturnsFile("The file must be UTF-8 text.") from error


def _read_header(csv_rows) -> list[str]:
    try:
        header = next(csv_rows, [])
    except csv.Error as error:
        raise InvalidReturnsFile(f"The file is not a readable CSV: {error}") from error
    return [cell.strip() for cell in header]


def _read_rows_below_header(csv_rows, n_columns: int) -> pd.DataFrame:
    padded_rows = []
    try:
        for row in csv_rows:
            if len(row) > n_columns:
                line = csv_rows.line_num
                raise InvalidReturnsFile(f"Line {line} has more values than the header.")
            padded_rows.append([cell.strip() for cell in row] + [""] * (n_columns - len(row)))
    except csv.Error as error:
        raise InvalidReturnsFile(f"The file is not a readable CSV: {error}") from error
    return pd.DataFrame(padded_rows, columns=range(n_columns), dtype=str)


def _parse_tickers(tickers: list[str]) -> list[str]:
    if any(ticker == "" for ticker in tickers):
        raise InvalidReturnsFile("Every ticker column needs a name in the header.")
    if len(set(tickers)) != len(tickers):
        raise InvalidReturnsFile("Tickers must not repeat in the header.")
    if len(tickers) > MAX_ASSETS:
        raise TooManyAssets(f"The file has {len(tickers)} tickers; the limit is {MAX_ASSETS}.")
    return tickers


def _parse_dates(date_texts: pd.Series) -> pd.DatetimeIndex:
    try:
        dates = pd.to_datetime(date_texts, errors="coerce", format="mixed")
    except (ValueError, OverflowError) as error:
        raise InvalidReturnsFile(f"Dates must share one format and time zone: {error}") from error
    if dates.isna().any():
        raise InvalidReturnsFile("Every row needs a valid date in the first column.")
    if dates.duplicated().any():
        raise InvalidReturnsFile("Dates must not repeat.")
    return pd.DatetimeIndex(dates, name="date")
