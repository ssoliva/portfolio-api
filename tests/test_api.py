import pytest
from fastapi.testclient import TestClient

from portfolio_api.main import app
from portfolio_api.optimizer import SolverFailure

client = TestClient(app)
VALID_CSV = b",A,B\n2024-01-02,0.01,0.002\n2024-01-03,-0.01,0.001\n2024-01-04,0.02,0.0"


def post(csv_bytes: bytes | None = VALID_CSV, **form: str):
    files = {"file": ("returns.csv", csv_bytes, "text/csv")} if csv_bytes is not None else None
    return client.post("/optimize-portfolio", files=files, data=form)


def test_assignment_request_returns_weights_for_every_ticker(sample_csv_bytes):
    response = post(sample_csv_bytes, risk_level="1.0", max_weight="0.15")

    assert response.status_code == 200
    portfolio = response.json()["optimal_portfolio"]
    assert list(portfolio) == [
        "SPY US Equity", "FTEC US Equity", "KOMP US Equity", "QQQM US Equity",
        "SOXX US Equity", "FLCH US Equity", "VUG US Equity", "IAUM US Equity",
        "FLIN US Equity", "XLY US Equity", "BIL US Equity", "CEMB US Equity",
    ]  # fmt: skip
    assert sum(portfolio.values()) == pytest.approx(1.0, abs=1e-4)
    assert sorted(portfolio.values(), reverse=True) == [0.15] * 6 + [0.1] + [0.0] * 5


@pytest.mark.parametrize(
    "form",
    [
        {"max_weight": "0.5"},
        {"risk_level": "0.2"},
        {"risk_level": "abc", "max_weight": "0.5"},
        {"risk_level": "-0.1", "max_weight": "0.5"},
        {"risk_level": "inf", "max_weight": "0.5"},
        {"risk_level": "nan", "max_weight": "0.5"},
        {"risk_level": "0.2", "max_weight": "0"},
        {"risk_level": "0.2", "max_weight": "1.5"},
    ],
)
def test_rejects_missing_or_out_of_range_parameters(form):
    response = post(**form)

    assert response.status_code == 400
    assert response.json()["detail"]


def test_rejects_missing_file():
    response = post(None, risk_level="0.2", max_weight="0.5")

    assert response.status_code == 400


def test_rejects_malformed_csv():
    response = post(b",A,B\n2024-01-02,0.01,\n2024-01-03,0.01,0.02", risk_level="1", max_weight="1")

    assert response.status_code == 400
    assert "missing" in response.json()["detail"]


def test_reports_unreachable_budget():
    response = post(risk_level="1.0", max_weight="0.4")

    assert response.status_code == 422
    assert response.json() == {
        "detail": "With these assets, max_weight must be at least 0.5.",
        "reason": "budget",
        "min_max_weight": 0.5,
    }


def test_reports_unreachable_risk():
    response = post(risk_level="0", max_weight="1")

    body = response.json()
    assert response.status_code == 422
    assert body["reason"] == "risk"
    assert body["min_risk_level"] > 0
    assert set(body) == {"detail", "reason", "min_risk_level"}


def test_rejects_file_over_size_limit(monkeypatch):
    monkeypatch.setattr("portfolio_api.main.MAX_FILE_BYTES", 10)

    response = post(risk_level="1", max_weight="1")

    assert response.status_code == 413


def test_rejects_too_many_assets(monkeypatch):
    monkeypatch.setattr("portfolio_api.returns_csv.MAX_ASSETS", 1)

    response = post(risk_level="1", max_weight="1")

    assert response.status_code == 413


def test_reports_solver_failure(monkeypatch):
    def fail(*_args, **_kwargs):
        raise SolverFailure("The solver stopped with status 'user_limit'.")

    monkeypatch.setattr("portfolio_api.main.optimize", fail)

    response = post(risk_level="1", max_weight="1")

    assert response.status_code == 500
    assert response.json() == {"detail": "The solver stopped with status 'user_limit'."}


def test_rejects_request_over_size_limit_before_reading_it(monkeypatch):
    monkeypatch.setattr("portfolio_api.main.MAX_REQUEST_BYTES", 10)

    response = post(risk_level="1", max_weight="1")

    assert response.status_code == 413
    assert response.json() == {"detail": "The request is too large."}
