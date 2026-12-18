from typing import Annotated, Literal

from fastapi import FastAPI, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from portfolio_api.optimizer import InfeasibleConstraints, SolverFailure, optimize
from portfolio_api.returns_csv import InvalidReturnsFile, TooManyAssets, parse_returns

MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_REQUEST_BYTES = MAX_FILE_BYTES + 64 * 1024
# Finer digits are solver noise (~1e-6), e.g. 0.10000054 instead of 0.1.
RESPONSE_WEIGHT_DECIMALS = 5

app = FastAPI(
    title="Portfolio optimizer",
    description=(
        "Long-only, fully invested portfolio with the highest historical mean return whose "
        "annualized volatility stays within risk_level."
    ),
)


@app.middleware("http")
async def reject_oversized_request(request: Request, call_next):
    # Starlette buffers the whole multipart body before the endpoint runs, so the file
    # limit alone would still let every request hold up to Cloud Run's 32 MiB.
    declared_bytes = request.headers.get("content-length", "")
    if declared_bytes.isdigit() and int(declared_bytes) > MAX_REQUEST_BYTES:
        return JSONResponse(status_code=413, content={"detail": "The request is too large."})
    return await call_next(request)


class OptimalPortfolio(BaseModel):
    optimal_portfolio: dict[str, float]


class ErrorDetail(BaseModel):
    detail: str


class InfeasibleDetail(BaseModel):
    detail: str
    reason: Literal["budget", "risk"]
    min_max_weight: float | None = None
    min_risk_level: float | None = None


@app.post(
    "/optimize-portfolio",
    responses={
        400: {"model": ErrorDetail, "description": "Malformed file or parameters"},
        413: {"model": ErrorDetail, "description": "File or asset count over the limit"},
        422: {"model": InfeasibleDetail, "description": "No portfolio meets the constraints"},
        500: {"model": ErrorDetail, "description": "The solver did not reach a valid answer"},
    },
)
def optimize_portfolio(
    file: Annotated[UploadFile, Form(description="CSV: dates as rows, tickers as columns")],
    risk_level: Annotated[
        float, Form(ge=0, allow_inf_nan=False, description="Max annualized volatility, decimal")
    ],
    max_weight: Annotated[
        float, Form(gt=0, le=1, allow_inf_nan=False, description="Max weight per asset")
    ],
) -> OptimalPortfolio:
    csv_bytes = file.file.read(MAX_FILE_BYTES + 1)
    if len(csv_bytes) > MAX_FILE_BYTES:
        raise HTTPException(413, f"The file exceeds {MAX_FILE_BYTES} bytes.")
    returns = parse_returns(csv_bytes)
    weights = optimize(returns, risk_level=risk_level, max_weight=max_weight)
    return OptimalPortfolio(optimal_portfolio=weights.round(RESPONSE_WEIGHT_DECIMALS).to_dict())


@app.exception_handler(RequestValidationError)
def reject_malformed_request(_: Request, error: RequestValidationError) -> JSONResponse:
    validation_messages = "; ".join(
        f"{'.'.join(str(part) for part in problem['loc'][1:])}: {problem['msg']}"
        for problem in error.errors()
    )
    return JSONResponse(status_code=400, content={"detail": validation_messages})


@app.exception_handler(InvalidReturnsFile)
def reject_malformed_file(_: Request, error: InvalidReturnsFile) -> JSONResponse:
    return JSONResponse(status_code=400, content={"detail": str(error)})


@app.exception_handler(TooManyAssets)
def reject_too_many_assets(_: Request, error: TooManyAssets) -> JSONResponse:
    return JSONResponse(status_code=413, content={"detail": str(error)})


@app.exception_handler(InfeasibleConstraints)
def reject_infeasible_constraints(_: Request, error: InfeasibleConstraints) -> JSONResponse:
    body = {
        "detail": str(error),
        "reason": error.reason,
        f"min_{error.parameter_name}": error.minimum,
    }
    return JSONResponse(status_code=422, content=body)


@app.exception_handler(SolverFailure)
def report_solver_failure(_: Request, error: SolverFailure) -> JSONResponse:
    return JSONResponse(status_code=500, content={"detail": str(error)})
