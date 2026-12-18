import cvxpy as cp
import numpy as np
import pandas as pd

TRADING_DAYS = 252
ANNUALIZATION = np.sqrt(TRADING_DAYS)
WEIGHT_TOLERANCE = 1e-6
SCALED_RISK_TOLERANCE = 1e-6
SCALED_RETURN_TOLERANCE = 1e-9
SOLVER_TIME_LIMIT_SEC = 30.0
ACCEPTED_SOLVER_STATUSES = {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}


class InfeasibleConstraints(Exception):
    reason: str

    def __init__(self, message: str, parameter_name: str, minimum: float):
        super().__init__(message)
        self.parameter_name = parameter_name
        self.minimum = minimum


class BudgetInfeasible(InfeasibleConstraints):
    reason = "budget"

    def __init__(self, min_max_weight: float):
        message = f"With these assets, max_weight must be at least {min_max_weight:.6g}."
        super().__init__(message, "max_weight", min_max_weight)


class RiskInfeasible(InfeasibleConstraints):
    reason = "risk"

    def __init__(self, min_risk_level: float):
        message = f"The lowest achievable risk_level is {min_risk_level:.6g}."
        super().__init__(message, "risk_level", min_risk_level)


class SolverFailure(Exception):
    pass


def optimize(returns: pd.DataFrame, risk_level: float, max_weight: float) -> pd.Series:
    """risk_level caps annualized volatility. Solved in sequence, not as one weighted
    objective: max return, then min risk among those, then the most even weights."""
    reachable_max_weight = _reachable_max_weight(n_assets=returns.shape[1], max_weight=max_weight)
    problem = _StagedProblem(returns, reachable_max_weight)
    problem.cap_risk(risk_level)
    max_return_weights = problem.lock_max_mean_return()
    min_variance_weights = problem.min_variance_weights(max_return_weights)
    optimal_weights = problem.most_even_tied_weights(min_variance_weights)
    problem.verify(optimal_weights)
    return pd.Series(optimal_weights, index=returns.columns)


def _reachable_max_weight(n_assets: int, max_weight: float) -> float:
    """Within WEIGHT_TOLERANCE of 1/n_assets the cap is raised to it, since below 1/n_assets
    no portfolio can be fully invested."""
    if n_assets * max_weight < 1 - WEIGHT_TOLERANCE:
        raise BudgetInfeasible(min_max_weight=1 / n_assets)
    return max(max_weight, 1 / n_assets)


class _StagedProblem:
    """Each stage adds a constraint that keeps the optimum of the previous one. Works on
    returns divided by their largest magnitude, so solver precision does not depend on it."""

    def __init__(self, returns: pd.DataFrame, max_weight: float):
        n_dates, n_assets = returns.shape
        self.max_abs_return = float(np.abs(returns.to_numpy()).max()) or 1.0
        self.scaled_returns = returns.to_numpy() / self.max_abs_return
        self.mean_returns = self.scaled_returns.mean(axis=0)
        self.centered_returns = (self.scaled_returns - self.mean_returns) / np.sqrt(n_dates - 1)
        self.max_weight = max_weight
        self.weights = cp.Variable(n_assets)
        self.constraints = _admissible_constraints(self.weights, max_weight)
        self.scaled_risk_cap = np.inf

    def cap_risk(self, risk_level: float) -> None:
        self.scaled_risk_cap = risk_level / self.max_abs_return
        if self.scaled_risk_cap >= self._max_scaled_asset_volatility():
            return
        scaled_volatility = ANNUALIZATION * cp.norm(self.centered_returns @ self.weights, 2)
        min_scaled_volatility = _solve(cp.Minimize(scaled_volatility), self.constraints)
        if min_scaled_volatility > self.scaled_risk_cap + SCALED_RISK_TOLERANCE:
            raise RiskInfeasible(min_risk_level=min_scaled_volatility * self.max_abs_return)
        # A cap at the exact minimum leaves a single point, where the interior-point solver
        # cannot converge; the tolerance widens it within the documented risk slack.
        self.scaled_risk_cap = max(
            self.scaled_risk_cap, min_scaled_volatility + SCALED_RISK_TOLERANCE
        )
        self.constraints.append(scaled_volatility <= self.scaled_risk_cap)

    def lock_max_mean_return(self) -> np.ndarray:
        mean_return = self.mean_returns @ self.weights
        best_mean_return = _solve(cp.Maximize(mean_return), self.constraints)
        self.constraints.append(mean_return >= best_mean_return - SCALED_RETURN_TOLERANCE)
        return self._clipped(self.weights.value)

    def min_variance_weights(self, max_return_weights: np.ndarray) -> np.ndarray:
        min_variance = cp.Minimize(cp.sum_squares(self.centered_returns @ self.weights))
        return self._minimizer_or_previous(
            max_return_weights, min_variance, self.weights, self.constraints
        )

    def most_even_tied_weights(self, min_variance_weights: np.ndarray) -> np.ndarray:
        """Portfolios tied in both mean return and risk are exactly those with the same
        daily return series as min_variance_weights."""
        compact_returns = _compact_rows(self.scaled_returns)
        weights = cp.Variable(len(min_variance_weights))
        same_daily_returns = [
            *_admissible_constraints(weights, self.max_weight),
            compact_returns @ weights == compact_returns @ min_variance_weights,
        ]
        most_even = cp.Minimize(cp.sum_squares(weights))
        return self._minimizer_or_previous(
            min_variance_weights, most_even, weights, same_daily_returns
        )

    def verify(self, weights: np.ndarray) -> None:
        if abs(weights.sum() - 1) > WEIGHT_TOLERANCE:
            raise SolverFailure(f"The weights sum to {weights.sum()!r} instead of 1.")
        achieved_scaled_volatility = ANNUALIZATION * np.linalg.norm(self.centered_returns @ weights)
        if achieved_scaled_volatility > self.scaled_risk_cap + SCALED_RISK_TOLERANCE:
            raise SolverFailure("The portfolio exceeds risk_level.")

    def _minimizer_or_previous(
        self,
        previous_weights: np.ndarray,
        objective: cp.Minimize,
        weights: cp.Variable,
        constraints: list,
    ) -> np.ndarray:
        try:
            _solve(objective, constraints)
        except SolverFailure:
            # Tie-break stages may shrink to a near-single point where the solver does not
            # converge; previous_weights already meet every earlier stage, so they stand.
            return previous_weights
        return self._clipped(weights.value)

    def _clipped(self, weights: np.ndarray) -> np.ndarray:
        return np.clip(weights, 0, self.max_weight)

    def _max_scaled_asset_volatility(self) -> float:
        """Above it the cap cannot bind: a mix is never riskier than its riskiest asset."""
        return ANNUALIZATION * np.linalg.norm(self.centered_returns, axis=0).max()


def _compact_rows(matrix: np.ndarray) -> np.ndarray:
    """Same solutions of matrix @ w == b for every b in its range, with at most as many rows
    as columns: drops the redundant equalities of long histories."""
    n_rows, n_columns = matrix.shape
    return np.linalg.qr(matrix, mode="r") if n_rows > n_columns else matrix


def _admissible_constraints(weights: cp.Variable, max_weight: float) -> list:
    return [cp.sum(weights) == 1, weights >= 0, weights <= max_weight]


def _solve(objective: cp.Minimize | cp.Maximize, constraints: list) -> float:
    problem = cp.Problem(objective, constraints)
    try:
        problem.solve(solver=cp.CLARABEL, time_limit=SOLVER_TIME_LIMIT_SEC)
    except cp.SolverError as error:
        raise SolverFailure(f"The solver failed: {error}") from error
    if problem.status not in ACCEPTED_SOLVER_STATUSES:
        raise SolverFailure(f"The solver stopped with status {problem.status!r}.")
    return float(problem.value)
