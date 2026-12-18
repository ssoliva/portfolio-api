import itertools

import numpy as np
import pandas as pd
import pytest
from portfolio_math import annualized_volatility, mean_return

from portfolio_api.optimizer import optimize

GRID_STEP = 0.01


def grid_portfolios(columns: pd.Index, max_weight: float):
    steps = round(1 / GRID_STEP)
    max_steps = int(np.floor(max_weight / GRID_STEP + 1e-9))
    for leading_steps in itertools.product(range(max_steps + 1), repeat=len(columns) - 1):
        last_steps = steps - sum(leading_steps)
        if 0 <= last_steps <= max_steps:
            yield pd.Series(np.array([*leading_steps, last_steps]) * GRID_STEP, index=columns)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("n_assets", [2, 3])
def test_optimizer_matches_or_beats_every_grid_portfolio(seed, n_assets):
    rng = np.random.default_rng(seed)
    returns = pd.DataFrame(
        rng.normal(0.0005, 0.01, size=(60, n_assets)) * rng.uniform(0.5, 2.0, n_assets),
        columns=[f"T{i}" for i in range(n_assets)],
    )
    max_weight = 0.7
    equal_weights = pd.Series(1 / n_assets, index=returns.columns)
    risk_level = annualized_volatility(equal_weights, returns) * 1.05

    weights = optimize(returns, risk_level, max_weight)

    feasible_grid_returns = [
        mean_return(grid_weights, returns)
        for grid_weights in grid_portfolios(returns.columns, max_weight)
        if annualized_volatility(grid_weights, returns) <= risk_level
    ]
    assert annualized_volatility(weights, returns) <= risk_level + 1e-6
    assert weights.max() <= max_weight + 1e-6
    assert feasible_grid_returns
    assert mean_return(weights, returns) >= max(feasible_grid_returns) - 1e-9
