import numpy as np
import pandas as pd

from portfolio_api.optimizer import TRADING_DAYS


def annualized_volatility(weights: pd.Series, returns: pd.DataFrame) -> float:
    return float(returns.dot(weights).std(ddof=1) * np.sqrt(TRADING_DAYS))


def mean_return(weights: pd.Series, returns: pd.DataFrame) -> float:
    return float(returns.mean().dot(weights))


def two_uncorrelated_assets(
    daily_mean_a: float,
    daily_mean_b: float,
    annual_volatility_a: float,
    annual_volatility_b: float | None = None,
) -> pd.DataFrame:
    """Four dates whose sample covariance is exactly zero, with the given volatilities."""
    swing_by_volatility = np.sqrt(3) / 2 / np.sqrt(TRADING_DAYS)
    swing_a = annual_volatility_a * swing_by_volatility
    swing_b = (annual_volatility_b or annual_volatility_a) * swing_by_volatility
    return pd.DataFrame(
        {
            "A": daily_mean_a + swing_a * np.array([1, -1, 1, -1]),
            "B": daily_mean_b + swing_b * np.array([1, 1, -1, -1]),
        }
    )
