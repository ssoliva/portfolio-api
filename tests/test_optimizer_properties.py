import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from portfolio_math import annualized_volatility, mean_return

from portfolio_api.optimizer import BudgetInfeasible, RiskInfeasible, optimize

RISK_SLACK = 1e-6
WEIGHT_SLACK = 1e-5
PROPERTY_SETTINGS = settings(
    max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow]
)


@st.composite
def returns_frames(draw) -> pd.DataFrame:
    n_assets = draw(st.integers(1, 6))
    n_dates = draw(st.integers(2, 40))
    seed = draw(st.integers(0, 2**32 - 1))
    rng = np.random.default_rng(seed)
    asset_volatilities = rng.uniform(0.001, 0.03, n_assets)
    asset_means = rng.normal(0.0005, 0.001, n_assets)
    daily_returns = asset_means + rng.normal(size=(n_dates, n_assets)) * asset_volatilities
    scenario = draw(st.sampled_from(["noise", "constant_asset", "duplicate_asset", "equal_means"]))
    if scenario == "constant_asset":
        daily_returns[:, 0] = asset_means[0]
    elif scenario == "duplicate_asset" and n_assets > 1:
        daily_returns[:, 1] = daily_returns[:, 0]
    elif scenario == "equal_means":
        daily_returns = daily_returns - daily_returns.mean(axis=0) + 0.0005
    return pd.DataFrame(daily_returns, columns=[f"T{i}" for i in range(n_assets)])


risk_levels = st.one_of(st.just(0.0), st.floats(0.0, 0.6), st.floats(0.6, 2.0))
max_weights = st.floats(0.05, 1.0)


def optimize_or_none(returns: pd.DataFrame, risk_level: float, max_weight: float):
    try:
        return optimize(returns, risk_level, max_weight)
    except (BudgetInfeasible, RiskInfeasible):
        return None


@PROPERTY_SETTINGS
@given(returns_frames(), risk_levels, max_weights)
def test_result_is_valid_or_rejection_is_justified(returns, risk_level, max_weight):
    n_assets = returns.shape[1]
    try:
        weights = optimize(returns, risk_level, max_weight)
    except BudgetInfeasible:
        assert n_assets * max_weight < 1
        return
    except RiskInfeasible as rejection:
        assert rejection.minimum > risk_level
        relaxed_weights = optimize(returns, rejection.minimum, max_weight)
        assert relaxed_weights.sum() == pytest.approx(1.0, abs=WEIGHT_SLACK)
        return

    assert n_assets * max_weight >= 1 - 1e-9
    assert weights.sum() == pytest.approx(1.0, abs=WEIGHT_SLACK)
    assert weights.min() >= 0
    assert weights.max() <= max_weight + WEIGHT_SLACK
    assert annualized_volatility(weights, returns) <= risk_level + RISK_SLACK


@PROPERTY_SETTINGS
@given(returns_frames(), risk_levels, max_weights, st.randoms(use_true_random=False))
def test_column_order_does_not_change_weights(returns, risk_level, max_weight, random):
    shuffled_columns = list(returns.columns)
    random.shuffle(shuffled_columns)

    weights = optimize_or_none(returns, risk_level, max_weight)
    shuffled_weights = optimize_or_none(returns[shuffled_columns], risk_level, max_weight)

    assert_same_weights_or_both_rejected(weights, shuffled_weights)


@PROPERTY_SETTINGS
@given(returns_frames(), risk_levels, max_weights, st.sampled_from([1e-3, 1e2]))
def test_rescaling_returns_and_cap_together_keeps_weights(returns, risk_level, max_weight, factor):
    weights = optimize_or_none(returns, risk_level, max_weight)
    rescaled_weights = optimize_or_none(returns * factor, risk_level * factor, max_weight)

    assert_same_weights_or_both_rejected(weights, rescaled_weights)


@PROPERTY_SETTINGS
@given(returns_frames(), st.floats(0.0, 1.0), st.floats(0.0, 0.5), max_weights)
def test_looser_risk_cap_never_lowers_mean_return(returns, risk_level, extra_risk, max_weight):
    tight_weights = optimize_or_none(returns, risk_level, max_weight)
    loose_weights = optimize_or_none(returns, risk_level + extra_risk, max_weight)

    assert_loose_not_worse(tight_weights, loose_weights, returns)


@PROPERTY_SETTINGS
@given(returns_frames(), risk_levels, max_weights, st.floats(0.0, 0.5))
def test_looser_max_weight_never_lowers_mean_return(returns, risk_level, max_weight, extra_weight):
    tight_weights = optimize_or_none(returns, risk_level, max_weight)
    loose_weights = optimize_or_none(returns, risk_level, min(1.0, max_weight + extra_weight))

    assert_loose_not_worse(tight_weights, loose_weights, returns)


def assert_same_weights_or_both_rejected(weights, other_weights) -> None:
    if weights is None:
        assert other_weights is None
    else:
        assert other_weights[weights.index].to_numpy() == pytest.approx(
            weights.to_numpy(), abs=1e-4
        )


def assert_loose_not_worse(tight_weights, loose_weights, returns: pd.DataFrame) -> None:
    if tight_weights is not None:
        assert loose_weights is not None
        assert mean_return(loose_weights, returns) >= mean_return(tight_weights, returns) - 1e-8
