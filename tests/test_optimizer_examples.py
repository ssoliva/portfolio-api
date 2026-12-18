import numpy as np
import pandas as pd
import pytest
from portfolio_math import annualized_volatility, two_uncorrelated_assets

from portfolio_api import optimizer
from portfolio_api.optimizer import BudgetInfeasible, RiskInfeasible, optimize
from portfolio_api.returns_csv import parse_returns

HAND_CASE_RETURNS = two_uncorrelated_assets(0.0010, 0.0005, annual_volatility_a=0.20)
HAND_CASE_MIN_VOLATILITY = 0.20 * np.sqrt(0.5)


def test_max_weight_binds_when_risk_cap_is_loose():
    weights = optimize(HAND_CASE_RETURNS, risk_level=0.20, max_weight=0.60)

    assert weights.to_dict() == pytest.approx({"A": 0.60, "B": 0.40}, abs=1e-6)


def test_risk_cap_binds_when_it_is_tight():
    weights = optimize(HAND_CASE_RETURNS, risk_level=0.20 * np.sqrt(0.505), max_weight=0.60)

    assert weights.to_dict() == pytest.approx({"A": 0.55, "B": 0.45}, abs=1e-5)


def test_rejects_budget_that_cannot_reach_full_investment():
    with pytest.raises(BudgetInfeasible) as rejection:
        optimize(HAND_CASE_RETURNS, risk_level=0.20, max_weight=0.40)

    assert rejection.value.minimum == pytest.approx(0.5)


def test_max_weight_within_tolerance_of_even_split_is_raised_to_it():
    returns = HAND_CASE_RETURNS.assign(C=HAND_CASE_RETURNS["A"] * 0.5)

    weights = optimize(returns, risk_level=1.0, max_weight=1 / 3 - 2e-7)

    assert weights.to_numpy() == pytest.approx([1 / 3] * 3, abs=1e-6)


def test_rejects_risk_cap_just_below_the_minimum():
    with pytest.raises(RiskInfeasible) as rejection:
        optimize(HAND_CASE_RETURNS, risk_level=HAND_CASE_MIN_VOLATILITY - 1e-4, max_weight=1.0)

    assert rejection.value.minimum == pytest.approx(HAND_CASE_MIN_VOLATILITY, abs=1e-6)


@pytest.mark.parametrize("excess", [0.0, 1e-4])
def test_accepts_risk_cap_at_or_above_the_minimum(excess):
    weights = optimize(
        HAND_CASE_RETURNS, risk_level=HAND_CASE_MIN_VOLATILITY + excess, max_weight=1.0
    )

    assert (
        annualized_volatility(weights, HAND_CASE_RETURNS)
        <= HAND_CASE_MIN_VOLATILITY + excess + 1e-6
    )


def test_sample_file_with_assignment_parameters_fills_highest_means(sample_csv_bytes):
    returns = parse_returns(sample_csv_bytes)

    weights = optimize(returns, risk_level=1.0, max_weight=0.15)

    expected = pd.Series(0.0, index=returns.columns)
    highest_means = returns.mean().sort_values(ascending=False).index
    expected[highest_means[:6]] = 0.15
    expected[highest_means[6]] = 0.10
    assert weights.to_numpy() == pytest.approx(expected.to_numpy(), abs=1e-5)


def test_sample_file_respects_a_binding_risk_cap(sample_csv_bytes):
    returns = parse_returns(sample_csv_bytes)

    weights = optimize(returns, risk_level=0.15, max_weight=0.15)

    assert annualized_volatility(weights, returns) == pytest.approx(0.15, abs=1e-5)
    assert weights.max() <= 0.15 + 1e-6


def test_equal_weight_volatility_of_sample_file(sample_csv_bytes):
    returns = parse_returns(sample_csv_bytes)
    equal_weights = pd.Series(1 / 12, index=returns.columns)

    assert annualized_volatility(equal_weights, returns) == pytest.approx(0.1514, abs=1e-4)


def test_equal_means_go_to_the_minimum_variance_mix():
    returns = two_uncorrelated_assets(
        0.001, 0.001, annual_volatility_a=0.20, annual_volatility_b=0.22
    )
    variance_a, variance_b = 0.20**2, 0.22**2

    weights = optimize(returns, risk_level=1.0, max_weight=1.0)

    assert weights["A"] == pytest.approx(variance_b / (variance_a + variance_b), abs=1e-4)


def test_identical_columns_share_weight_equally():
    returns = HAND_CASE_RETURNS.assign(A_COPY=HAND_CASE_RETURNS["A"])

    weights = optimize(returns, risk_level=1.0, max_weight=1.0)

    assert weights["A"] == pytest.approx(weights["A_COPY"], abs=1e-5)
    assert weights["B"] == pytest.approx(0.0, abs=1e-6)


def test_constant_asset_absorbs_a_zero_risk_cap():
    returns = HAND_CASE_RETURNS.assign(CASH=0.0001)

    weights = optimize(returns, risk_level=0.0, max_weight=1.0)

    assert weights["CASH"] == pytest.approx(1.0, abs=1e-6)


def test_zero_risk_cap_without_riskless_combination_is_rejected():
    with pytest.raises(RiskInfeasible):
        optimize(HAND_CASE_RETURNS, risk_level=0.0, max_weight=1.0)


def test_handles_more_assets_than_dates():
    returns = pd.DataFrame(np.random.default_rng(0).normal(0.001, 0.01, size=(3, 8)))

    weights = optimize(returns, risk_level=1.0, max_weight=0.5)

    assert weights.sum() == pytest.approx(1.0)
    assert weights.max() <= 0.5 + 1e-6


def test_single_asset_takes_full_weight():
    weights = optimize(HAND_CASE_RETURNS[["A"]], risk_level=1.0, max_weight=1.0)

    assert weights["A"] == pytest.approx(1.0)


def test_single_asset_below_full_weight_is_budget_infeasible():
    with pytest.raises(BudgetInfeasible):
        optimize(HAND_CASE_RETURNS[["A"]], risk_level=1.0, max_weight=0.5)


def test_all_zero_returns_split_evenly():
    returns = pd.DataFrame(0.0, index=range(5), columns=["A", "B", "C", "D"])

    weights = optimize(returns, risk_level=0.0, max_weight=0.5)

    assert weights.to_numpy() == pytest.approx([0.25] * 4, abs=1e-6)


def test_tiny_magnitudes_give_the_same_weights():
    tiny_scale = 1e-300

    weights = optimize(
        HAND_CASE_RETURNS * tiny_scale,
        risk_level=0.20 * np.sqrt(0.505) * tiny_scale,
        max_weight=0.60,
    )

    assert weights.to_dict() == pytest.approx({"A": 0.55, "B": 0.45}, abs=1e-5)


def test_tie_break_stages_keep_the_previous_weights_when_the_solver_fails(monkeypatch):
    solve = optimizer._solve
    stage_count = 0

    def fail_after_max_return(objective, constraints):
        nonlocal stage_count
        stage_count += 1
        if stage_count > 1:
            raise optimizer.SolverFailure("forced")
        return solve(objective, constraints)

    monkeypatch.setattr(optimizer, "_solve", fail_after_max_return)

    weights = optimize(HAND_CASE_RETURNS, risk_level=1.0, max_weight=0.60)

    assert weights.to_dict() == pytest.approx({"A": 0.60, "B": 0.40}, abs=1e-6)
