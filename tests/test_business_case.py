"""Unit tests for the HR business-case ROI calculator."""

import pytest

from attrition import business_case as bc


def test_business_case_scenarios_and_lift(service):
    out = bc.run(employees=1000, flag_shares=(0.10, 0.20), replacement_cost=36_000.0,
                 intervention_cost=500.0, success_rate=0.20)
    assert out["assumptions"]["employees"] == 1000
    assert len(out["scenarios"]) == 2
    top20 = out["scenarios"][1]
    assert top20["flagged"] == pytest.approx(200.0)
    assert top20["lift"] > 1.15
    assert top20["net_value_no_model_gain"] > 0
    assert 0 < top20["break_even_success_rate"] < 0.20


def test_business_case_sensitivity_monotonic(service):
    df = bc.sensitivity(1000, 0.20, 36_000.0, 500.0, success_rates=(0.05, 0.15, 0.30))
    assert list(df["success_rate"]) == [0.05, 0.15, 0.30]
    assert df["net_value_model"].is_monotonic_increasing
    assert df["model_gain"].is_monotonic_increasing
