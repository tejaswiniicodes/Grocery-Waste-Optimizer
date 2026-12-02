from __future__ import annotations

from grocery_optimizer.scenario.validation import validate_result


def test_generated_scenario_passes_integrity_checks(scenario_result):
    validation = validate_result(scenario_result)
    failures = validation.loc[validation["status"] == "fail", ["check", "issue_count"]]
    assert failures.empty, failures.to_dict("records")
    assert scenario_result.tables["demand_truth.parquet"]["demand_units"].ge(
        scenario_result.tables["demand_truth.parquet"]["sales_units"]
    ).all()

