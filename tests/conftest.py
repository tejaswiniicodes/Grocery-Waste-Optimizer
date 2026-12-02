from __future__ import annotations

from pathlib import Path

import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(PROJECT_ROOT / "src"))


@pytest.fixture(scope="session")
def scenario_config():
    return yaml.safe_load((PROJECT_ROOT / "configs/scenario.yaml").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def scenario_result(scenario_config):
    import sys
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from grocery_optimizer.scenario.simulator import simulate_scenario

    profile = {hour: 1 / 14 for hour in range(8, 22)}
    calibration = {"hourly_profile": profile, "hourly_profile_record": {"status": "assumed_test_profile"}}
    return simulate_scenario(scenario_config, PROJECT_ROOT, days=3, seed=42, calibration=calibration)
