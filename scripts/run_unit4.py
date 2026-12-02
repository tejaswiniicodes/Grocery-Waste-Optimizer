"""Run Project 24 Phase 6 Unit IV simulation, storage and benchmark stages."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from grocery_optimizer.simulation.engine import load_phase6_config  # noqa: E402
from grocery_optimizer.simulation.runner import run_stage  # noqa: E402


def main() -> int:
    phase6 = load_phase6_config(PROJECT_ROOT)
    parser = argparse.ArgumentParser(description="Project 24 Unit IV paired waste simulation and storage")
    parser.add_argument("--stage", choices=["storage", "simulate", "compare", "benchmark", "demo", "all"], default="all")
    parser.add_argument("--development", action="store_true", help="Use separate bounded development outputs")
    parser.add_argument("--scenario", nargs="+", choices=list(phase6["scenarios"]), help="Select scenario names")
    parser.add_argument("--seed", nargs="+", type=int, help="Select paired experiment seeds")
    parser.add_argument("--days", type=int, help="Override horizon, up to the predeclared 14-day default")
    args = parser.parse_args()
    if args.days is not None and args.days < 1:
        parser.error("--days must be positive")
    result = run_stage(
        PROJECT_ROOT, args.stage, development=args.development,
        scenarios=args.scenario, seeds=args.seed, days=args.days,
    )
    # All detailed tables and evidence are saved to the mode-specific output paths.
    if hasattr(result.get("summaries"), "to_dict"):
        result = {key: value for key, value in result.items() if key not in {"summaries", "comparison"}}
    print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
