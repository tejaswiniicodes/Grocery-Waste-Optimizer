"""Run Project 24 Unit II modelling stages from the project root."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from grocery_optimizer.modelling.runner import run_stage  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Project 24 Unit II statistical modelling and ML pipeline")
    parser.add_argument("--stage", choices=["prepare", "eda", "train", "evaluate", "demo", "all"], default="all")
    parser.add_argument("--development", action="store_true", help="Use a smaller fixed entity subset for rapid development")
    args = parser.parse_args()
    result = run_stage(PROJECT_ROOT, args.stage, development=args.development)
    print(json.dumps(result, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
