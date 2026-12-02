"""Command line entry point for Project 24 Unit I."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from grocery_optimizer.unit1.pipeline import run_stage  # noqa: E402

def main() -> None:
    parser = argparse.ArgumentParser(description="Run Project 24 Phase 3 Unit I.")
    parser.add_argument("--stage", choices=["validate", "ledger", "features", "demo", "all"], default="all")
    args = parser.parse_args()
    print(json.dumps(run_stage(ROOT, args.stage), indent=2, default=str))

if __name__ == "__main__": main()
