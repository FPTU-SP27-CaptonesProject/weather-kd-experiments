"""Evaluate all runs on the locked protocols; gate analysis; efficiency of the deployable student.

    python scripts/evaluate_all.py --config configs/experiment-v4.yaml
"""
import json
import sys

from wkd_experiments.cli import parse
from wkd_experiments.pipeline import evaluate_all


def main() -> int:
    cfg = parse(__doc__)
    print(json.dumps(evaluate_all(cfg)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
