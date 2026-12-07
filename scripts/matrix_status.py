"""Print the state of every expected run of the v4 matrix; exit 0 only when the whole matrix is done.

    python scripts/matrix_status.py --config configs/experiment-v4.yaml --input-lock ... [--plan core|ablation|all]
"""
import sys

from wkd_experiments.cli import parse
from wkd_experiments.pipeline import matrix_status


def _extra(ap):
    ap.add_argument("--plan", default="all", choices=["core", "ablation", "all"])


def main() -> int:
    cfg = parse(__doc__, _extra)
    st = matrix_status(cfg, cfg["_args"]["plan"])
    for run_id, state in st["states"].items():
        print(f"  {run_id:<12} {state}")
    print(f"{st['plan']}: {st['expected'] - len(st['missing'])}/{st['expected']} done"
          + ("" if st["complete"] else f"; missing {st['missing']}"))
    return 0 if st["complete"] else 10


if __name__ == "__main__":
    sys.exit(main())
