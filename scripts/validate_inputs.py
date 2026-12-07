"""Validate every artifact revision against the declared input contract (must pass before run_matrix.py).

    python scripts/validate_inputs.py --config configs/experiment-v4.yaml
"""
import json
import sys
from pathlib import Path

from wkd_data.config import config_sha256
from wkd_data.utils import write_json
from wkd_experiments.cli import parse
from wkd_experiments.contract import validate_inputs
from wkd_experiments.pipeline import _clean, out_dir


def main() -> int:
    cfg = parse(__doc__)
    rep = validate_inputs(cfg, Path(cfg["_args"]["config"]).parent)
    rep["config_sha256"] = config_sha256(_clean(cfg))
    write_json(out_dir(cfg) / "input_validation.json", rep)
    for c in rep["checks"]:
        print(("PASS " if c["ok"] else "FAIL ") + c["check"] + (f"  ({c['detail']})" if c["detail"] else ""))
    print("INPUTS OK" if rep["ok"] else "INPUT VALIDATION FAILED")
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
