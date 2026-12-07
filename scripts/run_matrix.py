"""Train the runs of the v4 matrix. Resumable (interrupted runs continue from resume.pt); identical configs are aliased.

    python scripts/run_matrix.py --config configs/experiment-v4.yaml --plan core      # E0-E6 + E0/E2/E5 seed repeats
    python scripts/run_matrix.py --config configs/experiment-v4.yaml --plan ablation  # N0/N2/N5 + F0/F1/F2
    python scripts/run_matrix.py --config configs/experiment-v4.yaml --plan core --seed 2028 [--only E5] [--dry-run]
    python scripts/run_matrix.py --config configs/experiment-v4.yaml --plan external-baselines   # X1-X3: not runnable
"""
import json
import sys

from wkd_experiments.cli import parse
from wkd_experiments.pipeline import run_matrix


def _extra(ap):
    ap.add_argument("--plan", default="all", choices=["core", "ablation", "all", "external-baselines"])
    ap.add_argument("--seed-filter", "--seeds", dest="seed_filter", nargs="+", type=int, help="only these seeds")
    ap.add_argument("--only", nargs="*", help="run ids or experiment ids to run")


def main() -> int:
    cfg = parse(__doc__, _extra)
    a = cfg["_args"]
    if a["plan"] == "external-baselines":
        for k, v in (cfg.get("external_baselines") or {}).items():
            print(f"{k}: {v.get('name', 'TBD')} -> {v.get('status', 'not_runnable')}: {v.get('reason', '')}")
        print("external baselines are NOT runnable: no adapter / protocol-comparable evaluation exists yet")
        return 3
    plan = run_matrix(cfg, only=a.get("only"), plan=a["plan"], seeds=a.get("seed_filter"))
    for p in plan:
        print(json.dumps({k: p[k] for k in ("run_id", "mode", "student_arch", "fog_variant", "seed", "group", "alias_of")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
