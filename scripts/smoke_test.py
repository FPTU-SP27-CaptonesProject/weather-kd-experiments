"""Whole-pipeline smoke test of Repo 05 (validate -> matrix -> evaluate -> publish, no upload).

    python scripts/smoke_test.py --config configs/experiment-smoke.yaml
"""
import sys
from pathlib import Path

from wkd_data.config import config_sha256
from wkd_data.fixtures import build_fixture_release
from wkd_data.reader import DataRelease
from wkd_data.utils import write_json
from wkd_distill.fixtures import make_fixture_artifacts
from wkd_experiments.cli import parse
from wkd_experiments.contract import validate_inputs
from wkd_experiments.pipeline import (_clean, evaluate_all, final_table, make_plots, out_dir, run_matrix,
                                      write_experiment_release)

REQUIRED = ["metrics_per_weather.csv", "teacher_cross_weather.csv", "final_bdd_per_weather.csv", "final_real_fog.csv",
            "final_synthetic_mixed.csv",
            "gate_weight_analysis.csv", "latency_memory_modelsize.csv", "final_comparison.csv", "metrics_ood.csv", "final_ood.csv",
            "release.json"]


def main() -> int:
    cfg = parse(__doc__)
    build_fixture_release(Path(cfg["data"]["local_dir"]))
    rel = DataRelease.from_config(cfg)
    t_dir = Path(cfg["models"]["teachers_local_dir"])
    if not (t_dir / "release.json").exists():
        make_fixture_artifacts(rel, t_dir.parent, ["student_train", "student_val"])
        # fixture teachers have no cross-weather matrix of their own: write a placeholder in the real schema
        (t_dir / "teacher_cross_weather.csv").write_text(
            "teacher,role,manifest,group,n_images,n_gt,mAP50,mAP50_95,precision,recall,recall_maxdets\n", encoding="utf-8")
    rep = validate_inputs(cfg, Path(cfg["_args"]["config"]).parent)
    rep["config_sha256"] = config_sha256(_clean(cfg))
    write_json(out_dir(cfg) / "input_validation.json", rep)
    assert rep["ok"], [c for c in rep["checks"] if not c["ok"]]
    run_matrix(cfg)
    evaluate_all(cfg)
    final_table(cfg)
    make_plots(cfg)
    write_experiment_release(cfg)
    res = out_dir(cfg) / "results"
    missing = [f for f in REQUIRED if not (res / f).exists()]
    assert not missing, missing
    print(f"SMOKE OK: {res}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
