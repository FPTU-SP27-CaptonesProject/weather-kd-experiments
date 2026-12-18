"""Build final_comparison.csv + plots + experiment release.json, then upload results and student checkpoints.

    python scripts/publish_results.py --config configs/experiment-v4.yaml [--dry-run] [--allow-partial]

Aggregates only when every expected run is done (``--allow-partial`` writes tables marked partial and never
uploads).  After the upload it publishes handoff-experiments-v4.yaml next to the results.
"""
import shutil
import sys
from pathlib import Path

from wkd_data.handoff import handoff_name, publish_handoff
from wkd_data.hub import upload_folder
from wkd_data.utils import write_json
from wkd_experiments.cli import parse
from wkd_experiments.pipeline import final_table, make_plots, out_dir, run_dir, runs_of, write_experiment_release


def _extra(ap):
    ap.add_argument("--allow-partial", action="store_true", help="aggregate an incomplete matrix (never uploaded)")
    ap.add_argument("--handoff-out", help="where to write handoff-experiments-v4.yaml (default <output>/)")


def main() -> int:
    cfg = parse(__doc__, _extra)
    res = out_dir(cfg) / "results"
    partial = bool(cfg["_args"].get("allow_partial"))
    final_table(cfg, allow_partial=partial)
    plots = make_plots(cfg)
    rel = write_experiment_release(cfg)
    ckpt_dir = out_dir(cfg) / "students"
    for r in runs_of(cfg):
        d = run_dir(cfg, r)
        dst = res / "runs" / r.run_id
        dst.mkdir(parents=True, exist_ok=True)
        for f in ("run.json", "summary.json", "config.yaml", "metrics.jsonl", "gate_stats.jsonl", "release.json"):
            src = (out_dir(cfg) / "runs" / r.run_id / f) if f == "run.json" else d / f
            if src.exists():
                shutil.copy2(src, dst / f)
        if not r.alias_of:
            for f in ("best.pt", "gate.pt", "release.json"):
                if (d / f).exists():
                    (ckpt_dir / r.run_id).mkdir(parents=True, exist_ok=True)
                    shutil.copy2(d / f, ckpt_dir / r.run_id / f)
    print(f"tables + {len(plots)} plots in {res}")
    if rel.get("smoke") or partial:
        print("smoke / partial results are not uploaded")
        return 0
    o = cfg["output"]
    a = upload_folder(ckpt_dir, o["students_repo_id"], o["students_path"], repo_type="model",
                      commit_message=f"{cfg['project']} student checkpoints", dry_run=cfg["dry_run"])
    b = upload_folder(res, o["results_repo_id"], o["results_path"], repo_type="dataset",
                      commit_message=f"{cfg['project']} results", dry_run=cfg["dry_run"])
    write_json(out_dir(cfg) / "upload_receipt.json", {"students": a, "results": b})
    print(f"students: {a['repo_id']}@{a['revision']}  results: {b['repo_id']}@{b['revision']}")
    if not cfg["dry_run"]:
        out = cfg["_args"].get("handoff_out") or out_dir(cfg) / handoff_name("experiments", cfg["data"].get("profile", "v4"))
        h = publish_handoff("experiments", res, b, cfg,
                            ["release.json", "final_*.csv", "metrics_*.csv", "matrix_status.json", "runtime.json"],
                            out, extra={"students": {"repo_id": a["repo_id"], "revision": a["revision"],
                                                     "path": a["path"]}},
                            repo_dir=Path(__file__).resolve().parents[1])
        print(f"handoff written: {out} ({h.get('_published_as', 'not uploaded')})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
