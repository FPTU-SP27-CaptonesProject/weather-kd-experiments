"""Run the v4 matrix, evaluate every run on the locked protocols, analyse gates, publish tables and plots.

Results are reported separately per protocol: BDD benign / rain / fog / snow (bdd_test grouped by
weather_protocol), BDD real fog, ACDC fog (when built), synthetic rain+fog, synthetic snow+fog, and the
undefined-weather OOD set.  The OOD manifest is read only here, after every run is trained and evaluated on the
main protocols; it goes to its own table (metrics_ood.csv / final_ood.csv) and never into per-weather averages.
E6 (oracle weather) is flagged ``diagnostic`` in every table.
"""
from __future__ import annotations

import copy
import csv
import logging
import shutil
import time
from pathlib import Path

import numpy as np

from wkd_data.config import config_sha256
from wkd_data.reader import DataRelease
from wkd_data.release import build_release, installed_vcs_commit, runtime_info, write_release
from wkd_data.utils import iter_jsonl, read_json, sha256_obj, write_json

from .matrix import OOD_MANIFESTS, Run, describe, expand

LOG = logging.getLogger("wkd.experiments")


def out_dir(cfg: dict) -> Path:
    return Path(cfg["output"]["path"])


def runs_of(cfg: dict) -> list[Run]:
    return expand(cfg, str(out_dir(cfg) / "runs"))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def run_dir(cfg: dict, r: Run) -> Path:
    return out_dir(cfg) / "runs" / (r.alias_of or r.run_id)


# ------------------------------------------------------------------ run matrix
PLANS = {"core": {"baseline", "repeat", "diagnostic"}, "ablation": {"capacity_ablation", "fog_ablation"},
         "all": {"baseline", "repeat", "diagnostic", "capacity_ablation", "fog_ablation"}}


class MatrixIncompleteError(RuntimeError):
    pass


def select_runs(runs: list[Run], plan: str = "all", only: list[str] | None = None,
                seeds: list[int] | None = None) -> list[Run]:
    if plan not in PLANS:
        raise ValueError(f"--plan must be one of {sorted(PLANS)} (external baselines: see external_baselines)")
    out = [r for r in runs if r.group in PLANS[plan]]
    if only:
        out = [r for r in out if r.run_id in only or r.exp_id in only]
    if seeds:
        out = [r for r in out if r.seed in seeds]
    return out


def run_state(cfg: dict, r: Run) -> str:
    """done | running (interrupted, resumable) | stale (config changed) | missing | alias."""
    if r.alias_of:
        return "alias"
    d = out_dir(cfg) / "runs" / r.run_id
    if not (d / "run.json").exists():
        return "missing"
    rec = read_json(d / "run.json")
    if rec.get("config_hash") != r.config_hash:
        return "stale"
    if rec.get("status") == "done" and (d / "summary.json").exists():
        return "done"
    return "running"


def matrix_status(cfg: dict, plan: str = "all") -> dict:
    runs = select_runs(runs_of(cfg), plan)
    states = {r.run_id: run_state(cfg, r) for r in runs}
    missing = [k for k, v in states.items() if v not in ("done", "alias")]
    return {"plan": plan, "expected": len(runs), "complete": not missing, "missing": missing, "states": states}


def run_matrix(cfg: dict, only: list[str] | None = None, require_validation: bool = True, plan: str = "all",
               seeds: list[int] | None = None) -> list[dict]:
    from wkd_distill.train import train

    vpath = out_dir(cfg) / "input_validation.json"
    if require_validation:
        if not vpath.exists() or not read_json(vpath)["ok"]:
            raise RuntimeError("inputs not validated: run scripts/validate_inputs.py first")
        if read_json(vpath).get("config_sha256") != config_sha256(_clean(cfg)):
            raise RuntimeError("experiment config changed since validation: re-run validate_inputs.py")
    runs = select_runs(runs_of(cfg), plan, only, seeds)
    plan_rows = []
    for r in runs:
        d = out_dir(cfg) / "runs" / r.run_id
        manifest = {"run_id": r.run_id, "exp_id": r.exp_id, "mode": r.mode, "fog_variant": r.fog_variant,
                    "mixed_weather": r.mixed_weather, "diagnostic": r.diagnostic,
                    "student_arch": r.student_arch, "train_manifest": r.cfg["manifests"]["train"],
                    "seed": r.seed, "group": r.group, "alias_of": r.alias_of, "config_hash": r.config_hash,
                    "data": cfg["data"].get("revision"), "teachers": cfg["models"].get("teachers_revision"),
                    "weather": cfg["models"].get("weather_revision"),
                    "distill_code_commit": installed_vcs_commit("weather-kd-distill")}
        plan_rows.append(manifest)
        if cfg.get("dry_run"):
            continue
        if r.alias_of:
            write_json(d / "run.json", {**manifest, "status": f"alias of {r.alias_of} (identical config)"})
            continue
        state = run_state(cfg, r)
        if state == "done":
            LOG.info("skip %s (done)", r.run_id)
            continue
        if state == "stale":
            raise RuntimeError(f"{d} holds a run of a different config: move it away before re-running {r.run_id}")
        d.mkdir(parents=True, exist_ok=True)
        run_cfg = copy.deepcopy(r.cfg)
        if state == "running":       # interrupted: continue from runs/<id>/resume.pt (fingerprint-checked)
            run_cfg["train"]["resume"] = True
            LOG.info("resume %s", r.run_id)
        write_json(d / "run.json", {**manifest, "status": "running", "started": time.time()})
        summary = train(run_cfg)
        write_json(d / "run.json", {**manifest, "status": "done", "finished": time.time(),
                                    "best_val_mAP50_95": summary["best_val_mAP50_95"]})
    write_json(out_dir(cfg) / "run_plan.json", plan_rows)
    return plan_rows


def _clean(cfg: dict) -> dict:
    return {k: v for k, v in cfg.items() if not k.startswith("_") and k != "dry_run"}


# ------------------------------------------------------------------ evaluation
def gate_alphas(cfg: dict, r: Run, rel: DataRelease, manifest: str):
    """(rows, alpha (N, 4), lambda_kd (N,), teachers) of a run's gate on a held-out manifest, or None for no-KD runs."""
    import torch

    from wkd_data.constants import TEACHERS
    from wkd_distill.artifacts import load_artifacts
    from wkd_distill.gate import WEATHER_INPUT, TeacherGate

    if r.mode == "none":
        return None
    teachers = list(TEACHERS)
    rows = rel.manifest(manifest, limit=cfg.get("max_samples_per_manifest"))
    source = WEATHER_INPUT.get(r.mode)
    t_art, w_art = load_artifacts(r.cfg, rel, need_teachers=True, need_weather=source == "weathernet")
    _, feats, names = t_art.load(manifest, teachers, rows, allow_subset=True)
    if source == "weathernet":
        weather = w_art.load(manifest, rows, allow_subset=True)
    elif source == "manifest":  # E6 oracle
        weather = np.asarray([x["weather_multihot"] for x in rows], np.float32).clip(0, 1)
    else:
        weather = np.zeros((len(rows), len(rel.weather_labels)), np.float32)
    g = r.cfg["gate"]
    gate = TeacherGate(teachers, weather.shape[1], len(names), r.mode, hidden=g["hidden"],
                       temperature=g["temperature"], floor=g["floor"])
    if gate.learned:
        gate.load_state_dict(torch.load(run_dir(cfg, r) / "gate.pt", map_location="cpu", weights_only=False)["state_dict"])
    with torch.no_grad():
        a, lam = gate.eval()(torch.from_numpy(weather), torch.from_numpy(feats))
    return rows, a.numpy(), lam.numpy(), teachers


def _alpha_rows(r: Run, source: str, group: str, a: np.ndarray, teachers: list[str],
                lam: np.ndarray | None = None) -> list[dict]:
    arg = a.argmax(1)
    ent = -(a * np.log(np.clip(a, 1e-8, 1))).sum(1)
    out = []
    for k, t in enumerate(teachers):
        out.append({"run_id": r.run_id, "exp_id": r.exp_id, "mode": r.mode, "seed": r.seed, "source": source,
                    "group": group, "teacher": t, "n_images": int(len(a)), "mean_alpha": float(a[:, k].mean()),
                    "std_alpha": float(a[:, k].std()), "selected_count": int((arg == k).sum()),
                    "mean_entropy": float(ent.mean()),
                    "mean_lambda_kd": float(lam.mean()) if lam is not None and len(lam) else None})
    return out


def evaluate_all(cfg: dict) -> dict:
    from wkd_distill.artifacts import load_artifacts
    from wkd_distill.evaluate import benchmark, evaluate_checkpoint, model_size
    from wkd_distill.model import load_student

    rel = DataRelease.from_config(cfg)
    ecfg = cfg["evaluation"]
    res_dir = out_dir(cfg) / "results"
    per_weather, gate_rows, eff_rows = [], [], []
    bench_done: dict[str, dict] = {}
    runs = runs_of(cfg)
    for ood in OOD_MANIFESTS:
        if ood in ecfg["manifests"] + ecfg.get("optional_manifests", []):
            raise ValueError(f"{ood} is evaluated separately (evaluation.ood_manifest), never with the main protocols")
    eval_manifests = list(ecfg["manifests"]) + [m for m in ecfg.get("optional_manifests", []) if rel.has_manifest(m)]
    skipped = [m for m in ecfg.get("optional_manifests", []) if m not in eval_manifests]
    if skipped:
        LOG.info("optional evaluation manifests not in this data release, skipped: %s", skipped)
    for r in runs:
        d = run_dir(cfg, r)
        ckpt = d / "best.pt"
        if not ckpt.exists():
            LOG.warning("no checkpoint for %s, skipped", r.run_id)
            continue
        rows = evaluate_checkpoint(ckpt, rel, eval_manifests, r.cfg["train"].get("device", "auto"),
                                   limit=cfg.get("max_samples_per_manifest"),
                                   pr_score_threshold=ecfg.get("pr_score_threshold", 0.25),
                                   save_preds=res_dir / "predictions" / r.run_id)
        for row in rows:
            pcr = row.pop("per_class_recall")
            per_weather.append({"run_id": r.run_id, "exp_id": r.exp_id, "mode": r.mode, "fog_variant": r.fog_variant,
                                "mixed_weather": r.mixed_weather, "diagnostic": r.diagnostic,
                                "student_arch": r.student_arch, "seed": r.seed, "group": r.group, "manifest": row.pop("manifest"),
                                "subset": row.pop("group"), **row,
                                **{f"recall_{k.replace(' ', '_')}": v for k, v in pcr.items()}})
        # gate behaviour: training (last epoch) + optional held-out gate_analysis_manifests
        gs_path = d / "gate_stats.jsonl"
        gate_epochs = list(iter_jsonl(gs_path)) if gs_path.exists() else []
        if gate_epochs:
            last = gate_epochs[-1]
            for w, vals in last["per_weather_mean_alpha"].items():
                for t, v in vals.items():
                    if t not in ("n", "lambda_kd"):
                        gate_rows.append({"run_id": r.run_id, "exp_id": r.exp_id, "mode": r.mode, "seed": r.seed,
                                          "source": "train_last_epoch", "group": w, "teacher": t, "n_images": vals["n"],
                                          "mean_alpha": v, "selected_count": None, "std_alpha": None,
                                          "mean_entropy": last["mean_entropy"],
                                          "mean_lambda_kd": vals.get("lambda_kd"),
                                          "collapsed": last["collapse"]["collapsed"]})
        for man in ecfg.get("gate_analysis_manifests", []):
            try:
                ga = gate_alphas(cfg, r, rel, man)
            except Exception as e:  # noqa: BLE001 - analysis only; never blocks evaluation
                LOG.warning("gate analysis on %s for %s skipped: %s", man, r.run_id, e)
                ga = None
            if ga:
                grows, a, lam, teachers = ga
                gate_rows += _alpha_rows(r, man, "all", a, teachers, lam)
                tags = np.asarray([x.get("weather_protocol", x["weather"]) for x in grows])
                for tag in sorted(set(tags)):
                    gate_rows += _alpha_rows(r, man, tag, a[tags == tag], teachers, lam[tags == tag])
        model, meta = load_student(ckpt)
        key = sha256_obj({"arch": meta["arch"], "input_size": meta["input_size"], "nc": model.nc})
        if key not in bench_done:
            b = ecfg.get("benchmark", {})
            bench_done[key] = {**model_size(model), **benchmark(model, meta["input_size"], b.get("device", "auto"),
                                                                b.get("batch", 1), b.get("warmup", 20),
                                                                b.get("iters", 200), b.get("half", False)),
                               "benchmarked_run": r.run_id}
        eff_rows.append({"run_id": r.run_id, "exp_id": r.exp_id, "model": "student", "student_arch": r.student_arch,
                         **{k: v for k, v in bench_done[key].items()}})
    # ---- final step only: undefined-weather OOD, reported separately
    ood_rows = []
    ood = ecfg.get("ood_manifest")
    if ood:
        for r in runs:
            ckpt = run_dir(cfg, r) / "best.pt"
            if not ckpt.exists():
                continue
            for row in evaluate_checkpoint(ckpt, rel, [ood], r.cfg["train"].get("device", "auto"),
                                           limit=cfg.get("max_samples_per_manifest"),
                                           pr_score_threshold=ecfg.get("pr_score_threshold", 0.25)):
                row.pop("per_class_recall", None)
                ood_rows.append({"run_id": r.run_id, "exp_id": r.exp_id, "mode": r.mode, "fog_variant": r.fog_variant,
                                 "mixed_weather": r.mixed_weather, "diagnostic": r.diagnostic,
                                 "student_arch": r.student_arch, "seed": r.seed, "group": r.group,
                                 "manifest": row.pop("manifest"), "subset": row.pop("group"), **row})
    write_csv(res_dir / "metrics_ood.csv", ood_rows or [{"note": "no OOD evaluation"}])
    write_csv(res_dir / "metrics_per_weather.csv", per_weather)
    write_csv(res_dir / "gate_weight_analysis.csv", gate_rows or [{"note": "no multi-teacher runs"}])
    write_csv(res_dir / "latency_memory_modelsize.csv", eff_rows)
    t_art, w_art = load_artifacts(cfg, rel, need_teachers=True, need_weather=True)
    for art, name in ((t_art, "teacher_cross_weather.csv"), (w_art, "weather_metrics.csv"),
                      (w_art, "weather_validation_report.json")):
        try:
            shutil.copy2(art.file(name), res_dir / name)
        except FileNotFoundError:
            LOG.warning("%s not found in artifact", name)
    write_json(res_dir / "runtime.json", runtime_info())
    return {"n_rows": len(per_weather), "n_ood_rows": len(ood_rows), "results": str(res_dir),
            "eval_manifests": eval_manifests, "skipped_optional": skipped}


# ------------------------------------------------------------------ final tables + plots
DET = ("mAP50", "mAP50_95", "precision", "recall")
# one table per evaluation protocol, reported separately (plan section 8); ACDC rows appear only when built
PROTOCOL_TABLES = {
    "final_bdd_per_weather": [("bdd_test", "all", DET)] + [
        ("bdd_test", f"weather_protocol={w}", ("mAP50", "mAP50_95", "recall")) for w in ("benign", "rain", "fog", "snow")],
    "final_real_fog": [("bdd_real_fog_test", "all", DET), ("acdc_fog_test", "all", DET)],
    "final_synthetic_mixed": [("synthetic_rain_fog_test", "all", DET), ("synthetic_snow_fog_test", "all", DET)],
}
HEADLINE = "bdd_test/all/mAP50_95"


def protocol_tables(cfg: dict) -> dict:
    """``evaluation.tables`` ({table: [[manifest, subset, [metrics]?], ...]}) or the v4 tables above."""
    t = (cfg.get("evaluation") or {}).get("tables")
    if not t:
        return PROTOCOL_TABLES
    return {name: [(e[0], e[1], tuple(e[2]) if len(e) > 2 else DET) for e in rows] for name, rows in t.items()}


def table_keys(cfg: dict) -> list[tuple]:
    return [(man, sub, met) for keys in protocol_tables(cfg).values() for man, sub, mets in keys for met in mets]


def _f(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _col(man: str, sub: str, met: str) -> str:
    return f"{man}/{sub.replace('weather_protocol=', '')}/{met}"


def _methods(cfg: dict) -> tuple[list[str], dict[str, str]]:
    ex = cfg["experiments"]
    order = list(ex["baselines"]) + list(ex.get("capacity_ablation") or {}) + list(ex.get("fog_ablation") or {})
    modes = {**{k: describe(v) for k, v in ex["baselines"].items()},
             **{k: f"{describe(v)} (YOLO26n)" for k, v in (ex.get("capacity_ablation") or {}).items()},
             **{k: f"{ex.get('fog_ablation_mode', 'none')}/fog={v}" for k, v in (ex.get("fog_ablation") or {}).items()}}
    return order, modes


def final_table(cfg: dict, allow_partial: bool = False) -> list[dict]:
    """Aggregate over seeds.  Refuses while the expected matrix is incomplete (``allow_partial`` marks the tables
    as partial instead; smoke runs are always complete)."""
    st = matrix_status(cfg)
    if not st["complete"] and not allow_partial:
        raise MatrixIncompleteError(f"{len(st['missing'])} of {st['expected']} runs are not done: {st['missing'][:8]}")
    res = out_dir(cfg) / "results"
    write_json(res / "matrix_status.json", {**st, "partial": not st["complete"]})
    pw = read_csv(res / "metrics_per_weather.csv")
    eff = {r["run_id"]: r for r in read_csv(res / "latency_memory_modelsize.csv")}
    order, modes = _methods(cfg)
    diagnostic = set(cfg["experiments"].get("diagnostic", []))
    present = {(r["manifest"], r["subset"]) for r in pw}
    out = []
    for exp_id in order:
        rows = [r for r in pw if r["exp_id"] == exp_id]
        seeds = sorted({r["seed"] for r in rows})
        if not rows:
            continue
        rec = {"exp_id": exp_id, "method": modes[exp_id], "diagnostic": exp_id in diagnostic,
               "student_arch": rows[0].get("student_arch"), "n_seeds": len(seeds), "seeds": " ".join(seeds)}
        for man, sub, met in table_keys(cfg):
            if (man, sub) not in present:
                continue
            vals = [_f(r[met]) for r in rows if r["manifest"] == man and r["subset"] == sub]
            vals = [v for v in vals if v is not None]
            name = _col(man, sub, met)
            rec[name + "_mean"] = float(np.mean(vals)) if vals else None
            rec[name + "_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
        runs = sorted({r["run_id"] for r in rows})
        e = eff.get(runs[0], {})
        rec.update({"params_M": _f(e.get("params_M")), "size_mb_fp32": _f(e.get("size_mb_fp32")),
                    "latency_ms": _f(e.get("latency_ms_mean")), "fps": _f(e.get("fps")),
                    "peak_memory_mb": _f(e.get("peak_memory_mb"))})
        out.append(rec)
    write_csv(res / "final_comparison.csv", out or [{"note": "no runs evaluated"}])
    head = ("exp_id", "method", "diagnostic", "student_arch", "n_seeds")
    for table, keys in protocol_tables(cfg).items():
        cols = [_col(m, s_, met) + suf for m, s_, mets in keys if (m, s_) in present for met in mets
                for suf in ("_mean", "_std")]
        rows_t = [{k: r.get(k) for k in head + tuple(cols)} for r in out]
        write_csv(res / f"{table}.csv", rows_t if cols and rows_t else [{"note": "protocol not evaluated"}])
    # OOD: separate table, never merged into the per-weather comparison above
    opath = res / "metrics_ood.csv"
    ood = [r for r in read_csv(opath) if r.get("exp_id")] if opath.exists() else []
    ood_out = []
    for exp_id in order:
        rows = [r for r in ood if r["exp_id"] == exp_id and r["subset"] == "all"]
        if rows:
            rec = {"exp_id": exp_id, "method": modes[exp_id], "diagnostic": exp_id in diagnostic,
                   "manifest": rows[0]["manifest"], "n_seeds": len(rows)}
            for met in DET:
                vals = [v for v in (_f(r.get(met)) for r in rows) if v is not None]
                rec[f"{met}_mean"] = float(np.mean(vals)) if vals else None
                rec[f"{met}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else None
            ood_out.append(rec)
    write_csv(res / "final_ood.csv", ood_out or [{"note": "no OOD evaluation"}])
    return out


def make_plots(cfg: dict) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res = out_dir(cfg) / "results"
    pdir = res / "plots"
    pdir.mkdir(parents=True, exist_ok=True)
    final = read_csv(res / "final_comparison.csv")
    base_ids = [e for e in cfg["experiments"]["baselines"] if any(r["exp_id"] == e for r in final)]
    written = []
    # 1. per-weather recall + mAP per method (mean ± std across seeds)
    groups = [("bdd_test/all/mAP50", "BDD all mAP50"), ("bdd_test/benign/recall", "benign recall"),
              ("bdd_test/rain/recall", "rain recall"), ("bdd_test/fog/recall", "fog recall"),
              ("bdd_test/snow/recall", "snow recall"), ("bdd_real_fog_test/all/mAP50", "real fog mAP50"),
              ("acdc_fog_test/all/mAP50", "ACDC fog mAP50"), ("synthetic_rain_fog_test/all/mAP50", "syn rain+fog mAP50"),
              ("synthetic_snow_fog_test/all/mAP50", "syn snow+fog mAP50")]
    if (cfg.get("evaluation") or {}).get("plot_groups"):
        groups = [tuple(g) for g in cfg["evaluation"]["plot_groups"]]
    groups = [g for g in groups if any(g[0] + "_mean" in r for r in final)]
    fig, ax = plt.subplots(figsize=(12, 4.5))
    width = 0.8 / max(1, len(base_ids))
    by = {r["exp_id"]: r for r in final}
    for i, e in enumerate(base_ids):
        means = [_f(by[e].get(g + "_mean")) or 0 for g, _ in groups]
        stds = [_f(by[e].get(g + "_std")) or 0 for g, _ in groups]
        ax.bar(np.arange(len(groups)) + i * width, means, width, yerr=stds, capsize=2,
               label=f"{e} {describe(cfg['experiments']['baselines'][e])}")
    ax.set_xticks(np.arange(len(groups)) + width * (len(base_ids) - 1) / 2)
    ax.set_xticklabels([n for _, n in groups], rotation=15)
    ax.set_ylabel("score")
    ax.set_title("Student accuracy per weather protocol (mean ± std over seeds)")
    ax.legend(fontsize=8, ncol=3)
    fig.tight_layout()
    fig.savefig(pdir / "per_weather_comparison.png", dpi=150)
    plt.close(fig)
    written.append("per_weather_comparison.png")
    # 2. gate weights per weather (training + optional held-out manifests)
    gpath = res / "gate_weight_analysis.csv"
    g = [r for r in read_csv(gpath) if r.get("teacher")] if gpath.exists() else []
    for source in sorted({r["source"] for r in g}):
        sub = [r for r in g if r["source"] == source and r["mode"] in ("weather", "reliability", "combined", "oracle", "equal")]
        if not sub:
            continue
        runs = sorted({(r["exp_id"], r["run_id"]) for r in sub})
        fig, axes = plt.subplots(1, len(runs), figsize=(4.2 * len(runs), 3.6), squeeze=False)
        for ax, (exp_id, run_id) in zip(axes[0], runs):
            rr = [r for r in sub if r["run_id"] == run_id]
            tags = sorted({r["group"] for r in rr})
            teachers = sorted({r["teacher"] for r in rr})
            mat = np.array([[_f(next((r["mean_alpha"] for r in rr if r["group"] == t and r["teacher"] == k), 0)) or 0
                             for k in teachers] for t in tags])
            im = ax.imshow(mat, vmin=0, vmax=1, cmap="viridis")
            ax.set_xticks(range(len(teachers)), teachers, rotation=30, fontsize=8)
            ax.set_yticks(range(len(tags)), tags, fontsize=8)
            for (i, j), v in np.ndenumerate(mat):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="w", fontsize=7)
            ax.set_title(f"{run_id}", fontsize=9)
        fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label="mean α")
        fig.suptitle(f"Gate weights per weather ({source})")
        name = f"gate_weights_{source}.png"
        fig.savefig(pdir / name, dpi=150)
        plt.close(fig)
        written.append(name)
    # 3. accuracy vs latency (deployable students only)
    headline = (cfg.get("evaluation") or {}).get("headline", HEADLINE)
    fig, ax = plt.subplots(figsize=(5, 4))
    for r in final:
        x, y = _f(r.get("latency_ms")), _f(r.get(headline + "_mean"))
        if x is not None and y is not None:
            ax.scatter(x, y)
            ax.annotate(r["exp_id"], (x, y), fontsize=8)
    ax.set_xlabel("latency (ms, batch 1, student only)")
    ax.set_ylabel(headline)
    ax.set_title("Accuracy vs latency")
    fig.tight_layout()
    fig.savefig(pdir / "accuracy_vs_latency.png", dpi=150)
    plt.close(fig)
    written.append("accuracy_vs_latency.png")
    return written


def write_experiment_release(cfg: dict) -> dict:
    rel = DataRelease.from_config(cfg)
    m = cfg["models"]
    inputs = [rel.as_input_artifact(),
              {"repo_id": m.get("teachers_repo_id") or m.get("teachers_local_dir"), "revision": m.get("teachers_revision"),
               "repo_type": "model", "path": m.get("teachers_path")},
              {"repo_id": m.get("weather_repo_id") or m.get("weather_local_dir"), "revision": m.get("weather_revision"),
               "repo_type": "model", "path": m.get("weather_path")}]
    release = build_release("experiment", cfg.get("project", "weather-kd-v4"), inputs, config_sha256(_clean(cfg)),
                            int(cfg["seed"]), source_dir=Path(__file__).parent,
                            extra={"distill_code_commit": installed_vcs_commit("weather-kd-distill"),
                                   "distill_code_declared": (cfg.get("code") or {}).get("distill_commit"),
                                   "protocol": rel.release.get("protocol"), "protocol_file": cfg["protocol"],
                                   "runs": [r.run_id for r in runs_of(cfg)],
                                   "student_archs": sorted({r.student_arch for r in runs_of(cfg)}),
                                   "smoke": bool(cfg.get("smoke"))})
    write_release(out_dir(cfg) / "results" / "release.json", release)
    return release
