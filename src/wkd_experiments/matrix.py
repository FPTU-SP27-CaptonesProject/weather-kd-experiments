"""Expand the v4 experiment config into concrete, fair runs.

    E0  no mixed weather, no KD      (mode none, student_train_nomix)
    E1  mixed weather, no KD         (mode none, student_train)
    E2  equal four-teacher KD        (alpha = 1/4, lambda_kd = 1)
    E3  weather-only gate            (p_weather from the frozen WeatherNet)
    E4  reliability-only gate
    E5  weather + reliability gate   (main method)
    E6  oracle weather + reliability (manifest multi-hot; diagnostic only, never the headline result)
    N0/N2/N5  capacity ablation YOLO26n of E0 / E2 / E5
    F0/F1/F2  offline fog ablation (YOLO26s, mode none, mixed weather on): student_train_fog_none /
              _fog_random / student_train (same parents and counts; F2 == E1 and is aliased, not re-trained)

An experiment spec is either a distill mode (``E2: equal``) or a mapping ``{mode: none, mixed_weather: false}``.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path

from wkd_data.config import deep_merge
from wkd_data.utils import sha256_obj

FOG_VARIANT_MANIFESTS = {"depth": "student_train", "random": "student_train_fog_random",
                         "none": "student_train_fog_none",
                         "box_depth": "student_train"}   # data-v6: box-aware fog is the only variant (no F runs)
NOMIX_MANIFEST = "student_train_nomix"
OOD_MANIFEST = "undefined_weather_ood_test"               # v4
OOD_MANIFESTS = (OOD_MANIFEST, "test_bdd_undefined")      # v4, v6: no trusted weather label, evaluated last
DIAGNOSTIC_MODES = {"oracle"}

# keys allowed to differ between any two runs, and the extra keys each ablation group may vary
ALWAYS_VARYING = {("distill", "mode"), ("distill", "mixed_weather"), ("manifests", "train"), ("seed",),
                  ("output", "path")}
GROUP_VARYING = {
    "capacity_ablation": {("student", "arch"), ("student", "pretrained_weights_sha256")},
    "fog_ablation": {("distill", "fog_variant")},
}
STUDENT_OF_GROUP = {"baseline": "primary", "repeat": "primary", "fog_ablation": "primary", "diagnostic": "primary",
                    "capacity_ablation": "capacity_ablation"}


class FairnessError(ValueError):
    pass


def train_manifest(fog_variant: str = "depth", mixed_weather: bool = True) -> str:
    """Same rule as ``wkd_distill.data.train_manifest_for`` (kept here so the matrix can be checked offline)."""
    if not mixed_weather:
        if fog_variant == "box_depth":
            raise FairnessError("data-v6 has no synthetic mixed weather: E0 is merged into E1 (mixed_weather must be true)")
        if fog_variant != "depth":
            raise FairnessError("mixed_weather=false (E0) is only defined for fog_variant=depth")
        return NOMIX_MANIFEST
    return FOG_VARIANT_MANIFESTS[fog_variant]


def base_fog_variant(exp_cfg: dict | None) -> str:
    """Offline fog variant of every non-F run: ``base.distill.fog_variant`` (v4 ``depth``, v6 ``box_depth``)."""
    return str(((exp_cfg or {}).get("base") or {}).get("distill", {}).get("fog_variant", "depth"))


def spec(value) -> tuple[str, bool]:
    """Experiment spec -> (distill mode, mixed_weather)."""
    if isinstance(value, dict):
        return str(value["mode"]), bool(value.get("mixed_weather", True))
    return str(value), True


def describe(value) -> str:
    mode, mixed = spec(value)
    return mode if mixed else f"{mode} (no mixed weather)"


@dataclass
class Run:
    run_id: str
    exp_id: str
    mode: str
    fog_variant: str
    seed: int
    group: str                      # baseline | repeat | diagnostic | capacity_ablation | fog_ablation
    student_arch: str = ""
    mixed_weather: bool = True
    alias_of: str | None = None     # identical config already run under another id
    cfg: dict = field(default_factory=dict)

    @property
    def config_hash(self) -> str:
        return sha256_obj({k: v for k, v in self.cfg.items() if k != "output"})

    @property
    def diagnostic(self) -> bool:
        return self.mode in DIAGNOSTIC_MODES


def arch_size(arch: str) -> str:
    """'yolo26s.pt' / 'yolo26s.yaml' -> 's'."""
    stem = Path(str(arch)).stem.lower()
    return stem[len("yolo26"):] if stem.startswith("yolo26") else ""


def run_config(exp_cfg: dict, mode: str, fog_variant: str, seed: int, out_path: str, student: dict,
               mixed_weather: bool = True) -> dict:
    cfg = copy.deepcopy(exp_cfg["base"])
    for k in ("data", "models", "smoke", "max_samples_per_manifest"):
        if k in exp_cfg:
            cfg[k] = copy.deepcopy(exp_cfg[k])
    return deep_merge(cfg, {"seed": seed,
                            "distill": {"mode": mode, "fog_variant": fog_variant, "mixed_weather": mixed_weather},
                            "manifests": {"train": train_manifest(fog_variant, mixed_weather)},
                            "student": {"arch": student["arch"],
                                        "pretrained_weights_sha256": student.get("pretrained_weights_sha256")},
                            "output": {"path": out_path}})


def expand(exp_cfg: dict, runs_dir: str) -> list[Run]:
    e = exp_cfg["experiments"]
    students = exp_cfg["students"]
    runs: dict[str, Run] = {}

    def add(exp_id, value, fog, seed, group):
        run_id = f"{exp_id}_s{seed}"
        if run_id in runs:
            return
        mode, mixed = spec(value)
        st = students[STUDENT_OF_GROUP[group]]
        cfg = run_config(exp_cfg, mode, fog, seed, f"{runs_dir}/{run_id}", st, mixed)
        runs[run_id] = Run(run_id, exp_id, mode, fog, seed, group, st["arch"], mixed, cfg=cfg)

    base = e["baselines"]
    fog0 = base_fog_variant(exp_cfg)
    diagnostic = set(e.get("diagnostic", []))
    for seed in e["seeds"]:
        for exp_id, value in base.items():
            add(exp_id, value, fog0, seed, "diagnostic" if exp_id in diagnostic else "baseline")
    for exp_id in e.get("repeat_key_experiments", []):
        for seed in e.get("repeat_seeds", []):
            add(exp_id, base[exp_id], fog0, seed, "repeat")
    for exp_id, value in (e.get("capacity_ablation") or {}).items():
        for seed in e["seeds"]:
            add(exp_id, value, fog0, seed, "capacity_ablation")
    for exp_id, fog in (e.get("fog_ablation") or {}).items():
        add(exp_id, e.get("fog_ablation_mode", "none"), fog, int(e["seeds"][0]), "fog_ablation")

    seen: dict[str, str] = {}
    for r in runs.values():
        h = r.config_hash
        if h in seen:
            r.alias_of = seen[h]
        else:
            seen[h] = r.run_id
    check_fairness(list(runs.values()), exp_cfg)
    return list(runs.values())


def _flatten(d: dict, prefix=()) -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flatten(v, prefix + (k,)))
        else:
            out[prefix + (k,)] = v
    return out


def check_fairness(runs: list[Run], exp_cfg: dict | None = None) -> None:
    """Protocol-v4 fairness rules.

    * every E/F run uses the primary student (YOLO26s), every N run the capacity student (YOLO26n);
    * only declared fields vary: mode, mixed-weather switch (and its train manifest) and seed everywhere, student
      arch for N runs, offline fog manifest for F runs;
    * no hard teacher selection; the oracle mode is diagnostic only;
    * no run trains or selects on a test / OOD / teacher manifest; F runs keep one distill mode.
    (Equal counts / identical parent ids of the fog manifests are checked against the data release in
    :func:`wkd_experiments.contract.validate_inputs`.)
    """
    if not runs:
        return
    errs = []
    fog0 = base_fog_variant(exp_cfg)
    for r in runs:
        d = r.cfg["distill"]
        size = arch_size(r.cfg["student"]["arch"])
        if r.exp_id.startswith(("E", "F")) and size != "s":
            errs.append(f"{r.run_id}: primary-matrix runs must use YOLO26s, got {r.cfg['student']['arch']}")
        if r.exp_id.startswith("N") and size != "n":
            errs.append(f"{r.run_id}: capacity-ablation runs must use YOLO26n, got {r.cfg['student']['arch']}")
        if r.group != "fog_ablation" and d.get("fog_variant", "depth") != fog0:
            errs.append(f"{r.run_id}: only F runs may change the offline fog variant")
        if d.get("mode") == "single" or "single_teacher" in d:
            errs.append(f"{r.run_id}: hard teacher selection is not part of protocol v4")
        if d.get("mode") in DIAGNOSTIC_MODES and r.group not in ("diagnostic", "repeat"):
            errs.append(f"{r.run_id}: mode {d.get('mode')} is diagnostic only (list it in experiments.diagnostic)")
        for k in ("train", "val"):
            if not str(r.cfg["manifests"][k]).startswith("student_"):
                errs.append(f"{r.run_id}: manifests.{k}={r.cfg['manifests'][k]} is not a student_* manifest")
        try:
            expected = train_manifest(d.get("fog_variant", "depth"), d.get("mixed_weather", True))
        except (FairnessError, KeyError) as e:
            errs.append(f"{r.run_id}: {e}")
        else:
            if r.cfg["manifests"]["train"] != expected:
                errs.append(f"{r.run_id}: train manifest does not match its fog variant / mixed-weather switch")
    fog_modes = {(r.cfg["distill"]["mode"], r.cfg["distill"].get("mixed_weather", True))
                 for r in runs if r.group == "fog_ablation"}
    if len(fog_modes) > 1:
        errs.append(f"fog ablation runs must share one distill mode, got {sorted(fog_modes)}")
    ref = next((r for r in runs if r.group == "baseline"), runs[0])
    ref_flat = _flatten(ref.cfg)
    for r in runs:
        cur = _flatten(r.cfg)
        allowed = ALWAYS_VARYING | GROUP_VARYING.get(r.group, set())
        diff = {k for k in set(ref_flat) | set(cur) if ref_flat.get(k) != cur.get(k)} - allowed
        if diff:
            errs.append(f"run {r.run_id} differs from {ref.run_id} in non-experimental keys: "
                        f"{sorted('.'.join(k) for k in diff)}")
    if exp_cfg is not None:
        ev = exp_cfg.get("evaluation", {})
        used = ev.get("manifests", []) + ev.get("optional_manifests", []) + ev.get("gate_analysis_manifests", [])
        for ood in OOD_MANIFESTS:
            if ood in used:
                errs.append(f"{ood} must only be evaluated last, via evaluation.ood_manifest")
        ex = exp_cfg.get("experiments", {})
        for exp_id in ex.get("diagnostic", []):
            if spec(ex["baselines"].get(exp_id, "none"))[0] not in DIAGNOSTIC_MODES:
                errs.append(f"diagnostic experiment {exp_id} must use one of {sorted(DIAGNOSTIC_MODES)}")
    if errs:
        raise FairnessError("; ".join(errs))
