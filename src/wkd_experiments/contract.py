"""Validate every input artifact against the declared protocol-v4 contract BEFORE launching any run.

Rejected: data releases of other protocols, YOLO11 teacher artifacts, teacher sets other than
[T_benign, T_rain, T_fog, T_snow], hard teacher selection, FCOS/MobileNet students, online RandomFog
configurations, and any use of the undefined-weather OOD manifest before final evaluation.
"""
from __future__ import annotations

import re
from pathlib import Path

from wkd_data.constants import TEACHERS, WEATHER_LABELS, profile as data_profile
from wkd_data.detect_protocol import DETECTOR_FAMILY
from wkd_data.config import load_yaml
from wkd_data.reader import DataRelease
from wkd_data.release import installed_vcs_commit
from wkd_data.utils import is_commit_sha, read_json
from wkd_data.validate import check_fog_ablation

from .matrix import FOG_VARIANT_MANIFESTS, NOMIX_MANIFEST, arch_size, base_fog_variant, spec


class Checks:
    def __init__(self):
        self.items: list[dict] = []

    def add(self, name: str, ok: bool, detail: str = "") -> None:
        self.items.append({"check": name, "ok": bool(ok), "detail": detail})

    @property
    def ok(self) -> bool:
        return all(i["ok"] for i in self.items)


def validate_inputs(cfg: dict, config_dir: str | Path) -> dict:
    from wkd_distill.artifacts import ContractError, load_artifacts

    smoke = bool(cfg.get("smoke", False))
    c = Checks()
    protocol = load_yaml(Path(config_dir) / cfg["protocol"])
    prof_name = cfg["data"].get("profile", "v4")           # v4 (data-v4) or v6 (data-v6)
    prof = data_profile(prof_name)

    # 1. pinning
    for name, rev in (("data", cfg["data"].get("revision")), ("teachers", cfg["models"].get("teachers_revision")),
                      ("weather", cfg["models"].get("weather_revision")),
                      ("distill_code", (cfg.get("code") or {}).get("distill_commit"))):
        c.add(f"pinned.{name}", smoke or is_commit_sha(rev), f"{rev}")

    # 2. data release
    try:
        rel = DataRelease.from_config(cfg)
        rel.check_profile(prof_name, input_size=None if smoke else cfg["detection"]["input_size"], allow_fixture=smoke)
        c.add("data.compat", True, rel.manifest_version)
    except Exception as e:  # noqa: BLE001
        c.add("data.compat", False, str(e))
        return {"ok": False, "checks": c.items}
    base, ex = cfg["base"], cfg["experiments"]
    data_protocol = prof["protocol"] if (smoke and rel.is_fixture) else rel.release.get("protocol")
    c.add("protocol.version", protocol.get("protocol") == prof["protocol"] == data_protocol,
          f"config={protocol.get('protocol')} profile={prof_name} data={rel.release.get('protocol')}")
    c.add("protocol.class_map", protocol["class_map"] == cfg["detection"]["class_map"] == prof["class_map_version"],
          protocol["class_map"])
    arch = protocol["architecture"]
    c.add("protocol.input_size", smoke or arch["input_resolution"] == cfg["detection"]["input_size"]
          == base["student"]["input_size"], str(cfg["detection"]["input_size"]))
    c.add("protocol.student_family", base["student"].get("family") == arch["student_family"] == DETECTOR_FAMILY,
          str(base["student"].get("family")))
    st = cfg["students"]
    c.add("protocol.primary_student", arch_size(st["primary"]["arch"]) == arch["primary_student_arch"][-1:] == "s"
          and arch_size(base["student"]["arch"]) == "s", st["primary"]["arch"])
    c.add("protocol.capacity_student", arch_size(st["capacity_ablation"]["arch"]) ==
          arch["student_capacity_ablation_arch"][-1:] == "n", st["capacity_ablation"]["arch"])
    if not smoke:
        sha = protocol.get("pinned_versions", {}).get("pretrained_weights_sha256", {})
        for role in ("primary", "capacity_ablation"):
            h = str(st[role].get("pretrained_weights_sha256"))
            c.add(f"pinned.weights.{role}", h == sha.get(st[role]["arch"]) and re.fullmatch(r"[0-9a-f]{64}", h) is not None,
                  f"{st[role]['arch']} sha256={h}")
    c.add("protocol.fog_recipe", smoke or rel.release.get("fog_recipe_version") == protocol["fog"]["recipe_version"],
          str(rel.release.get("fog_recipe_version")))
    if prof_name == "v4":
        c.add("protocol.data_release_commit", smoke or bool(rel.release.get("protocol_commit")),
              f"data-v4 built under protocol commit {rel.release.get('protocol_commit')}")
    else:   # data-v6 is built by the WAMTD hub; release.json pins the hub commit of the builder instead
        c.add("protocol.data_release_commit", smoke or is_commit_sha(rel.release.get("source_git_commit")),
              f"{rel.name} built from hub commit {rel.release.get('source_git_commit')}")
    c.add("protocol.processed_repo", smoke or cfg["data"].get("repo_id") == protocol["datasets"]["processed_repo_id"],
          str(cfg["data"].get("repo_id")))
    c.add("protocol.baselines", protocol["baselines"] == ex["baselines"], "E0-E6 mapping")
    c.add("protocol.diagnostic", protocol.get("diagnostic", []) == ex.get("diagnostic", [])
          and all(spec(ex["baselines"][e])[0] == "oracle" for e in ex.get("diagnostic", [])), "E6 oracle diagnostic only")
    c.add("protocol.weather_labels", protocol.get("weather_labels") == WEATHER_LABELS == list(rel.weather_labels),
          str(rel.weather_labels))
    c.add("protocol.capacity_ablation", protocol["capacity_ablation"] == ex.get("capacity_ablation"), "N0/N2/N5 mapping")
    c.add("protocol.fog_ablation", protocol.get("fog_ablation") == ex.get("fog_ablation"), "F0/F1/F2 mapping")
    c.add("protocol.teachers", protocol["teachers"] == base["distill"]["teachers"] == TEACHERS,
          str(base["distill"]["teachers"]))
    c.add("protocol.seeds", smoke or (protocol["seeds"]["screening"] == ex["seeds"] and
                                      protocol["seeds"]["repeat_seeds"] == ex["repeat_seeds"] and
                                      protocol["seeds"]["repeat_experiments"] == ex.get("repeat_key_experiments")),
          "seeds")
    c.add("gate.soft_routing_only", "single_teacher" not in base["distill"] and
          all(spec(v)[0] != "single" for v in list(ex["baselines"].values()) + list((ex.get("capacity_ablation") or {}).values())),
          "no hard teacher selection")
    c.add("no_online_fog", "synthetic_fog_mode" not in base["distill"] and
          not any(k in base["train"] for k in ("hsv", "mosaic", "mixup", "random_crop", "perspective")),
          "fog variants are offline Module-1 manifests; only hflip online")
    ev = cfg["evaluation"]
    ood = protocol["evaluation"].get("ood_manifest")
    c.add("ood.final_only", ev.get("ood_manifest") == ood and ood not in
          ev["manifests"] + ev.get("optional_manifests", []) + ev.get("gate_analysis_manifests", [])
          + list(base["manifests"].values()),
          "undefined-weather OOD is evaluated last and reported separately")
    c.add("evaluation.protocol", ev["manifests"] == protocol["evaluation"]["manifests"]
          and ev.get("optional_manifests", []) == protocol["evaluation"].get("optional_manifests", []),
          str(ev["manifests"]))
    for man in ev["manifests"] + ([ood] if ood else []):
        c.add(f"evaluation.exists.{man}", rel.has_manifest(man), man)
    for man in ev.get("optional_manifests", []):
        c.add(f"evaluation.optional.{man}", True, "built" if rel.has_manifest(man) else "not built (skipped)")
    has_nomix = any(not spec(v)[1] for v in list(ex["baselines"].values()) + list((ex.get("capacity_ablation") or {}).values()))
    mixed = prof["mixed_conditions"]
    # E0: student_train without the mixed-weather assets, nothing else (v4 only: data-v6 has no mixed weather)
    if not has_nomix:
        c.add("nomix.matched", True, "no mixed_weather=false run in this matrix")
    else:
        try:
            full, nomix = rel.manifest(FOG_VARIANT_MANIFESTS["depth"]), rel.manifest(NOMIX_MANIFEST)
            expect = [r["sample_id"] for r in full if r["weather_protocol"] not in mixed]
            c.add("nomix.matched", [r["sample_id"] for r in nomix] == expect and
                  any(r["weather_protocol"] in mixed for r in full),
                  f"{len(nomix)} of {len(full)} rows (mixed removed)")
        except (FileNotFoundError, KeyError) as e:
            c.add("nomix.matched", False, f"{type(e).__name__}: {e}")
    # fog ablation: equal counts and identical source ids (F0/F1/F2), from the data release itself
    if not ex.get("fog_ablation"):
        c.add("fog_ablation.matched", True, f"no fog ablation in this matrix (fog variant {base_fog_variant(cfg)})")
    else:
        try:
            variants = {v: rel.manifest(FOG_VARIANT_MANIFESTS[v]) for v in ("none", "random", "depth")}
            errs = check_fog_ablation(variants, variants["depth"])
            c.add("fog_ablation.matched", not errs,
                  "; ".join(errs) or str({v: len(r) for v, r in variants.items()}))
        except (FileNotFoundError, KeyError) as e:
            c.add("fog_ablation.matched", False, f"{type(e).__name__}: {e}")

    # 3. teacher / weather artifacts built from THIS data revision and covering the student manifests
    try:
        t_art, w_art = load_artifacts(cfg, rel, need_teachers=True, need_weather=True)
        c.add("teachers.data_revision", True, str(t_art.describe()))
        c.add("weather.data_revision", True, str(w_art.describe()))
        teachers = list(TEACHERS)
        for man in (cfg["base"]["manifests"]["train"],):
            rows = rel.manifest(man, limit=cfg.get("max_samples_per_manifest"))
            t_art.load(man, teachers, rows, allow_subset=smoke)
            w_art.load(man, rows, allow_subset=smoke)
            c.add(f"caches.cover.{man}", True, f"{len(rows)} rows")
        for man in cfg["evaluation"].get("gate_analysis_manifests", []):
            mv = rel.manifest_version
            idx = t_art.file(f"teacher_targets/{mv}/{man}/index.json")
            c.add(f"caches.gate_analysis.{man}", Path(idx).exists(), str(idx))
        t_rel = t_art.release_json
        c.add("teachers.family", t_rel.get("family") == DETECTOR_FAMILY, str(t_rel.get("family")))
        c.add("teachers.four_teachers", t_rel.get("teacher_order") == TEACHERS, str(t_rel.get("teacher_order")))
        if t_rel.get("input_size") is not None:
            c.add("teachers.input_size", smoke or int(t_rel["input_size"]) == int(cfg["detection"]["input_size"]),
                  str(t_rel.get("input_size")))
        c.add("teachers.not_smoke", smoke or not t_rel.get("is_smoke"), "")
        c.add("weather.not_smoke", smoke or not w_art.release_json.get("is_smoke"), "")
    except (ContractError, FileNotFoundError, KeyError) as e:
        c.add("artifacts.contract", False, f"{type(e).__name__}: {e}")

    # 4. code revision
    installed = installed_vcs_commit("weather-kd-distill")
    declared = (cfg.get("code") or {}).get("distill_commit")
    c.add("code.distill_commit", smoke or installed == declared,
          f"installed={installed} declared={declared}")
    return {"ok": c.ok, "checks": c.items, "data_manifest_version": rel.manifest_version}


def load_validation(path: str | Path) -> dict:
    return read_json(path)
