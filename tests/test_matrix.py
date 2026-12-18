import copy
from pathlib import Path

import pytest

from wkd_data.config import load_yaml
from wkd_data.constants import TEACHERS, WEATHER_LABELS
from wkd_experiments.matrix import FairnessError, check_fairness, expand

CONFIGS = Path(__file__).parents[1] / "configs"
CFG = load_yaml(CONFIGS / "experiment-v4.yaml")
PROTO = load_yaml(CONFIGS / "protocol-v4.yaml")


def runs(cfg=None):
    return {r.run_id: r for r in expand(copy.deepcopy(cfg or CFG), "runs")}


def test_matrix_expansion_e0_to_e6_and_aliasing():
    rs = runs()
    assert {f"E{i}_s2027" for i in range(7)} <= set(rs)
    assert {"E0_s2028", "E0_s2029", "E2_s2028", "E2_s2029", "E5_s2028", "E5_s2029"} <= set(rs)
    assert "E1_s2028" not in rs and "E6_s2028" not in rs
    assert {"N0_s2027", "N2_s2027", "N5_s2027"} <= set(rs)
    # E0 = no mixed weather, no KD;  E1 = mixed weather, no KD
    e0, e1 = rs["E0_s2027"], rs["E1_s2027"]
    assert (e0.mode, e0.mixed_weather, e0.cfg["manifests"]["train"]) == ("none", False, "student_train_nomix")
    assert (e1.mode, e1.mixed_weather, e1.cfg["manifests"]["train"]) == ("none", True, "student_train")
    assert rs["N0_s2027"].cfg["manifests"]["train"] == "student_train_nomix"
    # E6 oracle is diagnostic only
    assert rs["E6_s2027"].mode == "oracle" and rs["E6_s2027"].diagnostic and rs["E6_s2027"].group == "diagnostic"
    assert not any(r.diagnostic for r in rs.values() if r.exp_id != "E6")
    # fog ablation: F2 (depth fog, mixed weather, no KD) is identical to E1
    assert rs["F2_s2027"].alias_of == "E1_s2027"
    assert rs["F0_s2027"].cfg["manifests"]["train"] == "student_train_fog_none"
    assert rs["F1_s2027"].cfg["manifests"]["train"] == "student_train_fog_random"
    assert len(rs) == 7 + 6 + 3 + 3


def test_modes_match_plan():
    rs = runs()
    want = {"E0": "none", "E1": "none", "E2": "equal", "E3": "weather", "E4": "reliability", "E5": "combined",
            "E6": "oracle", "N0": "none", "N2": "equal", "N5": "combined"}
    for r in rs.values():
        if r.exp_id in want:
            assert r.mode == want[r.exp_id], r.run_id
        assert r.cfg["distill"]["mode"] != "single" and "single_teacher" not in r.cfg["distill"]


def test_primary_runs_use_yolo26s_and_capacity_runs_yolo26n():
    for r in runs().values():
        arch = r.cfg["student"]["arch"]
        assert arch == ("yolo26n.pt" if r.exp_id.startswith("N") else "yolo26s.pt"), r.run_id
        assert r.cfg["distill"]["teachers"] == TEACHERS


def test_fairness_rejects_budget_differences():
    rs = list(runs().values())
    rs[3].cfg["train"]["epochs"] = 99
    with pytest.raises(FairnessError, match="train.epochs"):
        check_fairness(rs)


@pytest.mark.parametrize("run_id,key,value", [
    ("E3_s2027", ("student", "arch"), "yolo26n.pt"),          # E run on the wrong student
    ("N2_s2027", ("student", "arch"), "yolo26s.pt"),          # N run on the wrong student
    ("E5_s2027", ("distill", "fog_variant"), "random"),       # fog variant changed outside the F group
    ("E2_s2027", ("manifests", "val"), "undefined_weather_ood_test"),
    ("E2_s2027", ("manifests", "val"), "teacher_benign_val"),
    ("E1_s2027", ("manifests", "train"), "student_train_nomix"),   # manifest without the mixed-weather switch
    ("F0_s2027", ("distill", "mode"), "combined"),            # fog ablation must keep one KD mode
    ("E4_s2027", ("distill", "mode"), "oracle"),              # oracle outside the diagnostic group
    ("E2_s2027", ("distill", "mode"), "single"),              # hard selection
])
def test_fairness_rejects_undeclared_variation(run_id, key, value):
    rs = runs()
    rs[run_id].cfg[key[0]][key[1]] = value
    with pytest.raises(FairnessError):
        check_fairness(list(rs.values()), CFG)


def test_ood_not_in_main_evaluation():
    for key in ("manifests", "optional_manifests"):
        cfg = copy.deepcopy(CFG)
        cfg["evaluation"][key].append("undefined_weather_ood_test")
        with pytest.raises(FairnessError, match="undefined_weather_ood_test"):
            expand(cfg, "runs")


def test_protocol_v4_matches_experiment_and_old_protocols_are_untouched():
    assert PROTO["protocol"] == "weather-kd-protocol-v4"
    assert TEACHERS == ["T_benign", "T_rain", "T_fog", "T_snow"]
    assert PROTO["teachers"] == TEACHERS == CFG["base"]["distill"]["teachers"] == PROTO["gate"]["alpha_teachers"]
    assert PROTO["weather_labels"] == WEATHER_LABELS == ["benign", "rain", "fog", "snow"]
    assert PROTO["baselines"] == CFG["experiments"]["baselines"]
    assert PROTO["diagnostic"] == CFG["experiments"]["diagnostic"] == ["E6"]
    assert PROTO["capacity_ablation"] == CFG["experiments"]["capacity_ablation"]
    assert PROTO["fog_ablation"] == CFG["experiments"]["fog_ablation"]
    assert PROTO["seeds"]["repeat_seeds"] == CFG["experiments"]["repeat_seeds"]
    assert PROTO["seeds"]["repeat_experiments"] == CFG["experiments"]["repeat_key_experiments"]
    assert PROTO["architecture"]["input_resolution"] == CFG["detection"]["input_size"] == CFG["base"]["student"]["input_size"]
    assert PROTO["gate"]["routing"] == "soft_only" and PROTO["gate"]["lambda_kd"] == "sigmoid"
    assert PROTO["datasets"]["external_detection_archive_required"] is False
    assert PROTO["evaluation"]["manifests"] == CFG["evaluation"]["manifests"]
    assert PROTO["evaluation"]["optional_manifests"] == CFG["evaluation"]["optional_manifests"] == ["acdc_fog_test"]
    assert CFG["data"]["repo_id"] == PROTO["datasets"]["processed_repo_id"]
    for old in ("protocol-v1.yaml", "protocol-v2.yaml", "protocol-v3.yaml"):
        assert (CONFIGS / old).exists()


def test_plans_select_disjoint_groups_and_seeds():
    from wkd_experiments.pipeline import select_runs

    rs = list(runs().values())
    core = {r.exp_id for r in select_runs(rs, "core")}
    abl = {r.exp_id for r in select_runs(rs, "ablation")}
    assert core == {f"E{i}" for i in range(7)} and abl == {"N0", "N2", "N5", "F0", "F1", "F2"}
    assert {r.run_id for r in select_runs(rs, "core", seeds=[2028])} == {"E0_s2028", "E2_s2028", "E5_s2028"}
    with pytest.raises(ValueError):
        select_runs(rs, "external-baselines")


def test_aggregate_refuses_incomplete_matrix(tmp_path):
    from wkd_experiments.pipeline import MatrixIncompleteError, final_table, matrix_status

    cfg = copy.deepcopy(CFG)
    cfg["output"]["path"] = str(tmp_path)
    st = matrix_status(cfg)
    assert not st["complete"] and st["expected"] == 19 and st["states"]["F2_s2027"] == "alias"
    with pytest.raises(MatrixIncompleteError):
        final_table(cfg)


def test_external_baselines_are_declared_not_runnable():
    xb = CFG["external_baselines"]
    assert set(xb) == {"X1", "X2", "X3"} and all(v["status"] == "not_runnable" for v in xb.values())


# ------------------------------------------------------------------ protocol v6 (data-v6)
CFG6 = load_yaml(CONFIGS / "experiment-v6.yaml")
PROTO6 = load_yaml(CONFIGS / "protocol-v6.yaml")


def test_v6_matrix_no_e0_no_f_runs_box_fog():
    runs = {r.run_id: r for r in expand(copy.deepcopy(CFG6), "runs")}
    exps = {r.exp_id for r in runs.values()}
    assert exps == {"E1", "E2", "E3", "E4", "E5", "E6", "N0", "N2", "N5"}
    assert all(r.cfg["distill"]["fog_variant"] == "box_depth" and r.cfg["manifests"]["train"] == "student_train"
               for r in runs.values())
    assert {r.run_id for r in runs.values() if r.group == "repeat"} == {
        f"{e}_s{s}" for e in ("E1", "E2", "E5") for s in (2028, 2029)}


def test_v6_mixed_weather_false_refused():
    cfg = copy.deepcopy(CFG6)
    cfg["experiments"]["baselines"]["E0"] = {"mode": "none", "mixed_weather": False}
    with pytest.raises(FairnessError):
        expand(cfg, "runs")


def test_v6_ood_and_protocol_match():
    ev = CFG6["evaluation"]
    assert ev["ood_manifest"] == PROTO6["evaluation"]["ood_manifest"] == "test_bdd_undefined"
    assert ev["manifests"] == PROTO6["evaluation"]["manifests"]
    assert PROTO6["baselines"] == CFG6["experiments"]["baselines"]
    assert PROTO6["capacity_ablation"] == CFG6["experiments"]["capacity_ablation"]
    assert PROTO6.get("fog_ablation") is None and CFG6["experiments"].get("fog_ablation") is None
    cfg = copy.deepcopy(CFG6)
    cfg["evaluation"]["manifests"].append("test_bdd_undefined")
    with pytest.raises(FairnessError):
        expand(cfg, "runs")


def test_v6_tables_from_config():
    from wkd_experiments.pipeline import protocol_tables, table_keys

    t = protocol_tables(CFG6)
    assert list(t) == ["final_in_distribution_per_weather", "final_acdc_unseen_source", "final_compound_weather_real"]
    assert ("test_fog", "all", "mAP50_95") in table_keys(CFG6)
    assert "final_bdd_per_weather" in protocol_tables(CFG)   # v4 default unchanged
