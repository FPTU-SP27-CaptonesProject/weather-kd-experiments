# weather-kd-experiments — Module 5: protocol v4, fixed matrix, evaluation, final tables

**Owner:** Member 5. Clone **only this repository**. You need four files from upstream:
`handoff-data-v4.yaml`, `handoff-teachers-v4.yaml`, `handoff-weather-v4.yaml` and `handoff-distill-v4.yaml`.
Vast.ai details: [docs/VASTAI.md](docs/VASTAI.md). Handoff contract: [docs/HANDOFF.md](docs/HANDOFF.md).

```text
data-v4 ─ teachers (YOLO26l ×4) ─ WeatherNet ─ weather-kd-distill@<commit from handoff-distill> ──> [experiments] ──> tables, plots, students
```

## 0. Protocol v6 (data-v6)

`configs/protocol-v6.yaml` + `configs/experiment-v6.yaml` run the matrix on `releases/data-v6`
(`data.profile: v6`): 2 classes (`Car`, `LargeVehicle`), real adverse-weather pools, box-aware synthetic fog.
Teachers, student, KD, gate, seeds and metrics are unchanged from v4. Decisions (2026-12-18):

- no synthetic mixed weather and one fog variant: **no E0 and no F0-F2**; E1 (no KD) is the baseline,
  N0 = no KD on YOLO26n; repeated seeds on E1 / E2 / E5;
- main table `final_in_distribution_per_weather` (`test_benign/rain/snow/fog`); reported separately:
  `final_acdc_unseen_source` (`test_acdc_*`), `final_compound_weather_real` (90 imgs, reference only) and
  `final_ood.csv` (`test_bdd_undefined`, overall mAP only, evaluated last).

`evaluation.tables`, `evaluation.plot_groups` and `evaluation.headline` in the experiment config replace the
built-in v4 tables; `base.distill.fog_variant` (v6 `box_depth`) is the fog variant of every run.
`validate_inputs.py` checks the release against the profile (`DataRelease.check_profile`) and skips the E0 / fog
ablation checks when the matrix has no such runs. Smoke tests still run on the v4 fixture.

## 1. Purpose and scope

Holds the immutable protocols: [configs/protocol-v4.yaml](configs/protocol-v4.yaml) is the **active**
specification, committed before any v4 artifact is built; `protocol-v1/v2/v3.yaml` are **legacy**, kept for
provenance only, and are never run. This module trains **only students** (the fixed matrix below, with the
`weather-kd-distill` commit named by the distill handoff), evaluates every run on the locked protocols and
publishes machine-readable results. It never retrains data, teachers or WeatherNet.

| ID | Student | Method | Train manifest | Seeds | Plan |
|---|---|---|---|---|---|
| E0 | YOLO26s | no mixed weather, no KD | `student_train_nomix` | 2027, 2028, 2029 | core |
| E1 | YOLO26s | mixed weather, no KD | `student_train` | 2027 | core |
| E2 | YOLO26s | equal four-teacher KD (alpha = 1/4, lambda_KD = 1) | `student_train` | 2027, 2028, 2029 | core |
| E3 | YOLO26s | weather-only gate (`p_weather`) | `student_train` | 2027 | core |
| E4 | YOLO26s | reliability-only gate | `student_train` | 2027 | core |
| E5 | YOLO26s | weather + reliability gate (main method) | `student_train` | 2027, 2028, 2029 | core |
| E6 | YOLO26s | oracle weather + reliability, **diagnostic only** | `student_train` | 2027 | core |
| N0 / N2 / N5 | YOLO26n | capacity ablation of E0 / E2 / E5 | as E0 / E2 / E5 | 2027 | ablation |
| F0 / F1 / F2 | YOLO26s | no KD on `student_train_fog_none` / `_fog_random` / `student_train` (F2 ≡ E1, aliased) | fog ablation | 2027 | ablation |
| X1 / X2 / X3 | — | external baselines (names TBD) | — | — | **not runnable** |

**External baselines X1 / X2 / X3 are `not runnable`.** No adapter, config or protocol-comparable evaluation
script exists yet (`external_baselines` in `configs/experiment-v4.yaml`). `--plan external-baselines` prints
this table and exits with code 3; no command in this README produces X results.

`matrix.check_fairness` enforces: E/F runs use YOLO26s and N runs YOLO26n; only declared fields vary
(`distill.mode`, `distill.mixed_weather` + its manifest, `seed`; `student.arch` + weight sha for N; the offline
fog manifest for F); no hard teacher selection; `oracle` is listed as diagnostic; F runs share one KD mode; no
run trains or selects on a test, OOD or teacher manifest. `validate_inputs` checks on the release itself that the
three fog manifests have equal counts and parent ids, that `student_train_nomix` = `student_train` minus mixed
rows, and that every locked evaluation manifest exists.

## 2. Inputs and permissions

| Input | Exact value | Used for | Permission |
|---|---|---|---|
| `handoff-data-v4.yaml` | processed repo @ revision | every run, all evaluation manifests | HF READ |
| `handoff-teachers-v4.yaml` | teachers repo @ revision | KD runs (E2–E6, N2/N5) + `teacher_cross_weather.csv` | HF READ |
| `handoff-weather-v4.yaml` | encoder repo @ revision | E3 / E5 / N5 gates + WeatherNet report | HF READ |
| `handoff-distill-v4.yaml` | `producer_git_commit` = the `weather-kd-distill` commit to install; its inputs must equal the three handoffs above | the training code of every run | file + GitHub READ |
| Student inits | `yolo26s.pt`, `yolo26n.pt` sha256 = `protocol-v4.yaml` values | E/F and N runs | public |

`configs/input.local.yaml` (copy of [configs/input.example.yaml](configs/input.example.yaml), git-ignored)
lists the four handoff paths, both weight sha256 and your output repos. The four handoffs must agree
(same data revision everywhere, the distill handoff built from the same teachers and WeatherNet revisions).

## 3. Outputs and receivers

| Output | Where | Receiver |
|---|---|---|
| `results/`: `metrics_per_weather.csv`, `final_bdd_per_weather.csv`, `final_real_fog.csv`, `final_synthetic_mixed.csv`, `metrics_ood.csv` + `final_ood.csv` (separate), `final_comparison.csv` (mean ± std over seeds + efficiency), copied teacher / WeatherNet reports, `gate_weight_analysis.csv`, `latency_memory_modelsize.csv`, `plots/`, `predictions/`, `runtime.json`, `release.json` | `doancuavahk/weather-kd-bdd100k-acdc-processed : artifacts/experiments/experiment-v4` @ upload commit | report authors |
| student checkpoints of every run | `output.students_repo_id : experiment-v4` | report / demo |
| `handoff-experiments-v4.yaml` (both upload revisions, the four input handoffs, environment lock) | `/workspace/handoffs/`, run folder, Hub | team / final report |

Every table carries a `diagnostic` column (true for E6).

## 4. Vast.ai prerequisites

* Your own Linux GPU instance (PyTorch CUDA template), SSH, persistent volume at `/workspace` —
  see [docs/VASTAI.md](docs/VASTAI.md). The matrix is the largest workload of the project; run it in plans.
* `HF_TOKEN` in the shell: READ on the data / teachers / WeatherNet repos, WRITE on the results path and the
  students repo.
* `WKD_GITHUB_ORG` exported: the bootstrap installs `weather-kd-data@v4.0.0` and `weather-kd-distill` at the
  commit of the distill handoff.

Environment (same matrix in every module README):

| Component | Version | Pinned in |
|---|---|---|
| Image | Vast.ai PyTorch (CUDA) template; record its digest in the root README | root README |
| Python | 3.10 – 3.12 | `bootstrap_vast.sh` |
| PyTorch / torchvision | ≥ 2.2, < 3 / ≥ 0.17 (template CUDA build) | `pyproject.toml` |
| Ultralytics | 8.4.228 (Modules 2, 4, 5) — checked at run time | `pyproject.toml` |
| huggingface_hub | ≥ 0.24, < 2 | `pyproject.toml` |
| transformers (depth) | ≥ 4.45, < 5 (Module 1 only) | `[depth]` extra |
| `wkd_data` | `weather-kd-data` tag `v4.0.0` | `requirements-org.txt` |
| `wkd_distill` | commit in `handoff-distill-v4.yaml` | `bootstrap_vast.sh --distill-handoff` |

## 5. Quick start (empty instance)

```bash
export WKD_GITHUB_ORG=...                 # GitHub org of the team
export HF_TOKEN=...                       # this shell only, never in a file
mkdir -p /workspace/weather-kd-experiments && cd /workspace/weather-kd-experiments
git clone https://github.com/$WKD_GITHUB_ORG/weather-kd-experiments.git && cd weather-kd-experiments
git checkout v4.0.0                       # or the commit your team pinned
cp .env.example .env
mkdir -p /workspace/handoffs && cp <received>/handoff-{data,teachers,weather,distill}-v4.yaml /workspace/handoffs/
./scripts/bootstrap_vast.sh --distill-handoff /workspace/handoffs/handoff-distill-v4.yaml
cp configs/input.example.yaml configs/input.local.yaml && nano configs/input.local.yaml
```

## 6. Smoke test (before any real run)

```bash
./scripts/run_smoke.sh
```

Runs `pytest`, then `scripts/smoke_test.py` on the data-v4 fixture (with the optional ACDC fog set): validate
inputs, the full matrix (E0–E6, seed repeats, N0/N2/N5, F0/F1, F2 aliased to E1) at 1 epoch / 160 px, evaluate
every run (OOD last), write tables, plots and release, and check that every output file exists. CPU, no token.

## 7. Real run, checkpoint / resume, upload

```bash
L="--input-lock configs/input.local.yaml"
./scripts/preflight.sh $L                          # four handoffs, consistency, read/write access, CUDA, pins
./scripts/run_real.sh  $L --plan core --dry-run     # prints the planned runs
./scripts/run_real.sh  $L --plan core [--profile rtx-4090]       # E0–E6 + E0/E2/E5 seed repeats
./scripts/run_real.sh  $L --plan core --seed 2028                # optional: one seed at a time
./scripts/run_real.sh  $L --plan ablation                        # N0/N2/N5 + F0/F1 (F2 aliased)
./scripts/run_real.sh  --plan external-baselines                 # X1–X3: prints "not runnable", exit 3
```

Transaction (`/workspace/weather-kd-experiments/runs/<run-id>/run.json`, output `out/<lock-id>/`):
`preflight` → `validate` (must print `INPUTS OK`) → `matrix-<plan>[-seed-…]` → (only when the **whole**
expected matrix is done) `evaluate` → `publish` → `SUCCESS`.

* Every invocation with the same four handoffs joins **one** transaction and one output folder; finished runs
  are skipped. `run_matrix.py` refuses to start if the config changed after validation.
* **Resume:** just run the same command again. An interrupted student run continues from its `resume.pt`
  (full state, fingerprint of config + handoffs). A run folder whose config hash differs from the current
  config (the experiment config was edited) is `stale`: the matrix stops instead of mixing it in. Other
  handoffs always give another `out/<lock-id>/` folder. `--new-run` starts a new transaction.
* `python scripts/matrix_status.py --config configs/experiment-v4.yaml $L` lists every expected run as
  done / running / stale / missing / alias (exit 10 while incomplete); `./scripts/status.sh` adds the resume command.
* Evaluation and publication refuse an incomplete matrix. `publish_results.py --allow-partial` writes a
  local partial table for inspection and never uploads it.
* `--profile rtx-4090` applies [configs/gpu-profiles/rtx-4090.yaml](configs/gpu-profiles/rtx-4090.yaml);
  its values are **not benchmarked**.

## 8. Verify and hand off

Reporting rules (checked by `validate_inputs` / `evaluate_all`):

* Same frozen manifests, class map `bdd10-v1` and inference protocol `yolo26-end2end-topk-v1` for every run.
* Protocols reported separately: BDD benign / rain / fog / snow (`bdd_test` by `weather_protocol`), BDD real
  fog, ACDC fog (optional, 8 shared classes, only if data-v4 built it), synthetic rain+fog and snow+fog.
* Undefined-weather OOD is evaluated last, reported separately, never averaged and never used for selection.
* Model selection uses `student_val` mAP50-95 only. E6 is an upper bound, never the headline result.
* Report teacher specialisation and WeatherNet quality **before** student gains; compare E0/E2/E5 with
  N0/N2/N5 to separate capacity from distillation.

```bash
python -m wkd_data.handoff validate --input /workspace/handoffs/handoff-experiments-v4.yaml --kind experiments --remote
```

## 9. Troubleshooting and safe cleanup

| Symptom | Fix |
|---|---|
| `pass --distill-handoff ...` at bootstrap | give the distill handoff: the code commit comes from it |
| `input lock rejected: ... inconsistent` | the distill handoff was built from other teachers / WeatherNet / data revisions: ask Member 4 |
| `pinned.*` / `pinned.weights.*` in `validate_inputs` | a placeholder or a YOLO26 sha256 that differs from `protocol-v4.yaml` |
| `fog_ablation.matched` / `nomix.matched` | the data release is inconsistent: report to Member 1 |
| `artifacts.contract` | an artifact comes from another data revision or protocol |
| `MatrixIncompleteError` | run the missing plan(s); see `matrix_status.py` |
| `... holds a run of a different config` | the experiment config changed after that run: restore the config, or move that run folder out of `out/<lock-id>/runs/` |

Cleanup: only after `SUCCESS` and the remote validation, delete `resume.pt` / `last.pt` of finished runs.
Never delete published results or checkpoints on the Hub.
