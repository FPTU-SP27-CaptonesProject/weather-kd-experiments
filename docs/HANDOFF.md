# Handoff contract of weather-kd-experiments (Module 5 — fixed v4 matrix and evaluation)

Artifacts move between members **only** through handoff manifests: small YAML files that pin a Hub repository at
an immutable commit, list checksums, and say `validated: true`. Local paths and shared folders are never used.
Schema: `wkd_data.handoff` (`wkd-handoff-v1`), identical in every repository.

## 1. Inputs

| Input | Artifact | Permission | How it enters the run |
|---|---|---|---|
| data | `handoff-data-v4.yaml` | READ | `--input-lock` |
| teachers (E2–E6, N2, N5) | `handoff-teachers-v4.yaml` | READ | `--input-lock` |
| WeatherNet (E3, E5, N5) | `handoff-weather-v4.yaml` | READ | `--input-lock` |
| distill code + reference run | `handoff-distill-v4.yaml` | READ | `--input-lock` + `bootstrap_vast.sh --distill-handoff` |
| protocol | `configs/protocol-v4.yaml` of this repository | - | committed |

A handoff is accepted only if its protocol is `weather-kd-protocol-v4`, its class map `bdd10-v1`, its Hub revision and producer commit are 40-hex commits (no `main`, branch or tag), its checksums are sha256 values, `validated` is true, and all handoffs passed together agree on the upstream revisions they were built from.

Check the inputs before renting a large GPU:

```bash
python -m wkd_data.handoff validate --input $WKD_HANDOFF_DIR/handoff-data-v4.yaml $WKD_HANDOFF_DIR/handoff-teachers-v4.yaml $WKD_HANDOFF_DIR/handoff-weather-v4.yaml $WKD_HANDOFF_DIR/handoff-distill-v4.yaml --remote
./scripts/preflight.sh --input-lock $WKD_HANDOFF_DIR/handoff-data-v4.yaml --input-lock $WKD_HANDOFF_DIR/handoff-teachers-v4.yaml --input-lock $WKD_HANDOFF_DIR/handoff-weather-v4.yaml --input-lock $WKD_HANDOFF_DIR/handoff-distill-v4.yaml
```

`--remote` downloads `release.json` at the pinned revision and compares its sha256 (this also proves your token
can READ the input).

## 2. Output

* Artifact: `doancuavahk/weather-kd-bdd100k-acdc-processed` (dataset) : `artifacts/experiments/experiment-v4/` + `<HF_ORG>/weather-kd-students:experiment-v4/`.
* Handoff: `handoff-experiments-v4.yaml`, written to `$WKD_HANDOFF_DIR/`, to the run folder, and uploaded next to the
  artifact.
* Receiver: the report (final deliverable).
* Checksums: `release.json`, every `final_*.csv` / `metrics_*.csv`, `matrix_status.json`, `runtime.json`.
* Published only after: validate_inputs.py (protocol, pins, fairness, fog ablation, nomix, caches) passed; every expected run is done; tables separate BDD per weather, real fog, ACDC fog, synthetic mixed weather and OOD.

Example:

```yaml
handoff_schema: wkd-handoff-v1
kind: experiments
protocol: weather-kd-protocol-v4
producer: weather-kd-experiments
producer_git_commit: <40-hex commit of this repository (clean checkout)>
class_map: bdd10-v1
artifact:
  repo_id: <repo>
  repo_type: dataset
  revision: <40-hex Hub commit of the upload>
  path: <path in repo>
  release_json_sha256: <sha256>
files_sha256:
  release.json: <sha256>
  ...
inputs:
  data: {kind: data, repo_id: ..., revision: <40-hex>, release_json_sha256: <sha256>, handoff_sha256: <sha256>}
  teachers: {kind: teachers, repo_id: ..., revision: <40-hex>, release_json_sha256: <sha256>, handoff_sha256: <sha256>}
  weather: {kind: weather, repo_id: ..., revision: <40-hex>, release_json_sha256: <sha256>, handoff_sha256: <sha256>}
  distill: {kind: distill, repo_id: ..., revision: <40-hex>, release_json_sha256: <sha256>, handoff_sha256: <sha256>}
created_at: <UTC timestamp>
validated: true
extra:
  students: {repo_id: <HF_ORG>/weather-kd-students, revision: <40-hex>, path: experiment-v4}
```

## 3. Publish

`./scripts/run_real.sh` publishes the handoff as its last step. To publish (again) by hand from a clean checkout:

```bash
python scripts/publish_handoff.py --config <config> --input-lock ... --output-path $WKD_ROOT/out/<lock-id> 
python -m wkd_data.handoff validate --input $WKD_HANDOFF_DIR/handoff-experiments-v4.yaml --kind experiments --remote
```

Send the file (or its Hub URL) to the receiver. Never edit a published handoff: publish a new one.
