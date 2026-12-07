#!/usr/bin/env bash
# Real run of Module 5 (Member 5): data + teachers + WeatherNet + distill handoffs -> the fixed v4 matrix ->
# evaluation on the locked protocols -> results + handoff-experiments-v4.yaml.
#
#   ./scripts/run_real.sh --input-lock h-data.yaml --input-lock h-teachers.yaml --input-lock h-weather.yaml \
#       --input-lock h-distill.yaml --plan core|ablation|all [--seed 2028 ...] [--profile rtx-4090] [--new-run] [--dry-run]
#   ./scripts/run_real.sh --plan external-baselines        # X1-X3: prints "not runnable" and exits 3
#
# core = E0-E6 + E0/E2/E5 seed repeats (YOLO26s); ablation = N0/N2/N5 (YOLO26n) + F0/F1/F2.  Every invocation
# with the same four handoffs joins one transaction and one output directory; finished runs are skipped and an
# interrupted run continues from its resume.pt.  Evaluation + publication start only when the whole expected
# matrix is done.
WKD_MODULE=weather-kd-experiments
source "$(dirname "$0")/vast_common.sh"
PLAN=core; SEEDS=()
ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --plan) PLAN="$2"; shift 2 ;;
    --seed) SEEDS+=("$2"); shift 2 ;;
    *) ARGS+=("$1"); shift ;;
  esac
done
parse_common ${ARGS[@]+"${ARGS[@]}"}
CONFIG="${WKD_CONFIG:-configs/experiment-v4.yaml}"
if [[ "$PLAN" == "external-baselines" ]]; then
  cd "$REPO_DIR"; set +e; PY scripts/run_matrix.py --config "$CONFIG" --plan external-baselines; exit $?
fi
[[ ${#INPUT_LOCKS[@]} -ge 4 ]] || die "four --input-lock files are required: data, teachers, weather and distill handoffs"
OUT="$WKD_ROOT/out/$(lock_id)"
mapfile -t A < <(common_py_args)
A+=(--output-path "$OUT")
SEED_ARGS=(); [[ ${#SEEDS[@]} -gt 0 ]] && SEED_ARGS=(--seeds "${SEEDS[@]}")

if [[ $DRY_RUN -eq 1 ]]; then
  (cd "$REPO_DIR" && PY -m wkd_data.preflight --module experiments --config "$CONFIG" "${A[@]}") || true
  (cd "$REPO_DIR" && PY scripts/run_matrix.py --config "$CONFIG" "${A[@]}" --plan "$PLAN" ${SEED_ARGS[@]+"${SEED_ARGS[@]}"} --dry-run) || true
  exit 0
fi

[[ $NEW_RUN -eq 0 ]] && RESUME=1      # one transaction per handoff set; --plan core / ablation add to it
txn_start "./scripts/run_real.sh $*"
step preflight PY -m wkd_data.preflight --module experiments --config "$CONFIG" "${A[@]}"
step validate  PY scripts/validate_inputs.py --config "$CONFIG" "${A[@]}"
STEP="matrix-$PLAN"; [[ ${#SEEDS[@]} -gt 0 ]] && STEP+="-seed-$(IFS=-; echo "${SEEDS[*]}")"
step "$STEP" PY scripts/run_matrix.py --config "$CONFIG" "${A[@]}" --plan "$PLAN" ${SEED_ARGS[@]+"${SEED_ARGS[@]}"}
if ! (cd "$REPO_DIR" && PY scripts/matrix_status.py --config "$CONFIG" "${A[@]}"); then
  log "matrix incomplete: run the remaining plan(s) with the same --input-lock files (see above)"
  exit 0
fi
step evaluate PY scripts/evaluate_all.py    --config "$CONFIG" "${A[@]}"
step publish  PY scripts/publish_results.py --config "$CONFIG" "${A[@]}" --handoff-out "$OUT/handoff-experiments-v4.yaml"
copy_handoff "$OUT/handoff-experiments-v4.yaml"
txn_success
