#!/usr/bin/env bash
# Status of weather-kd-experiments on this volume: every run (input-lock hashes, last step, git commit), the exact resume
# command of unfinished runs, published handoffs and output directories.
#
#   ./scripts/status.sh
WKD_MODULE=weather-kd-experiments
source "$(dirname "$0")/vast_common.sh"
echo "== runs ($WKD_RUNS_DIR)"
PY -m wkd_data.runlog status --runs-dir "$WKD_RUNS_DIR" --module "$WKD_MODULE"
echo "== handoffs ($WKD_HANDOFF_DIR)"
if compgen -G "$WKD_HANDOFF_DIR/*.yaml" >/dev/null; then
  for f in "$WKD_HANDOFF_DIR"/*.yaml; do PY -m wkd_data.handoff show --input "$f" | tr -d '\n' | cut -c1-220; echo; done
else
  echo "  none"
fi
echo "== outputs ($WKD_ROOT/out, one directory per input-lock set)"
if compgen -G "$WKD_ROOT/out/*" >/dev/null; then du -sh "$WKD_ROOT"/out/* 2>/dev/null | sed 's/^/  /'; else echo "  none"; fi
echo "== experiment matrices (runs/<run_id>/run.json per output directory)"
for d in "$WKD_ROOT"/out/*/runs; do
  [[ -d "$d" ]] || continue
  echo "  $d: $(grep -l '"status": "done"' "$d"/*/run.json 2>/dev/null | wc -l) runs done"
done
echo "  exact per-run state: python scripts/matrix_status.py --config configs/experiment-v4.yaml --input-lock ... (x4)"
