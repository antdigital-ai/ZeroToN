#!/usr/bin/env bash
set -eu
preset=${1:?Pass a preset from python -m inference.models list}
shift
folder=$preset
case "$preset" in lingdt-*) folder=lingdt ;; esac
python -m inference.run_sglang --launch --preset "$preset" \
  --model-path "${WEIGHTS_ROOT:-weights}/$folder" \
  --concurrency 32 --timeout 1800 --output-dir "runs/$preset" "$@"
