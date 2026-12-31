#!/usr/bin/env bash
set -eu
python3 -B -m inference.run_sglang --model-path "${LINGDT_MODEL:?}" \
  --config inference/configs/lingdt_mis.json --limit 32 \
  --timeout 900 --concurrency 16 --output-dir runs/lingdt-demo "$@"
