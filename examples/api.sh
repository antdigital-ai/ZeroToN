#!/usr/bin/env bash
set -eu
python3 -B -m inference.run_api --base-url "${OPENAI_BASE_URL:?}" --model "${MODEL:?}" \
  --limit 32 --concurrency 4 --output-dir runs/api-demo "$@"
