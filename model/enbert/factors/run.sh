#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c factors/base.sha256
for task in heads context report calibrate check; do
  python -m "factors.$task"
done
