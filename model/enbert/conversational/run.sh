#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c conversational/base.sha256
python -m spoken.check
python -m conversational.train
python -m conversational.benchmark
python -m conversational.check
