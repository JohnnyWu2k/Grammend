#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c spoken/base.sha256
python -m spoken.corpus
python encode.py spoken
python -m spoken.extract
python -m spoken.train
python -m spoken.benchmark
python -m spoken.check
