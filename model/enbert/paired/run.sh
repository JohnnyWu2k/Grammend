#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c specialists/frozen.sha256
python -m paired.prepare_pairs
python encode.py paired
python -m paired.extract train dev
python -m paired.train
python -m paired.diagnose
python -m paired.extract test external
python -m paired.benchmark
python -m paired.check
