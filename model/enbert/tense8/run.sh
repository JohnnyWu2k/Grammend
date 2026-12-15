#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c specialists/frozen.sha256
for step in fetch natural build model evaluate audit check; do
  python -m "tense8.$step"
done
