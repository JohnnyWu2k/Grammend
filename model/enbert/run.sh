#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c sources.sha256
python prepare.py
if [[ "${1:-}" != --reuse-encodings ]]; then
  python encode.py train dev test
  python scan.py
  python encode.py devscan testscan
  python negatives.py
  python encode.py negative
fi
python fit.py
python gate.py
python tune.py
sha256sum -c frozen.sha256
python evaluate.py dev
python evaluate.py test
python export.py
python suggest.py --regression
sha256sum -c metrics.sha256
