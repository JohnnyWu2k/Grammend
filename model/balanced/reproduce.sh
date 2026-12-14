#!/usr/bin/env bash
set -euo pipefail
cache=${1:-../.corpus/balanced}
old=${2:-../.corpus/mandarin5m}
spoken=${3:-../.corpus/spoken}
(cd "$cache"; sha256sum -c -) < sources.sha256
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python split.py "$cache" "$old" "$spoken"
python audit.py "$cache"
bun extract.ts "$cache" dev train
python encode.py "$cache" dev train
python fit.py "$cache"
sha256sum -c frozen.sha256
bun extract.ts "$cache" test
python encode.py "$cache" test
bun legacy.ts "$cache" "$old" "$spoken"
python encode.py "$cache" legacy
python evaluate.py "$cache" test legacy
python topics.py "$cache"
python check.py "$cache"
