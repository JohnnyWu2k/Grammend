#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c frozen.sha256
python -m fiction.fetch
python -m fiction.corpus
python -m fiction.model
python -m fiction.modern
python encode.py modern
python -m fiction.decoder
python -m fiction.fuse
python -m fiction.benchmark dev
python -m fiction.tense
python encode.py tense
python -m fiction.pairs fit
sha256sum -c fiction/frozen.sha256
python -m fiction.pairs test
python -m fiction.benchmark test
python -m fiction.suggest --regression
python -m fiction.check
