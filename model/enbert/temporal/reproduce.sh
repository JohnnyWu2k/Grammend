#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c conversational/base.sha256
sha256sum -c temporal/frozen.sha256
sha256sum -c sources.sha256
curl --retry 2 -fsSL https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/inaugural.zip -o ../.corpus/enbert/inaugural.zip
python -m temporal.evaluate --baseline
python -m temporal.prepare_data
python encode.py time-dev time-train
python -m temporal.train
python -m temporal.audit dev
python -m temporal.evaluate
python -m temporal.audit test
python -m temporal.check
