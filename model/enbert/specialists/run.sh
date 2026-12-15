#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum -c frozen.sha256
sha256sum -c fiction/frozen.sha256
gum=../.corpus/enbert/gum-test.conllu
if [[ ! -s "$gum" ]]; then
  curl -fsSL --retry 2 'https://raw.githubusercontent.com/UniversalDependencies/UD_English-GUM/r2.16/en_gum-ud-test.conllu' -o "$gum"
fi
python -m specialists.examples
python -m specialists.contrast
python -m specialists.discourse
python encode.py headextra matched dialogue dialogue_eval externalmasks
python -m specialists.heads
python -m specialists.rank
python -m specialists.tense train
python -m specialists.bench dev
sha256sum -c specialists/frozen.sha256
python -m specialists.tense test
python -m specialists.dialogue_test
python -m specialists.bench test
python -m specialists.bench external
python -m specialists.diagnose
python -m specialists.suggest --regression
python -m specialists.check
