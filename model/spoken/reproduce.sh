#!/usr/bin/env bash
# From model/spoken, pass a download directory and the previous 5M cache.
set -euo pipefail
cache=${1:-../.corpus/spoken}
previous=${2:-../.corpus/mandarin5m}
mkdir -p "$cache"
for split in train val test; do
  curl -fsSL --retry 3 "https://raw.githubusercontent.com/thu-coai/CrossWOZ/df82c9fdff91b9b130f2d6b89110d3870ba6260e/data/crosswoz/$split.json.zip" -o "$cache/$split.zip"
done
python prepare.py "$cache" "$previous"
python train.py "$cache"
bun evaluate.ts "$cache" "$previous"
sha256sum -c checksums.sha256
bun test ./spoken.test.ts
