#!/usr/bin/env bash
# Run from model/mandarin5m. Place the three extra archives in the cache first.
set -euo pipefail
cache=${1:-../.corpus/mandarin5m}
mkdir -p "$cache"
for i in 0 1 2 3 4 5; do
  if [[ ! -s "$cache/$i.parquet" ]]; then
    curl -fLsS --retry 3 "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/5428a5d9ebb8d68732fc1227ebc5e8d5cec28592/20231101.zh/train-0000$i-of-00006.parquet?download=true" -o "$cache/$i.parquet"
  fi
done
python wiki.py "$cache" 0 1 2 3 4 5
python extras.py "$cache"
cp corpus.json "$cache/expected.json"
python assemble.py "$cache"
cmp "$cache/expected.json" corpus.json
python audit.py "$cache"
g++ -O3 -std=c++17 train.cpp -o "$cache/fit5m"
"$cache/fit5m" ../../src/data/wiki-context.bin "$cache/train.tsv" context-5m.bin
bun evaluate.ts "$cache/evaluation.tsv"
sha256sum -c checksums.sha256
