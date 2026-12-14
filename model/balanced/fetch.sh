#!/usr/bin/env bash
set -euo pipefail
cache=${1:-../.corpus/balanced}
mkdir -p "$cache"
base=https://huggingface.co/Xenova/bert-base-chinese/resolve/18b8e1c8e40928dbaa1f7e7f49a4c64c94f6785b
for f in vocab.txt onnx/model_quantized.onnx; do
  curl -fsSL --retry 3 "$base/$f?download=true" -o "$cache/${f##*/}"
done
for part in train validation test; do
  curl -fsSL --retry 3 "https://huggingface.co/datasets/AmazonScience/massive/resolve/refs%2Fconvert%2Fparquet/zh-TW/$part/0000.parquet" -o "$cache/$part.parquet"
done
(cd "$cache"; sha256sum -c -) < sources.sha256
