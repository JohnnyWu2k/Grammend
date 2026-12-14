#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
dest=../.corpus/enbert
mkdir -p "$dest"
for split in train dev test; do
  curl -fsSL --retry 2 "https://raw.githubusercontent.com/UniversalDependencies/UD_English-EWT/r2.16/en_ewt-ud-$split.conllu" -o "$dest/$split.conllu"
done
for locale in en en-GB; do
  target=en
  if [[ "$locale" == en-GB ]]; then target=gb; fi
  curl -fsSL --retry 2 "https://raw.githubusercontent.com/wooorm/dictionaries/main/dictionaries/$locale/index.dic" -o "$dest/$target.dic"
done
sha256sum -c sources.sha256
