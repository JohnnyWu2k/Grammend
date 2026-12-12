#!/bin/bash
set -eu
python model/us/verify.py
US_CIVICS=1 python model/uk/train.py
GRAMMEND_MULTISOURCE_ENGLISH_CASES=model/.corpus/us/test.jsonl ENGLISH_LEARNED_ONLY=1 bun model/english/evaluate.ts test >model/us/after.jsonl
bash model/uk/evaluate.sh ../us/regression
