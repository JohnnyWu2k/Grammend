# English tense review

The offline entry point `python -m temporal.suggest` runs the frozen conversational reviewer from [08c2e71](https://github.com/JohnnyWu2k/Grammend/commit/08c2e71c020f775dfe9960c8b963514c1076a9a7) and a new time classifier. The browser package still uses its original English rules, word frequencies and BERT reranker. The offline results below apply to the Python reviewer.

The frozen protocol has an extra leading zero in its abbreviated revision. The baseline is the commit linked above, with its rankers pinned by SHA-256 in [frozen.sha256](frozen.sha256). The original protocol is preserved for verification.

The new classifier learns past versus present from the masked BERT decoder input (768 features, L2 logistic regression). A 90-tree gradient booster combines five-fold out-of-fold training margins with the BERT past/present logit gap, auxiliary class and temporal cues on both sides. The proposal step swaps one finite verb or auxiliary, preserving aspect. The reviewer keeps existing suggestions and only adds an edit with a time cue, outside protected contexts such as conditionals, at absolute margin 3 or higher. No new spelling or agreement classifier is trained. Time ambiguity, unknown verbs, irregular plurals, reported speech, future tense, and aspect changes remain limitations.

## Data and attribution

- Google Research BERT Base Uncased, Xenova quantized ONNX, Apache 2.0, 110,848,579 bytes. See the [base notices](../../../public/ai-models-license.txt), [model checksums](../../../src/model-files.json) and [prior training](../conversational/README.md).
- [Universal Dependencies English Web Treebank r2.16](https://github.com/UniversalDependencies/UD_English-EWT/tree/r2.16), by its listed contributors, [CC BY-SA 4.0](https://github.com/UniversalDependencies/UD_English-EWT/blob/r2.16/LICENSE.txt). Derived finite-verb contexts and this round's new weights are provided under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Use the first eligible annotated finite verb per sentence. Training has 1,518 reviews, 1,251 answers, 970 email examples, 742 newsgroup examples and 726 weblog examples. Only published corpus data and original examples are used. No account or editor data enters training.
- 2,992 additional programmatically generated contexts from original scenarios and project verb tables, covering simple, progressive, perfect and perfect progressive constructions in both times. Automatic generation can be awkward. The 8,199 training contexts (4,775 present and 3,424 past) train the projection. 5,500 eligible contrasts train the booster. The 1,067 development contexts comprise 767 EWT and 300 generated rows. The [development grid](development.json) counts tense direction recovery at annotated positions, not full-sentence corrections. Lowest flag count wins, then most recoveries. Of 642 eligible positions, 316 have unblocked time cues. At margin 3 there were 275 recovered and zero flagged positions. The full-sentence head-only audit found one potential flag across 1,327 unmodified development sentences and three across 1,300 unmodified test sentences. This is an upper bound on added flags because existing decisions take precedence.
- EWT uses official document partitions. Synthetic development holds out verb-object scenarios and frames. Within and across splits, reject matching masked windows and word-trigram Jaccard similarity of 0.65 or above, reserving evaluation texts first. Earlier model pretraining may overlap. EWT source digests are [pinned](../sources.sha256). The generated JSON SHA-256 digests are `3f11c4b00bced1a21fb569bb157dda34eb8072a420a1272a8ae26a87939b5bb9` for training and `baa4983add86b357470de0a0dc4d0ad95dbd24efa8a7b5f322925212ae2fc1de` for development.
- External evaluation only uses the [C-SPAN Inaugural Address Corpus](https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/inaugural.xml) distributed by NLTK as public domain, compiled with help from Kathleen Ahrens. The archive digest and selection are in [cases.py](cases.py). The authored evaluation is original to this experiment. See [protocol](protocol.md) and [locked inputs](frozen.sha256).

## Reproduction

From the repository root with Bun 1.4.4, Python 3.12 and CPU ONNX Runtime, run the following. Model assets and corpora stay in ignored directories. The reproduction command writes local results and weights. The recorded candidate checksum identifies the reviewed run. Numerical differences across hardware may change training hashes.

```sh
bun install --frozen-lockfile
bun run models:prepare
cd model/enbert
python -m pip install -r requirements.txt
bash fetch.sh
bash temporal/reproduce.sh
python -m temporal.suggest "At eight yesterday I am unpacking my bags."
```

For inference alone, install the dependencies, fetch the base assets and dictionaries, and run the last command. For integrity checks run `sha256sum -c temporal/candidate.sha256` from model/enbert. This run used a cloud CPU environment with a quota of 2 CPU cores and 8 GiB RAM, ONNX Runtime with two intra-op threads, and one BLAS/OpenMP thread. No GPU or paid API was used.

## Measured results

[Baseline](baseline.json) and [candidate](result.json) use the same full-sentence scan. On the authored tense set the exact rate rose from 35.29% to 75.00% (+39.71 percentage points, +112.50% relative). Among the 17 failures, 8 sentences received no edit and 9 received the right correction plus extra suggestions. On the held-out speech source exact reconstruction rose from 23.71% to 26.29% (+10.87% relative). That smaller gain falls short of 25% on its own. The controlled result does not establish a comparable gain on free-form writing.

| Set | Errors | Baseline exact | New exact | Baseline hit | New hit | Clean flags before → after |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Authored time, total | 68 | 24 | 51 | 26 | 60 | 0 → 0 of 68 |
| Simple | 26 | 15 | 21 | 17 | 23 | 0 → 0 of 26 |
| Perfect | 18 | 5 | 14 | 5 | 17 | 0 → 0 of 18 |
| Progressive | 18 | 0 | 12 | 0 | 14 | 0 → 0 of 18 |
| Perfect progressive | 6 | 4 | 4 | 4 | 6 | 0 → 0 of 6 |
| Agreement | 12 | 9 | 9 | 9 | 9 | 0 → 0 of 12 |
| Additional authored controls | 0 | — | — | — | — | 0 → 0 of 36 |
| Held-out inaugural speeches | 194 | 46 | 51 | 47 | 52 | 3 → 3 of 194 |
| Legacy English | 50 | 40 | 40 | 40 | 40 | 0 → 0 of 60 |
| Spoken controls | 0 | — | — | — | — | 0 → 0 of 30 |

The narrow new head leaves existing weaknesses, including the conversational reviewer's preference for “had” in “They has an appointment.” Both versions miss “teh” in “We saw teh bus.” In a separate browser check the existing editor rules corrected “They has teh report.” and undo restored it. The browser's English pack also downloaded and suggested “opened” for “has open”.

The [new weights](time.json) take 62,028 bytes. BERT, the two decoder adapters, specialist heads, three existing rankers and this head total 111,766,139 bytes, excluding the tokenizer, dictionaries, runtime and code.
