# English tense suggestions in the editor

The [training revision](https://github.com/JohnnyWu2k/Grammend/tree/faac54bac7677cbc1c598667379d7f2c2045c514/model/enbert/temporal) includes the data sources, licensing, code, frozen evaluation and reproduction steps. This directory contains the identical 62,028-byte classifier (CC BY-SA 4.0). The browser runs it alongside the website's existing rules, spelling and verb model. The offline Python reviewer has a different baseline.

The English pack reuses the original quantized BERT and vocabulary. In the worker, the pinned graph's decoder input is promoted from ONNX value_info to output in the private session buffer. On a BERT revision, verify this tensor name, tag and shape again. The cache stays byte-identical. The masked 768-feature projection, logit gap and time cues feed 90 trees. The worker skips protected spans, existing suggestions and sentences longer than 512 UTF-16 units. It shares the eight-mask analysis budget with reranking. Changes require individual review.

## Browser checks

Build with `bun install --frozen-lockfile`, `bun run check` and `bun run build`. Serve the previous build (5487560) and then the new build at the same localhost origin, retaining Cache Storage. Install and enable English in the previous version. Reload into the new version, then open Settings and find the English update. Only the classifier should download. Cancel midway, then try a same-length invalid response. The previous model should still suggest “opened” for “The remote office has open a new account.” Retry with the real file, reload and check “Yesterday afternoon the nurse takes a second sample.” Expect a review-only suggestion for “took”. Check individual apply and undo. The complete English pack can also be installed fresh.

For the comparison below, take both sentences from each row of `temporal.cases.cases()` at the training revision. Submit each distinct sentence to the built analyzer worker with auto mode, spacing off and English enabled. Score each first replacement with `temporal.evaluate.tally`. An exact result requires a single edit reconstructing the reference. The 420 rows have 694 distinct inputs. These are repeat measurements on existing benchmarks. The automatically changed speech tense may have more than one valid reading.

| Chromium worker | Previous exact | Updated exact | Original sentences with suggestions |
| --- | ---: | ---: | ---: |
| Controlled tense | 14/68 | 51/68 | 1/68 in both |
| Agreement | 7/12 | 7/12 | 0/12 in both |
| Additional unchanged controls | — | — | 3/36 in both |
| Inaugural speeches | 40/194 | 45/194 | 16/194 in both |
| Legacy English | 40/50 | 40/50 | 1/60 in both |

The speech gain is 12.5% relative in this browser comparison. The original offline reviewer gained 10.87% relative on speeches. Neither result establishes a 25% gain on unseen writing. Chromium mobile emulation covers touch and layout. Physical Android memory limits were not tested.
