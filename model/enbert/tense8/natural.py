"""Dedupe masked windows before writing any training rows."""

import gzip
import hashlib
import json
import struct
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

from fiction.corpus import books

from .grammar import cache, folder, root, spans, tokens, vec, vocab


def wiki(part):
    path = cache / (part + ".parquet")
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == json.loads((folder / "wiki.json").read_text())[part]
    )
    for batch in pq.ParquetFile(path).iter_batches(batch_size=2048, columns=["text"]):
        for text in batch.column(0).to_pylist():
            if len(text) > 45 and not text.lstrip().startswith("="):
                yield text


def novels(split):
    for m in json.loads(Path("fiction/books.json").read_text()):
        if m["split"] != split:
            continue
        raw = (books / (m["id"] + ".txt")).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == m["sha256"]
        for p in (
            raw.decode("utf-8-sig").split("\n\n")
            if b"\r\n" not in raw
            else raw.decode("utf-8-sig").split("\r\n\r\n")
        ):
            if len(p) > 45 and "gutenberg" not in p.lower():
                yield p


def ewt():
    for line in (root / "train.conllu").read_text().splitlines():
        if line.startswith("# text = "):
            yield line[9:]


def build():
    seen = set()
    pack = struct.Struct("<13H").pack
    for part in [
        "dev",
        "test",
        "devscan",
        "testscan",
        "externalmasks",
        "tense",
        "dialogue_eval",
    ]:
        for r in json.loads((root / (part + ".json")).read_text()):
            ids = r["ids"]
            i = ids.index(103)
            left = ([0] * 6 + ids[1:i])[-6:]
            right = (ids[i + 1 : -1] + [0] * 6)[:6]
            seen.add(pack(*left, *right, 0)[:24])
    stats = {}

    def extract(name, lines, limit):
        counts = [0] * 12
        lemmas = Counter()
        n = 0
        with gzip.open(cache / (name + ".gz"), "wb", compresslevel=1) as out:
            for line in lines:
                words = tokens(line)
                ids = [0] * 6 + vec(words) + [0] * 6
                for a, b, base, label in spans(words):
                    if base == "be" and lemmas[base] >= limit // 3:
                        continue
                    row = pack(
                        *ids[a : a + 6], *ids[b + 6 : b + 12], vocab.get(base, 100)
                    )
                    key = row[:24]
                    if key in seen:
                        continue
                    seen.add(key)
                    counts[label] += 1
                    lemmas[base] += 1
                    n += 1
                    out.write(row + bytes([label]))
                    if n == limit:
                        break
                if n == limit:
                    break
        stats[name] = {"total": n, "labels": counts, "lemmas": len(lemmas)}
        print(name, n, counts, flush=True)
        (cache / "stats.json").write_text(json.dumps(stats, indent=2))

    for s, t in [("validation", "development"), ("test", "holdout")]:
        extract("wiki_" + s, wiki(s), 10000)
        extract("books_" + s, novels(t), 10000)
    extract("ewt", ewt(), 100000)
    extract("books", novels("train"), 1750000)
    for shard in ["0", "1"]:
        extract("wiki" + shard, wiki(shard), 1750000)


if __name__ == "__main__":
    build()
