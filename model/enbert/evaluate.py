"""Blind scans. No location, category or target is supplied to the corrector."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from fit import choices, data, labels, pack, report
from gate import candidate, confidence
from scan import targets, texts

gate = json.loads(Path("gate.json").read_text())


def cache(part):
    lookup = {}
    for p in [part, part + "scan"]:
        rows, H = data(p)
        lookup.update({tuple(r["ids"]): x for r, x in zip(rows, H)})
    return lookup


def proposals(text, lookup, A):
    for i, w, key in targets(text):
        c = candidate(w, lookup[key], A)
        if not c:
            continue
        v, f = c
        gap = (
            confidence(f, gate)
            if A.any()
            else (f[2] if w in choices(w) else min(16.0, f[0] + 3.0) if f[8] else 0.0)
        )
        yield (i, w, v, gap)


def apply(s, edit):
    i, w, best, _ = edit
    return s[:i] + best + s[i + len(w) :]


def scan(part, A, lookup):
    rows, _ = data(part)
    for row, (s, wrong) in zip(rows, texts(rows)):
        flags = list(proposals(s, lookup, A))
        edits = list(proposals(wrong, lookup, A))
        yield (
            row["kind"],
            max((g for *_, g in flags), default=-100),
            max((e[-1] for e in edits if apply(wrong, e) == s), default=-100),
            max((e[-1] for e in edits if apply(wrong, e) != s), default=-100),
        )


def summary(cases, threshold):
    counts = defaultdict(Counter)
    for k, fp, hit, extra in cases:
        for group in [k, "all"]:
            c = counts[group]
            c["pairs"] += 1
            c["hits"] += int(hit >= threshold)
            c["strict"] += int(hit >= threshold and extra < threshold)
            c["flags"] += int(fp >= threshold)
            c["extra"] += int(extra >= threshold)
    return {k: dict(v) for k, v in counts.items()}


if __name__ == "__main__":
    import sys

    part = sys.argv[1]
    A = np.load("adapter.npy")
    assert json.loads(Path("decoder.json").read_text())["roles"] == labels
    lookup = cache(part)
    rows, X = data(part)
    out = {}
    for label, adapter in [("baseline", np.zeros_like(A)), ("trained", A)]:
        scans = list(scan(part, adapter, lookup))
        result = {"known_position": report(rows, X, pack(rows, X), adapter)}
        thresholds = json.loads(Path("policy.json").read_text())[label]
        result["full"] = summary(scans, -50)
        for mode, threshold in thresholds.items():
            result[mode] = summary(scans, threshold)
        print(label, {k: m["all"] for k, m in result.items()})
        out[label] = result
    Path(part + ".json").write_text(json.dumps(out, indent=2) + "\n")
