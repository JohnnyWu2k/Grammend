"""Blind scans using the public conversational review policy. No target offsets."""
import hashlib
import json
import sys
from functools import lru_cache

from conversational.benchmark import encoder, prior_models, suggest
from prepare import root
from spoken.benchmark import controls
from .cases import cases, here

frozen = "09fc8cea9765689f970a43b883071a08dd618860404a2d029d427a1255b0dba6"


def tally(rows, predictions):
    groups = {}
    for kind, wrong, clean in rows:
        categories = [kind]
        if kind in ("simple", "perfect", "progressive", "perfect_progressive"):
            categories.append("tense")
        for group in categories:
            result = groups.setdefault(group, dict(n=0, exact=0, hit=0, miss=0, other=0, clean=0, flags=0))
            edits = predictions[wrong]
            if wrong != clean:
                hit = any(wrong[:i] + v + wrong[i+len(w):] == clean for i, w, v in edits)
                result["n"] += 1
                result["hit"] += int(hit)
                result["exact"] += int(hit and len(edits) == 1)
                result["miss"] += int(not edits)
                result["other"] += int(bool(edits) and not hit)
            if group != "legacy" or wrong == clean:
                result["clean"] += 1
                result["flags"] += int(bool(predictions[clean]))
    return groups


def evaluate(baseline):
    rows = list(cases())
    assert hashlib.sha256(json.dumps(rows).encode()).hexdigest() == frozen
    rows.extend(("spoken", s, s) for s in controls)
    run = lru_cache(None)(encoder())
    models = (*prior_models(), json.loads(open("conversational/model.json").read()))
    if not baseline:
        from .suggest import Reviewer
        review = Reviewer(run, models)
    predictions = {}
    for i, text in enumerate(dict.fromkeys(s for _, a, b in rows for s in (a, b))):
        predictions[text] = list(suggest(text, run, models)) if baseline else review(text)
        if i % 100 == 0:
            print(i, run.cache_info(), flush=True)
    metrics = tally(rows, predictions)
    name = "baseline" if baseline else "result"
    (here / (name + ".json")).write_text(json.dumps(metrics, indent=2) + "\n")
    print(metrics)


if __name__ == "__main__":
    evaluate("--baseline" in sys.argv)
