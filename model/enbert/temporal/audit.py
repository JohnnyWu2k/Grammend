"""Measure the additive head's potential flags on whole EWT documents, before training-set lock."""
import json
import re
import sys
from collections import Counter

from fiction.suggest import encoder
from prepare import root
from .suggest import Reviewer
from .features import anchored, proposal, time_features
from scan import targets


def audit(split):
    assert split in ("dev", "test")
    clean = [s for s in re.findall(r"^# text = (.+)$", (root / (split + ".conllu")).read_text(), re.M)
             if 25 <= len(s) <= 175 and not re.search(r"http|www|@|\d{5}", s)]
    reviewer = Reviewer(encoder(), None)
    counts = Counter()
    for text in clean:
        counts["sentences"] += 1
        if not any(proposal(text, i, w) and anchored(time_features(text, i, w)) for i, w, _ in targets(text)):
            continue
        counts["anchored"] += 1
        additions = list(reviewer.extra(text, {}))
        if additions:
            counts["potential_flags"] += 1
            if split == "dev":
                print(additions, flush=True)
    print(split, json.dumps(counts))


if __name__ == "__main__":
    audit(sys.argv[1])
