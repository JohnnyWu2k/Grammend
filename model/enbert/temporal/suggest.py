"""Run the existing English reviewer plus a conservative tense specialist."""
import json
import sys

import numpy as np

from conversational.benchmark import encoder, prior_models, suggest
from gate import confidence
from scan import targets
from .cases import here
from .features import anchored, evidence, past, proposal, time_features


class Reviewer:
    def __init__(self, run, models):
        self.run = run
        self.models = models
        parameters = json.loads((here / "time.json").read_text())
        self.coef = np.asarray(parameters["coef"])
        self.intercept = parameters["intercept"]
        self.gate = parameters["gate"]
        self.cutoff = parameters["cutoff"]

    def __call__(self, text):
        edits = {i: (i, word, value) for i, word, value in suggest(text, self.run, self.models)}
        for i, word, value in self.extra(text, edits):
            edits[i] = (i, word, value)
        return [edits[i] for i in sorted(edits)]

    def extra(self, text, edits):
        for i, word, key in targets(text):
            if i in edits:
                continue
            other = proposal(text, i, word)
            if not other:
                continue
            flags = time_features(text, i, word)
            if not anchored(flags):
                continue
            h = self.run(key)
            context = float(h @ self.coef + self.intercept)
            margin = confidence(evidence(h, word, other, context, flags), self.gate)
            direction = -1 if word in past else 1
            if direction * margin >= self.cutoff:
                yield i, word, other


if __name__ == "__main__":
    models = (*prior_models(), json.loads(open("conversational/model.json").read()))
    review = Reviewer(encoder(), models)
    for sentence in sys.argv[1:]:
        print(sentence, review(sentence))
