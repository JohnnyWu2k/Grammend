"""Evaluation once the model and operating point are frozen."""

import hashlib
import json

from fiction.suggest import encoder
from paired.benchmark import qualifies
from paired.train import collect, folder, load, read, report

from .corpus import here
from .suggest import suggest
from .train import predict, ranker

# Written independently of the training frames. Protect fragments and colloquial forms.
controls = [
    "I'm good, thanks.",
    "You coming?",
    "Wanna come along?",
    "I'm gonna be late.",
    "Are you gonna eat that?",
    "I wanna see it again.",
    "Got a sec?",
    "All good?",
    "Long time no see!",
    "Been there, done that.",
    "Catch you later.",
    "Sounds good to me.",
    "No worries, mate.",
    "Y'all ready to go?",
    "That'll be grand.",
    "Cheers, I'll ring you later.",
    "Have you got a minute?",
    "I'm just popping out.",
    "What d'you reckon?",
    "You guys still around?",
    "Can we reschedule? Something came up.",
    "What time's your flight? Half six.",
    "Where you headed? Downtown.",
    "How'd the exam go? Not too bad.",
    "You alright? Yeah, just tired.",
    "Is that your jumper? Nah, it's hers.",
    "Gotta run. Talk soon.",
    "Who's paying? It's on me.",
    "Need a lift? I'm heading that way.",
    "Fancy a cuppa? I'd love one.",
]


def benchmark():
    base = ranker()
    model = json.loads((here / "model.json").read_text())
    dev = json.loads((here / "development.json").read_text())
    selected = dev["settings"][dev["selected"]]
    assert selected["policy"] == model["policy"] and selected["mix"] == model["mix"]
    metrics = {
        "digests": {
            p.name: hashlib.sha256((p / "model.json").read_bytes()).hexdigest()
            for p in [here, folder]
        },
        "policy": model["policy"],
    }
    for part in ["dev", "spoken-dev", "test", "external", "spoken-test"]:
        x, m = load(part)
        rows = read(part)
        assert (
            len(rows)
            == {
                "dev": 1224,
                "spoken-dev": 350,
                "test": 1149,
                "external": 520,
                "spoken-test": 500,
            }[part]
        )
        prev = predict(base, x)
        s = prev * (1 - model["mix"]) + model["mix"] * predict(model, x)
        stats = report(collect(s, m, len(rows)), rows, model["policy"])["review"]
        if part in selected["metrics"]:
            assert selected["metrics"][part] == stats
        if part == "spoken-test":
            metrics["paired_on_spoken"] = report(
                collect(prev, m, len(rows)), rows, base["policy"]
            )["review"]
        metrics[part] = stats
        print(part, stats["all"], flush=True)
    run = encoder()
    flags = [i for i, s in enumerate(controls) if list(suggest(s, run, model, base))]
    metrics["colloquial"] = {"n": len(controls), "flagged": flags}
    metrics["qualified"] = qualifies(metrics["test"]["all"])
    (here / "report.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(metrics["qualified"], metrics["colloquial"])


if __name__ == "__main__":
    benchmark()
