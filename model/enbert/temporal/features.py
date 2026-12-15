"""Time evidence from the sentence and frozen BERT's masked hidden state."""
import re

from fiction.corpus import lex
from fit import W, b
from prepare import vocab

# Proposals preserve aspect and person. Only change the finite token.
alternatives = {}
for verb in lex:
    if verb["base"] in {"be", "have", "do", "read", "lie"} or verb["past"] == verb["base"]:
        continue
    alternatives[verb["base"]] = alternatives[verb["third"]] = (verb["past"],)
    alternatives[verb["past"]] = (verb["base"], verb["third"])
alternatives.update({
    "is": ("was",), "am": ("was",), "are": ("were",), "were": ("are",),
    "was": ("am", "is"), "have": ("had",), "has": ("had",), "had": ("have", "has"),
})
past = {v["past"] for v in lex} | {"was", "were", "had"}
participles = {v["participle"] for v in lex}
plural = set("we you they children people men women".split())
skip = set("may might should shall could would can must will to did does do had have has been is are am was were the a an".split())
adv = set("already just still never always often recently also probably really currently only".split())
anchors = [
    r"yesterday|ago|last (?:night|weekend|week|month|year|spring|summer|winter|autumn|fall|monday|tuesday|wednesday|thursday|friday|saturday|sunday)",
    r"(?:in|of|by) (?:19|20)\d\d|back then|in those days|at that (?:time|moment)|the other day",
    r"before|when|until|by the time|by then|while|after",
    r"now|currently|nowadays|these days|at present|at the moment|as we speak",
    r"so far|to date|since|up to now|up to this point",
    r"tomorrow|next (?:week|year|month)|will|would|if|wish",
]
patterns = [re.compile(r"\b(?:" + p + r")\b") for p in anchors]


def time_features(text, start, word):
    left = text[:start].lower()
    right = text[start + len(word):].lower()
    sides = [left, right]
    prev = re.findall("[a-z]+", left)
    following = re.findall("[a-z]+", right)
    flags = [int(bool(pattern.search(side))) for pattern in patterns for side in sides]
    flags.extend([
        int(any(w in past or w.endswith("ed") for w in words))
        for words in (prev, following)
    ])
    flags.extend([int(bool(re.search(r"\b(?:who|that|which|but|if|although|unless)\b", s))) for s in sides])
    return flags


def proposal(text, start, word):
    if word not in alternatives:
        return
    before = re.findall("[a-z]+", text[:start].lower())
    after = re.findall("[a-z]+", text[start + len(word):].lower())
    subject = next((w for w in reversed(before) if w not in adv), "")
    if not subject or subject in skip or subject in {"who", "that", "which"}:
        return
    following = next((w for w in after if w not in adv), "")
    if word in {"have", "has", "had"}:
        if following not in participles and not following.endswith(("ed", "en")):
            return
    if word in {"was", "were", "are", "is", "am"} and not following.endswith("ing"):
        return
    candidates = alternatives[word]
    if len(candidates) == 1:
        return candidates[0]
    if word == "was":
        return "am" if subject == "i" else "is"
    bare = subject in plural or subject == "i" or subject.endswith("s") and subject not in {"this", "news"}
    return candidates[0 if bare else 1]


def evidence(hidden, word, other, context_score, flags):
    # Always present past-vs-present evidence in the same order, independent of input tense.
    past_word, present_word = (word, other) if word in past else (other, word)
    p, q = vocab.get(past_word), vocab.get(present_word)
    gap = float((W[p] - W[q]) @ hidden + b[p] - b[q]) if p and q else 0.0
    return [context_score, gap, int(past_word in ("was", "were")), int(past_word == "had"), *flags]


def anchored(flags):
    return any(flags[:10]) and not any(flags[10:12]) and not any(flags[14:16])
