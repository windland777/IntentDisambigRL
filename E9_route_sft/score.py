"""First-turn metrics. A contrast hit is only a lexical diagnostic."""
import re
import unicodedata

import numpy as np


def norm(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"\b(the|a|an)\b", " ", text)
    return " ".join(re.sub(r"[^\w]+", " ", text).split())


STOP = set("in out was were is are am at be it its with or to for by from this that which on as has of "
           "what who where why when did does do you mean and how about there any have had his her".split())


def contrast_hit(question, text, refs):
    if not text.endswith("?") or len(text.split()) > 32:
        return 0
    known = set(norm(question).split()) | STOP
    clues = [set(norm(r).split()) - known for r in refs]
    generated = set(norm(text).split())
    for i, left in enumerate(clues):
        for right in clues[i + 1:]:
            if generated & (left - right) and generated & (right - left):
                return 1
    return 0


def matches(text, refs):
    prediction = norm(text)
    gold = {norm(r) for r in refs} - {""}
    return (int(any(g in prediction for g in gold)),
            int(any(f" {g} " in f" {prediction} " for g in gold)),
            int(prediction in gold))


def metrics(rows, outputs, policy):
    correct, boundary, exact, useful, asked = [], [], [], [], []
    for row in rows:
        request = row[policy]
        q = row["question"]
        text = outputs[q, request]
        asked.append(request)
        if row["label"]:
            useful.append(contrast_hit(q, text, row["refs"]) if request else 0)
        else:
            a, b, c = matches(text, row["refs"]) if not request else (0, 0, 0)
            correct.append(a)
            boundary.append(b)
            exact.append(c)
    tp = sum(row[policy] for row in rows if row["label"])
    result = dict(policy=policy, tp=tp, fp=sum(asked)-tp, n_amb=len(useful), n_clear=len(correct),
                  contrast_hits=sum(useful), correct=sum(correct), boundary=sum(boundary), exact=sum(exact),
                  contrast_rate=sum(useful)/len(useful), clear_solved=sum(correct)/len(correct),
                  clear_boundary=sum(boundary)/len(boundary))
    return result, dict(correct=np.array(correct), boundary=np.array(boundary), hits=np.array(useful))


def differences(old, new):
    rng = np.random.default_rng(42)
    changes = {}
    for key, previous in old.items():
        diff = new[key] - previous
        low, high = np.quantile(rng.choice(diff, (5000, len(diff))).mean(axis=1), [0.025, 0.975])
        changes[key] = dict(gained=int((diff > 0).sum()), lost=int((diff < 0).sum()),
                            delta=float(diff.mean()), low=float(low), high=float(high))
    return changes
