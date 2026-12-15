"""Feature extraction and inference shared by EVIDENCE training and prediction."""
from itertools import combinations
import re

import numpy as np


STOP = set("the a an is are was were of in at on for from to it by as and or do does did who what where how when which why".split())


def terms(text):
    return set(re.findall(r"[a-z0-9]+", text.lower())) - STOP


def evidence_features(question, docs):
    """Measure agreement, competing titles and how well the snippets match the question."""
    query = terms(question)
    titles = [t for t, _ in docs]
    bodies = [s for _, s in docs]
    features = []
    for texts in (titles, bodies):
        words = [terms(t) for t in texts]
        coverage = [len(w & query) / max(1, len(query)) for w in words]
        similarities = [len(a & b) / max(1, len(a | b)) for a, b in combinations(words, 2)]
        years = set(re.findall(r"\b(?:1[0-9]|20)\d\d\b", " ".join(texts)))
        features.extend([coverage[0], max(coverage), np.mean(coverage), np.std(coverage),
                         np.mean(similarities or [0]), max(similarities, default=0), len(years - query)])
    roots = [re.sub(r"\s*\([^)]*\)$", "", title.lower()) for title in titles]
    features.extend([
        len(titles) - len(set(roots)),
        sum("(" in t for t in titles),
        sum(t.lower().startswith("list of ") for t in titles),
        int(any(re.search(r"may (?:also )?refer to|disambiguation", text, re.I)
                for text in titles + bodies)),
    ])
    return features


def fused_scores(question_logits, title_vectors, overlap, head):
    title_logits = title_vectors @ head["title_weights"] + head["title_bias"]
    inputs = np.column_stack([question_logits, title_logits, overlap])
    logits = inputs @ head["fusion_weights"] + head["fusion_bias"]
    return 1 / (1 + np.exp(-logits))
