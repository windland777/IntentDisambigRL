"""E6 routing and Qwen3.5-4B inference for English questions using local evidence."""
import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys

import numpy as np
import torch

from compare import HERE, generate, load_model, retrieval

E6 = HERE.parent / "E6_classifier"
sys.path.insert(0, str(E6))
from features import encode


def route_questions(questions, cautious=False, evidence=None):
    with np.load(E6 / "results/probe.npz") as head:
        threshold = float(head["cutoff"]) if cautious else 0.5
        with redirect_stdout(sys.stderr):
            vectors = encode(Path.home() / "models/Qwen3-0.6B", questions)
        scores = 1 / (1 + np.exp(-(vectors @ head["weights"] + head["bias"])))
    cache = retrieval() if evidence is None else evidence
    evidence = {q: cache.get(q, []) for q in questions}
    rows = [dict(question=q, score=float(score), threshold=threshold, documents=min(5, len(evidence[q])),
                 route="clarify" if score >= threshold else "answer")
            for q, score in zip(questions, scores)]
    return rows, evidence


def respond(questions, cautious=False, evidence=None, *, adapt_clarify=None):
    rows, evidence = route_questions(questions, cautious, evidence)
    generator = load_model()
    # An optional clarification adapter may modify the model in place.
    # Finish every base-model answer before applying it.
    for flag, tag in [(0, "answer"), (1, "clarify")]:
        group = [r for r in rows if r["route"] == tag]
        if group:
            if flag and adapt_clarify is not None:
                generator = (generator[0], adapt_clarify(generator[1]), 0)
            outputs = generate(generator, 0, flag, [r["question"] for r in group],
                               batch_size=24, evidence=evidence)
            for row in group:
                row["response"] = outputs[row["question"], flag]
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("questions", nargs="+")
    parser.add_argument("--cautious", action="store_true")
    parser.add_argument("--no-evidence", action="store_true")
    args = parser.parse_args()
    questions = [q.strip() for q in args.questions]
    if not all(questions):
        parser.error("Questions must be non-empty")
    torch.set_num_threads(4)
    for row in respond(questions, args.cautious, {} if args.no_evidence else None):
        print(json.dumps(row, ensure_ascii=False))
