"""End-to-end local inference with the classifier routing and validation-selected generator heads."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from data import HERE, RUN
from evaluate import RESULTS, generate, load
from evaluate_filtered import RUN as CLARIFY_RUN

CLASSIFIER = HERE.parent / "classifier"
sys.path.insert(0, str(CLASSIFIER.parent))
from classifier.inference import score_questions


def respond(questions, cautious=False, evidence=None, variant="retrieved"):
    scores, cutoff = score_questions(questions, cautious)
    if variant == "retrieved":
        generator = load(None)
        selection = {"answer": 0, "clarify": 0}
    elif variant == "filtered":
        generator = load(CLARIFY_RUN)
        selection = json.loads((RESULTS / "filtered_selection.json").read_text(encoding="utf-8"))
    else:
        generator = load(RUN)
        selection = json.loads((RESULTS / "selection.json").read_text(encoding="utf-8"))
    rows = []
    for question, score in zip(questions, scores):
        route = "clarify" if score >= cutoff else "answer"
        rows.append(dict(question=question, score=float(score), threshold=cutoff, route=route, variant=variant,
                         documents=min(len(evidence[question]), 5) if evidence else 0,
                         epoch=selection[route]))
    for flag, key in [(1, "clarify"), (0, "answer")]:
        group = [r for r in rows if r["route"] == key]
        if group:
            texts = generate(generator, selection[key], flag, [r["question"] for r in group],
                             batch_size=24, evidence=evidence)
            for row in group:
                row["response"] = texts[row["question"], flag]
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("questions", nargs="+")
    parser.add_argument("--cautious", action="store_true")
    parser.add_argument("--variant", choices=["route_sft", "retrieved", "filtered"], default="retrieved")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--evidence", type=Path, help="JSON mapping question to a list of [title, snippet] pairs")
    source.add_argument("--replay", action="store_true", help="Use evidence cached original-query search results")
    args = parser.parse_args()
    questions = [q.strip() for q in args.questions]
    if not all(questions):
        parser.error("Empty question")
    evidence = None
    cache_path = Path(__file__).resolve().parents[1] / "cache/evidence.npz"
    if args.replay or (args.variant == "retrieved" and not args.evidence and cache_path.exists()):
        with np.load(cache_path) as cache:
            # Exclude the final web200 duplicate of val200.
            stored = dict(zip(cache["questions"][:-200], cache["documents"][:-200]))
            evidence = {q: json.loads(stored.get(q, "[]")) for q in questions}
    if args.evidence:
        evidence = json.loads(args.evidence.read_text(encoding="utf-8"))
        if not isinstance(evidence, dict):
            parser.error("Expected an object keyed by question")
        for q in questions:
            docs = evidence.setdefault(q, [])
            if not isinstance(docs, list) or not all(
                isinstance(doc, list) and len(doc) == 2 and all(isinstance(s, str) for s in doc)
                for doc in docs
            ):
                parser.error("Expected a list of [title, snippet] string pairs for each question")
    torch.set_num_threads(4)
    for result in respond(questions, args.cautious, evidence, args.variant):
        print(json.dumps(result, ensure_ascii=False))
