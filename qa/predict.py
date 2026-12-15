"""Classify each question, retrieve local snippets and generate a response."""
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from classifier.inference import score_questions
from qa.sources import lookup


def route_questions(questions, cautious=False, evidence=None, *, probe=None, encoder=None):
    scores, threshold = score_questions(questions, cautious, probe, encoder)
    if not isinstance(evidence, dict):
        evidence = lookup(questions, evidence)
    docs = {q: evidence.get(q, [])[:5] for q in questions}
    rows = [dict(question=q, score=float(score), threshold=threshold, documents=len(docs[q]),
                 route="clarify" if score >= threshold else "answer")
            for q, score in zip(questions, scores, strict=True)]
    return rows, docs


def respond(questions, cautious=False, evidence=None, *, adapt_clarify=None, probe=None,
            encoder=None, model=None, route_only=False):
    rows, docs = route_questions(questions, cautious, evidence, probe=probe, encoder=encoder)
    if route_only:
        return rows
    from qa.compare import generate, load_model
    generator = load_model(model)
    # Generate direct answers before loading any optional clarification adapter.
    for flag, tag in enumerate(("answer", "clarify")):
        group = [r for r in rows if r["route"] == tag]
        if not group:
            continue
        if flag and adapt_clarify:
            generator = (generator[0], adapt_clarify(generator[1]), 0)
        outputs = generate(generator, 0, flag, [r["question"] for r in group],
                           batch_size=24, evidence=docs)
        for row in group:
            row["response"] = outputs[row["question"], flag]
    return rows


if __name__ == "__main__":
    from ask import main
    main()
