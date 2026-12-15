"""Score a question using cached web search, supplied results, or CLASSIFIER on a miss."""
import argparse
import json
from pathlib import Path
import sqlite3

import numpy as np
import torch

from evidence import evidence_features, fused_scores
from retrieve import clean, encode, web_results


def predict(question, docs, model, head, cautious=False):
    question = question.strip()
    if not question:
        raise ValueError("Question is empty")
    docs = [(clean(t), clean(s)) for t, s in docs if clean(t)][:5]
    texts = [question]
    if docs:
        texts.append(" | ".join(t for t, _ in docs))
    vectors = encode(model, texts)
    q_logit = vectors[0] @ head["question_weights"] + head["question_bias"]
    base = 1 / (1 + np.exp(-q_logit))
    score = base
    if docs:
        overlap = np.array([evidence_features(question, docs)])
        score = fused_scores([q_logit], vectors[1:], overlap, head)[0]
    threshold = float(head["cutoff"]) if cautious else 0.5
    return dict(question=question, n_hits=len(docs), classifier=float(base), evidence=float(score),
                threshold=threshold, route="clarify" if score >= threshold else "answer")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--results", type=Path, help="JSON list of objects with title and snippet")
    parser.add_argument("--cache", type=Path, default=Path(__file__).resolve().parents[1] / "cache/search.sqlite")
    parser.add_argument("--model", type=Path, default=Path.home() / "models/Qwen3-0.6B")
    parser.add_argument("--cautious", action="store_true")
    args = parser.parse_args()
    if args.results:
        rows = json.loads(args.results.read_text(encoding="utf-8"))
        docs = [(row["title"], row["snippet"]) for row in rows]
    elif args.cache.exists():
        db = sqlite3.connect(f"file:{args.cache}?mode=ro", uri=True)
        try:
            docs = web_results(db, args.question)
        finally:
            db.close()
    else:
        docs = []
    torch.set_num_threads(6)
    with np.load(Path(__file__).parent / "results/fusion.npz") as head:
        result = predict(args.question, docs, args.model, head, args.cautious)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
