"""Route English questions with E6, then generate each chosen response using the SFT model."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from generate import E6, MODEL, PROMPTS, generate, load_generator

sys.path.insert(0, str(E6))
from features import encode


def respond(questions, cautious=False, encoder=Path.home() / "models/Qwen3-0.6B", model=MODEL):
    with np.load(E6 / "results/probe.npz") as head:
        threshold = float(head["cutoff"]) if cautious else 0.5
        hidden = encode(encoder, questions)
        scores = 1 / (1 + np.exp(-(hidden @ head["weights"] + head["bias"])))
    generator = load_generator(model)
    rows = [dict(question=q, score=float(score), threshold=threshold,
                 route="clarify" if score >= threshold else "answer")
            for q, score in zip(questions, scores)]
    for route in PROMPTS:
        selected = [r for r in rows if r["route"] == route]
        for start in range(0, len(selected), 48):
            batch = selected[start:start + 48]
            texts = generate(generator, route, [r["question"] for r in batch])
            for row, text in zip(batch, texts):
                row["response"] = text
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("questions", nargs="+")
    parser.add_argument("--cautious", action="store_true")
    args = parser.parse_args()
    questions = [q.strip() for q in args.questions]
    if not all(questions):
        parser.error("Questions must be non-empty")
    torch.set_num_threads(6)
    for row in respond(questions, args.cautious):
        print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
