"""Score one or more English questions using the saved CPU classifier."""
import argparse
from pathlib import Path

import numpy as np
import torch

from features import encode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("questions", nargs="+")
    parser.add_argument("--model", type=Path, default=Path.home() / "models/Qwen3-0.6B")
    parser.add_argument("--probe", type=Path, default=Path(__file__).parent / "results/probe.npz")
    parser.add_argument("--cautious", action="store_true", help="Use the validation FPR threshold")
    args = parser.parse_args()
    questions = [q.strip() for q in args.questions]
    if not all(questions):
        parser.error("Please supply non-empty questions")
    torch.set_num_threads(6)
    with np.load(args.probe) as head:
        threshold = float(head["cutoff"]) if args.cautious else 0.5
        x = encode(args.model, questions)
        scores = 1 / (1 + np.exp(-(x @ head["weights"] + head["bias"])))
    for question, score in zip(questions, scores):
        route = "clarify" if score >= threshold else "answer"
        print(f"{route}  score={score:.4f}  threshold={threshold:.4f}  {question}")


if __name__ == "__main__":
    main()
