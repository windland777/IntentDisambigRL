"""Local question answering with automatic clarification."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("questions", nargs="+")
    parser.add_argument("--probe", type=Path, help="Trained linear classifier (.npz)")
    parser.add_argument("--encoder", type=Path, help="Local Qwen3-0.6B directory")
    parser.add_argument("--model", type=Path, help="Local Qwen3.5-4B directory")
    parser.add_argument("--cautious", action="store_true", help="Use the conservative routing threshold")
    parser.add_argument("--route-only", action="store_true", help="Run the CPU classifier only")
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--evidence", type=Path, help="Local JSON, NumPy cache or search SQLite database")
    sources.add_argument("--no-evidence", action="store_true")
    args = parser.parse_args()
    questions = [q.strip() for q in args.questions]
    if not all(questions):
        parser.error("Questions must be non-empty.")
    import torch
    from qa.predict import respond
    torch.set_num_threads(4)
    try:
        rows = respond(questions, cautious=args.cautious,
                       evidence={} if args.no_evidence else args.evidence,
                       probe=args.probe, encoder=args.encoder, model=args.model,
                       route_only=args.route_only)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    for row in rows:
        print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
