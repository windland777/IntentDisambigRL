"""Test the validation-selected clarification adapter without changing direct answers."""
import argparse
import json
import torch
import sys
from common import HERE, RESULTS
from evaluate_clarification import adapted
# ROUTE_SFT also has a predict.py. Resolve the QWEN_4B entry point explicitly.
sys.path.insert(0, str(HERE.parent))
from qa.predict import respond


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("questions", nargs="+")
    parser.add_argument("--cautious", action="store_true")
    parser.add_argument("--no-evidence", action="store_true")
    parser.add_argument("--epoch", type=int, choices=(0, 1, 2), help="Override validation choice. 0 uses QWEN_4B.")
    args = parser.parse_args()
    questions = [q.strip() for q in args.questions]
    if not all(questions):
        parser.error("Questions must be non-empty")
    epoch = args.epoch
    if epoch is None:
        selection = json.loads((RESULTS / "selection.json").read_text())
        epoch = selection["candidate"] if selection["beats_base"] else 0
    torch.set_num_threads(4)
    for row in respond(questions, args.cautious, {} if args.no_evidence else None,
                       adapt_clarify=lambda model: adapted(model, epoch)):
        row["adapter_epoch"] = epoch if row["route"] == "clarify" else 0
        print(json.dumps(row, ensure_ascii=False))
