"""QWEN_4B direct answers, optional PREFERENCE DPO adapter for clarifications only."""
import argparse
import json
import sys
import torch
from preference_data import HERE, paths, read
from evaluate_preference import adapted
sys.path.insert(0, str(HERE.parent))
from qa.predict import respond


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("questions", nargs="+")
    parser.add_argument("--epoch", type=int, choices=(0, 1, 2))
    parser.add_argument("--strong", action="store_true", help="Use the 8e-5 control configuration")
    parser.add_argument("--cautious", action="store_true")
    parser.add_argument("--no-evidence", action="store_true")
    args = parser.parse_args()
    qs = [q.strip() for q in args.questions]
    if not all(qs):
        parser.error("Empty question")
    epoch = args.epoch
    if epoch is None:
        selection = read(paths(args.strong)[0] / "selection.json")
        epoch = selection["candidate"] if selection["beats_base"] else 0
    torch.set_num_threads(4)
    for row in respond(qs, args.cautious, {} if args.no_evidence else None,
                       adapt_clarify=lambda model: adapted(model, epoch, args.strong)):
        row["dpo_epoch"] = epoch if row["route"] == "clarify" else 0
        row["dpo_lr"] = (8e-5 if args.strong else 1.5e-5) if row["dpo_epoch"] else None
        print(json.dumps(row, ensure_ascii=False))
