"""Paired review of the same questions with model identity hidden in the review file."""
import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def main():
    parser = argparse.ArgumentParser()
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--filtered", action="store_true")
    variants.add_argument("--qwen_4b", action="store_true")
    variants.add_argument("--clarification", action="store_true")
    variants.add_argument("--preference", action="store_true")
    variants.add_argument("--reranked", action="store_true")
    args = parser.parse_args()
    prefix = "filtered_" if args.filtered else ""
    output_file = "filtered_outputs.json" if args.filtered else "test_outputs.json"
    systems = ("before_rag", "filtered") if args.filtered else ("before", "after")
    results = RESULTS
    routed = args.clarification or args.preference or args.reranked
    if args.qwen_4b or routed:
        directory = ("reranking" if args.reranked else "preference" if args.preference else
                     "clarification" if args.clarification else "qa")
        results = HERE.parent / directory / "results"
        output_file = "outputs.json"
    with (HERE.parent / "routing/results/sample.jsonl").open(encoding="utf-8") as f:
        gold = {r["question"]: r["gold"] for r in map(json.loads, f)}
    with (HERE.parent / "classifier/results/predictions.csv").open(encoding="utf-8") as f:
        eligible = sorted(r["question"] for r in csv.DictReader(f) if r["split"] == "test"
                          and r["qwen"] == "1" and r["question"] in gold)
    questions = random.Random(42).sample(eligible, 50)
    outputs = {r["question"]: r for r in json.loads((results / output_file).read_text(encoding="utf-8"))
               if routed or r["route"] == "clarify"}
    items = {}
    pairs = []
    for q in questions:
        pair = []
        for model in systems:
            text = outputs[q][model]
            uid = hashlib.sha256((q + "\n" + text).encode()).hexdigest()[:12]
            items[uid] = dict(id=uid, question=q, gold=gold[q], text=text)
            pair.append(uid)
        pairs.append(pair)
    with (results / f"{prefix}review_sample.jsonl").open("w", encoding="utf-8") as f:
        for key in sorted(items):
            print(json.dumps(items[key], ensure_ascii=False), file=f)
    path = results / f"{prefix}review.csv"
    if (args.qwen_4b or routed) and not path.exists():
        source = HERE.parent / "qa/results/review.csv" if routed else RESULTS / "filtered_review.csv"
        with source.open(encoding="utf-8") as f:
            known = {r["id"]: r["useful"] for r in csv.DictReader(f)}
        previous = ["clarification"] if args.preference or args.reranked else []
        if args.reranked:
            previous.append("preference")
        for name in previous:
            with (HERE.parent / name / "results/review.csv").open(encoding="utf-8") as f:
                known.update({r["id"]: r["useful"] for r in csv.DictReader(f)})
        if args.reranked and (results / "panel.csv").exists():
            with (results / "panel.csv").open(encoding="utf-8") as f:
                known.update({r["id"]: r["useful"] for r in csv.DictReader(f) if r["useful"]})
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "useful"])
            writer.writerows((key, known.get(key, "")) for key in sorted(items))
        print(sum(k not in known for k in items), "new follow-up questions to review")
        return
    if not path.exists():
        print(len(items), "unique follow-up questions to review")
        return
    with path.open(encoding="utf-8") as f:
        marks = list(csv.DictReader(f))
        pending = [r for r in marks if not r["useful"]]
        if pending:
            print(len(pending), "follow-up questions remain unreviewed")
            return
        scores = {r["id"]: int(r["useful"]) for r in marks}
    if scores.keys() != items.keys() or set(scores.values()) - {0, 1}:
        raise ValueError("Review does not match sampled questions")
    ratings = [(scores[a], scores[b]) for a, b in pairs]
    result = dict(n=len(ratings), before=sum(a for a, b in ratings), after=sum(b for a, b in ratings),
                  improved=sum(a < b for a, b in ratings), regressed=sum(a > b for a, b in ratings))
    print(result)
    (results / f"{prefix}review_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
