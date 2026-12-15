"""Construct evaluation-only review panels. These files are never used for generation."""
import json
import random
from dimensions import ROOT, RESULTS, read, write_json
from common import evaluation


def main():
    folder = ROOT/"E15_best_of_4/results"
    with (folder/"panel.jsonl").open(encoding="utf8") as f:
        fixed = {r["question"] for r in map(json.loads,f)}
    with (ROOT/"E8_routing/results/sample.jsonl").open(encoding="utf8") as f:
        previous = {r["question"] for r in map(json.loads,f)}
    records = {r["question"]:r["refs"] for r in evaluation("test") if r["label"] and r["default"]}
    others = sorted(records.keys()-previous)
    assert len(fixed)==50 and fixed<=previous and len(others)>=50
    extra = random.Random(1601).sample(others,50)
    panels = {q:dict(panel="fixed" if q in fixed else "extra",gold=records[q])
              for q in sorted(fixed)+extra}
    write_json(RESULTS/"panels.json",panels)
    print(len(others),"eligible outside E8,", len(panels),"reviewed questions planned")


if __name__=="__main__":
    main()
