"""Verify aggregate classification and generation metrics on the shared split."""
import json
import math

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def rows(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))



def main():
    policies = rows("training/routing_metrics.csv")
    assert len(policies) == 10
    for record in policies:
        assert float(record["n"]) == 1038
        expected = (float(record["recall_amb"]) + 1 - float(record["fpr_una"])) / 2
        assert math.isclose(expected, float(record["bal_acc"]))
    table = {r["model"]: r for r in rows("classifier/results/metrics.csv")
             if r["split"] == "test"}
    for name in ("SFT", "tfidf", "qwen", "qwen_cautious"):
        row = table[name]
        assert int(row["n"]) == 1038
        score = (float(row["recall"]) + 1 - float(row["fpr"])) / 2
        assert math.isclose(score, float(row["balanced_accuracy"]))
        print(f"{name:<14} balanced accuracy {score:.2%}")
    decisions = {r["policy"]: r for r in rows("routing/results/metrics.csv")}
    base = decisions["classifier"]
    assert int(base["tp"]) == 305 and int(base["fp"]) == 178
    assert math.isclose((305 / 500 + 1 - 178 / 538) / 2, float(table["qwen"]["balanced_accuracy"]))
    records = json.loads((ROOT / "qa/results/metrics.json").read_text(encoding="utf-8"))
    versions = records["all"]["default"]
    hits = [int(base["clear_correct"])]
    for name in ("retrieved", "qwen_4b"):
        r = versions[name]
        assert (r["tp"], r["fp"], r["n_clear"]) == (305, 178, 538)
        assert math.isclose(r["correct"] / 538, r["clear_solved"])
        hits.append(r["correct"])
    assert hits == [66, 140, 178]
    print("Clear question hits out of 538:", hits)


if __name__ == "__main__":
    main()
