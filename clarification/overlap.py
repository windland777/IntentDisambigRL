"""Estimate template and wording overlap without exposing any references to generation."""
from common import RESULTS, evaluation, write_json, normalize, norm
import json


def inspect(train, rows):
    ids = {normalize(r["question"]) for r in train}
    words = [(r["question"], set(norm(r["question"]).split())) for r in train]
    found = []
    for r in rows:
        q = r["question"]
        if normalize(q) in ids:
            raise ValueError(f"Direct overlap: {q}")
        s = set(norm(q).split())
        j, best = max((len(s & t)/len(s | t), other) for other, t in words)
        if j >= 0.8:
            found.append(dict(question=q, nearest_train=best, jaccard=j))
    return dict(n=len(rows), normalized_identical=0, near_matches=found)


if __name__ == "__main__":
    train = json.loads((RESULTS / "train.json").read_text())
    assert len(train) == len({normalize(r["question"]) for r in train})
    report = {split: inspect(train, evaluation(split)) for split in ("val200", "test")}
    write_json(RESULTS / "overlap.json", report)
    for k, v in report.items():
        print(k, v["n"], len(v["near_matches"]), v["near_matches"][:2])
