"""Shared paths and training inputs. Generation never sees reference rewrites."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "clarification"
RESULTS = HERE / "results"
RUN = Path(__file__).resolve().parents[1] / "cache/preference"
sys.path.insert(0, str(PREV))
from common import load_model, retrieval, prompt, evaluation, normalize, write_json, task_rows
from evaluate_clarification import infer


def paths(strong):
    if strong:
        return RESULTS / "lr8e-5", RUN / "lr8e-5"
    return RESULTS, RUN


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def inputs():
    rows = read(PREV / "results/train.json")
    train = {q for q, label, _ in task_rows("train") if label}
    blocked = {normalize(q) for split in ("val200", "test_full") for q, _, _ in task_rows(split)}
    qs = [r["question"] for r in rows]
    if len(set(qs)) != len(rows) or not set(qs) <= train or any(normalize(q) in blocked for q in qs):
        raise ValueError("Invalid preference training split")
    cache = retrieval()
    docs = {q: [(title, snippet[:100]) for title, snippet in cache.get(q, [])[:2]] for q in qs}
    assert all(len(docs[r["question"]]) == r["documents"] for r in rows)
    return rows, docs


if __name__ == "__main__":
    RESULTS.mkdir(exist_ok=True)
    rows, docs = inputs()
    path = RESULTS / "base_train.json"
    qs = [row["question"] for row in rows]
    if not path.exists() or set(read(path)) != set(qs):
        infer(load_model(), qs, docs, path)
    print("TRAIN_ROLLOUTS_DONE", len(qs))
