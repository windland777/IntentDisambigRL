"""Clarification-only adaptation with retrieval and the frozen original answer branch."""
from collections import Counter
import json
from pathlib import Path
import re

import numpy as np

from data import evaluation
from evaluate import RESULTS, generate, load, write_json
from score import contrast_hit, differences, metrics


RUN = Path(__file__).resolve().parents[1] / "cache/filtered_clarification"


def diagnostics(rows, predictions):
    texts = [predictions[r["question"], 1] for r in rows]
    counts = Counter(texts)
    years = sum(bool(re.search(r"\b(?:19|20)\d{2}\b", text)) for text in texts)
    return dict(n=len(rows), distinct=len(counts), years=years, most_common=counts.most_common(3),
                repeats_over_three=sum(max(0, n-3) for n in counts.values()))


def main():
    validation, test = evaluation("val200"), evaluation("test")
    all_rows = validation + test
    with np.load(Path(__file__).resolve().parents[1] / "cache/evidence.npz") as cache:
        end = len(cache["questions"]) - len(validation)
        section = slice(end-len(all_rows), end)
        questions = cache["questions"][section].tolist()
        if questions != [r["question"] for r in all_rows]:
            raise ValueError("evidence cache mismatch")
        docs = dict(zip(questions, map(json.loads, cache["documents"][section])))

    generator = load(RUN)
    ambiguous = [r for r in validation if r["label"]]
    scores = []
    for epoch in range(generator[2]+1):
        outputs = generate(generator, epoch, 1, [r["question"] for r in ambiguous],
                           batch_size=24, evidence=docs)
        row = diagnostics(ambiguous, outputs)
        hits = sum(contrast_hit(r["question"], outputs[r["question"], 1], r["refs"]) for r in ambiguous)
        row.update(epoch=epoch, hits=hits, objective=hits-row["repeats_over_three"])
        scores.append(row)
        print("validation", row)
    best = max(scores, key=lambda r: r["objective"])["epoch"]
    write_json(RESULTS / "filtered_selection.json", dict(answer=0, clarify=best, validation=scores))

    records = json.loads((RESULTS / "retrieved_outputs.json").read_text(encoding="utf-8"))
    plain, rag = {}, {}
    for r in records:
        key = r["question"], int(r["route"] == "clarify")
        plain[key], rag[key] = r["before"], r["before_rag"]
    selected = rag.copy()
    qs = [q for q, branch in rag if branch == 1]
    if best:
        selected.update(generate(generator, best, 1, qs, batch_size=24, evidence=docs))
    review = [r for r in test if (r["question"], 1) in rag]
    report = dict(diagnostics=diagnostics(review, selected))
    for policy in ("sft", "default", "cautious"):
        _, a = metrics(test, plain, policy)
        _, b = metrics(test, rag, policy)
        summary, c = metrics(test, selected, policy)
        report[policy] = dict(scores=summary, vs_original=differences(a, c), vs_retrieval=differences(b, c))
        print(policy, summary)
    for r in records:
        r["filtered"] = selected[r["question"], int(r["route"] == "clarify")]
    write_json(RESULTS / "filtered_outputs.json", records)
    write_json(RESULTS / "filtered_metrics.json", report)
    print("FILTERED_DONE")


if __name__ == "__main__":
    main()
