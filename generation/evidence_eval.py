"""RETRIEVED: add EVIDENCE's frozen original-query snippets after routing, keeping the ROUTE_SFT policies fixed."""
import json
from pathlib import Path

import numpy as np

from data import RUN, evaluation
from evaluate import RESULTS, generate, load, write_json
from score import differences, metrics


def main():
    rows = evaluation("test")
    questions = [r["question"] for r in rows]
    with np.load(Path(__file__).resolve().parents[1] / "cache/evidence.npz") as cache:
        # EVIDENCE ends with a second copy of val200 for its web-cache check.
        end = len(cache["questions"]) - 200
        start = end - len(rows)
        if cache["questions"][start:end].tolist() != questions:
            raise ValueError("Retrieval data order mismatch")
        evidence = dict(zip(questions, map(json.loads, cache["documents"][start:end])))
    print("test coverage", sum(bool(docs) for docs in evidence.values()))
    original = json.loads((RESULTS / "test_outputs.json").read_text())
    choice = json.loads((RESULTS / "selection.json").read_text())
    generator = load(RUN)
    systems = {}
    for key in ("before", "after"):
        text = {(r["question"], int(r["route"] == "clarify")): r[key] for r in original}
        augmented = text.copy()
        for flag, route in [(0, "answer"), (1, "clarify")]:
            hits = [q for q, path in text if path == flag and evidence[q]]
            epoch = choice[route] if key == "after" else 0
            if key == "after" and epoch == 0:
                augmented.update({(q, flag): systems["before_rag"][q, flag] for q in hits})
            else:
                augmented.update(generate(generator, epoch, flag, hits, batch_size=24, evidence=evidence))
            print(key, route, len(hits))
        systems[key] = text
        systems[key + "_rag"] = augmented
    report = {}
    for policy in ("sft", "default", "cautious"):
        scores, vectors = {}, {}
        for name, outputs in systems.items():
            scores[name], vectors[name] = metrics(rows, outputs, policy)
        report[policy] = dict(scores=scores,
                              retrieval_delta=differences(vectors["after"], vectors["after_rag"]),
                              training_delta=differences(vectors["before_rag"], vectors["after_rag"]),
                              combined_delta=differences(vectors["before"], vectors["after_rag"]))
        print(policy, {k: [v["correct"], v["boundary"], v["contrast_hits"]] for k,v in scores.items()})
    for r in original:
        q = r["question"]
        r["documents"] = len(evidence[q])
        for key in ("before_rag", "after_rag"):
            r[key] = systems[key][q, int(r["route"] == "clarify")]
    write_json(RESULTS / "retrieved_outputs.json", original)
    write_json(RESULTS / "retrieved_metrics.json", report)
    print("RETRIEVED_DONE")


if __name__ == "__main__":
    main()
