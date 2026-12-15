"""Validate a shorter answer instruction before evaluating it on the default classifier route."""
import json

from compare import (RESULTS, check_repeated_words, differences, evaluation, generate,
                     load_model, metrics, retrieval, write_json)
from score import matches


def summarize(rows, outputs):
    triples = [matches(outputs[r["question"], 0], r["refs"]) for r in rows]
    return dict(zip(("correct", "boundary", "exact"), map(sum, zip(*triples))))


def run():
    evidence = retrieval()
    generator = load_model()

    def answer(rows, concise):
        questions = sorted((r["question"] for r in rows), key=lambda q: (len(evidence[q]), len(q), q))
        return generate(generator, 0, 0, questions, batch_size=24, evidence=evidence, concise=concise)

    val = [r for r in evaluation("val200") if not r["label"]]
    normal, short = answer(val, False), answer(val, True)
    a, b = summarize(val, normal), summarize(val, short)
    selected = b["boundary"] >= a["boundary"] and b["exact"] > a["exact"]
    validation = dict(n=len(val), original=a, concise=b, selected=selected)
    print(validation, flush=True)
    write_json(RESULTS / "concise_validation.json", validation)
    if not selected:
        return
    rows = evaluation("test")
    archived = json.loads((RESULTS / "outputs.json").read_text(encoding="utf-8"))
    original = {(x["question"], int(x["route"] == "clarify")): x["after"] for x in archived}
    # Generate for every direct route, including missed ambiguities. Labels only enter scoring.
    new = answer([r for r in rows if not r["default"]], True)
    merged = {**original, **new}
    write_json(RESULTS / "concise_answers.json", {q: text for (q, _), text in new.items()})
    baseline = {(r["question"], int(r["route"] == "clarify")): r["before"] for r in archived}
    report = {}
    for key, subset in [("all", rows), ("hit", [r for r in rows if evidence[r["question"]]]),
                        ("miss", [r for r in rows if not evidence[r["question"]]])]:
        old, x = metrics(subset, original, "default")
        current, y = metrics(subset, merged, "default")
        _, z = metrics(subset, baseline, "default")
        report[key] = dict(original=old, concise=current, vs_original=differences(x, y),
                           vs_retrieved=differences(z, y),
                           boundary_excluding_question_vs_retrieved=check_repeated_words(subset, baseline, merged, "default"))
        print(key, current, flush=True)
    write_json(RESULTS / "concise_metrics.json", report)


if __name__ == "__main__":
    run()
