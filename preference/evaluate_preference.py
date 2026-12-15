"""Compare validation-selected DPO with QWEN_4B and CLARIFICATION under the CLASSIFIER default route."""
import argparse
from collections import Counter
import torch
from peft import PeftModel
from preference_data import HERE, PREV, paths, evaluation, load_model, retrieval, write_json, read, infer
from evaluate_clarification import evaluate_texts
from diagnostics import duplicate
from score import differences, metrics


def adapted(model, epoch, strong=False):
    if not epoch:
        return model
    return PeftModel.from_pretrained(model, paths(strong)[1] / f"epoch-{epoch}").merge_and_unload(safe_merge=True).eval()


def generate_set(questions, evidence, epoch, split, strong):
    path = paths(strong)[0] / f"{split}_{epoch}.json"
    if path.is_file() and set(read(path)) == set(questions):
        return read(path)
    tok, model, _ = load_model()
    return infer((tok, adapted(model, epoch, strong), 0), questions, evidence, path)


def diagnostics(out):
    counts = Counter(out.values())
    return dict(total=len(out), unique=len(counts), identical_sides=sum(map(duplicate, out.values())),
                incomplete=sum(not s.endswith("?") for s in out.values()), most_common=counts.most_common(3))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--strong", action="store_true")
    strong = parser.parse_args().strong
    output, _ = paths(strong)
    evidence = retrieval()
    validation = [r for r in evaluation("val200") if r["label"]]
    qs = [r["question"] for r in validation]
    summaries = []
    for epoch in (0, 1, 2):
        if not epoch:
            out = read(PREV / "results/val_0.json")
        else:
            out = generate_set(qs, evidence, epoch, "val", strong)
            torch.cuda.empty_cache()
        assert set(qs) == set(out)
        stat, _ = evaluate_texts(validation, out)
        stat.update(epoch=epoch, identical_sides=sum(map(duplicate, out.values())))
        summaries.append(stat)
        print(stat)
    # Retain the CLARIFICATION score. Break ties with fewer identical options, then earlier epoch.
    best = max(summaries[1:], key=lambda x: (x["score"], -x["identical_sides"]))
    beats = best["score"] > summaries[0]["score"] and best["identical_sides"] <= summaries[0]["identical_sides"]
    epoch = best["epoch"]
    write_json(output / "selection.json", dict(validation=summaries, candidate=epoch, beats_base=beats))
    if strong and not beats:
        print("Higher learning rate did not pass validation. No additional test run.")
        return
    rows = evaluation("test")
    qs = [r["question"] for r in rows if r["default"]]
    archive = read(HERE.parent / "qa/results/outputs.json")
    base = {(x["question"], int(x["route"]=="clarify")): x["after"] for x in archive}
    prev = read(PREV / "results/outputs.json")
    assert all(x["before"] == base[x["question"], 1] for x in prev)
    texts = dict(qwen_4b={q: base[q, 1] for q in qs}, clarification={x["question"]:x["after"] for x in prev},
                 preference=generate_set(qs, evidence, epoch, "test", strong))
    assert all(set(t) == set(qs) and all(t.values()) for t in texts.values())
    write_json(output / "outputs.json", [dict(question=q, before=texts["qwen_4b"][q],
                                               clarification=texts["clarification"][q], after=texts["preference"][q]) for q in qs])
    report = {"diagnostics": {}, "routing": {}}
    for key, out in texts.items():
        report["diagnostics"][key] = diagnostics(out)
        all_outputs = {**base, **{(q, 1): t for q, t in out.items()}}
        report["routing"][key] = metrics(rows, all_outputs, "default")[0]
    for name in ["correct", "exact", "boundary", "tp", "fp"]:
        assert len({item[name] for item in report["routing"].values()}) == 1
    tp = [r for r in rows if r["label"] and r["default"]]
    for name, subset in [("all",tp), ("hit",[r for r in tp if evidence[r["question"]]]),
                         ("miss",[r for r in tp if not evidence[r["question"]]])]:
        data = report[name] = {}
        flags = {}
        for key, out in texts.items():
            data[key], flags[key] = evaluate_texts(subset, out)
        for key in ("qwen_4b", "clarification"):
            data["vs_"+key] = differences(flags[key], flags["preference"])
    write_json(output / "metrics.json", report)
    print(report["all"]["preference"])
    print("PREFERENCE_DONE")


if __name__ == "__main__":
    main()
