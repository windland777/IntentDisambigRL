"""Select by a fixed validation rule, then replay CLASSIFIER default clarifications."""
from collections import Counter
import json
import torch
from peft import PeftModel
import numpy as np
from common import (HERE, RESULTS, RUN, load_model, generate, retrieval, evaluation,
                    reward, write_json, normalize)
from score import contrast_hit, differences, metrics


def evaluate_texts(rows, outputs):
    questions = [r["question"] for r in rows]
    texts = [outputs[q] for q in questions]
    counts = Counter(normalize(t) for t in texts)
    repeats = sum(max(0, n-3) for n in counts.values())
    lexical = [contrast_hit(r["question"], t, r["refs"]) for r, t in zip(rows, texts)]
    strict = [reward(r["question"], t, r["refs"]) for r, t in zip(rows, texts)]
    summary = dict(n=len(rows), lexical=sum(lexical), two_sided=sum(strict), extra_repeats=repeats,
                   incomplete=sum(not t.endswith("?") for t in texts),
                   mean_words=sum(len(t.split()) for t in texts)/len(texts),
                   score=sum(strict)-repeats)
    return summary, dict(lexical=np.array(lexical), two_sided=np.array(strict))


def infer(generator, qs, evidence, path):
    out = json.loads(path.read_text()) if path.exists() else {}
    if not set(out).issubset(qs):
        raise ValueError("Unaligned evaluation cache")
    order = sorted(qs, key=lambda q: (len(q) + sum(len(t)+len(s) for t,s in evidence[q]), q))
    for i in range(0, len(order), 24):
        batch = [q for q in order[i:i+24] if q not in out]
        if not batch:
            continue
        results = generate(generator, 0, 1, batch, batch_size=24, evidence=evidence)
        out.update({q: results[q, 1] for q in batch})
        write_json(path, out)
        print(path.name, len(out), len(order))
    return out


def adapted(model, epoch):
    if epoch == 0:
        return model
    # Recreate the base each time to avoid accumulating BF16 rounding across adapters.
    wrapped = PeftModel.from_pretrained(model, RUN / f"epoch-{epoch}")
    return wrapped.merge_and_unload(safe_merge=True).eval()


def main():
    evidence = retrieval()
    validation = [r for r in evaluation("val200") if r["label"]]
    scores = []
    for epoch in (0, 1, 2):
        path = RESULTS / f"val_{epoch}.json"
        ready = path.is_file() and len(json.loads(path.read_text())) == len(validation)
        gen = None
        if not ready:
            tok, base, _ = load_model()
            gen = (tok, adapted(base, epoch), 0)
            del base
        outputs = infer(gen, [r["question"] for r in validation], evidence, path)
        summary, _ = evaluate_texts(validation, outputs)
        scores.append(dict(epoch=epoch, **summary))
        print(scores[-1])
        del gen
        torch.cuda.empty_cache()
    chosen = max(scores[1:], key=lambda s: s["score"])
    epoch = chosen["epoch"]
    selection = dict(validation=scores, candidate=epoch, beats_base=chosen["score"] > scores[0]["score"])
    write_json(RESULTS / "selection.json", selection)
    rows = evaluation("test")
    archive = json.loads((HERE.parent / "qa/results/outputs.json").read_text())
    old = {(x["question"], int(x["route"] == "clarify")): x["after"] for x in archive}
    qs = [r["question"] for r in rows if r["default"]]
    path = RESULTS / f"test_{epoch}.json"
    gen = None
    if not path.is_file() or len(json.loads(path.read_text())) != len(qs):
        tok, base, _ = load_model()
        gen = (tok, adapted(base, epoch), 0)
    after = infer(gen, qs, evidence, path)
    before = {q: old[q, 1] for q in qs}
    new = {**old, **{(q, 1): t for q, t in after.items()}}
    report = {}
    for name, out in (("qwen_4b", old), ("candidate", new)):
        report[name], _ = metrics(rows, out, "default")
    assert all(report["qwen_4b"][k] == report["candidate"][k] for k in ["correct", "exact", "boundary", "tp", "fp"])
    tp = [r for r in rows if r["label"] and r["default"]]
    for name, subset in [("all", tp), ("hit", [r for r in tp if evidence[r["question"]]]),
                         ("miss", [r for r in tp if not evidence[r["question"]]])]:
        a, x = evaluate_texts(subset, before)
        b, y = evaluate_texts(subset, after)
        report[name] = dict(qwen_4b=a, candidate=b, changes=differences(x, y))
    write_json(RESULTS / "outputs.json", [dict(question=q, before=before[q], after=after[q]) for q in qs])
    write_json(RESULTS / "metrics.json", report)
    print(report["all"])
    print("CLARIFICATION_DONE")


if __name__ == "__main__":
    main()
