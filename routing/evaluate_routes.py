"""Paired evaluation of routing, clarification and direct answers on test_full."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
# The legacy analysis module changes cwd on import.
cwd = Path.cwd()
sys.path.insert(0, str(HERE.parent / "training"))
try:
    from analyze_ida import answer_correct, gold_answers, norm, question_of
finally:
    os.chdir(cwd)


def read_data(root):
    with (HERE.parent / "classifier/results/predictions.csv").open(encoding="utf-8") as f:
        routes = {r["question"]: r for r in csv.DictReader(f) if r["split"] == "test"}
    split = pq.read_table(root / "data/test_full.parquet", columns=["extra_info"]).column(0)
    info = {r["question"].strip(): r for r in split.to_pylist()}
    cases = {}
    with (root / "val_gen/eval-sft-test/0.jsonl").open(encoding="utf-8") as f:
        for r in map(json.loads, f):
            q = question_of(r["input"])
            paths = routes[q]
            label = int(paths["label"])
            if q in cases or label != float(r["is_ambiguous"]) or int(paths["sft"]) != float(r["says_ambiguous"]):
                raise ValueError(f"Invalid alignment: {q}")
            annotation = json.loads(r["gts"]) if isinstance(r["gts"], str) else r["gts"]
            gold = annotation["qaPairs"][0]["question"] if label else []
            aliases = gold_answers(annotation, json.loads(info[q]["nq_answer"]))
            route = "clarify" if int(paths["sft"]) else "answer"
            response = re.search(fr"<{route}>(.*?)</{route}>", r["output"].split("</think>")[-1], re.S)
            old = response.group(1).strip() if response else ""
            if route == "answer" and float(r["r_detect"]) != 1:
                old = ""
            cases[q] = dict(label=label, gold=gold, aliases=aliases, old=old,
                            sft=int(paths["sft"]), classifier=int(paths["qwen"]), cautious=int(paths["qwen_cautious"]))
    if len(cases) != 1038 or set(cases) != set(routes) or set(cases) != set(info):
        raise ValueError("Test split mismatch")
    return cases


def load_outputs():
    outputs = {}
    with (RESULTS / "responses.jsonl").open(encoding="utf-8") as f:
        for r in map(json.loads, f):
            key = (r["question"], r["route"])
            if key in outputs:
                raise ValueError("Duplicate response")
            outputs[key] = r["text"]
    return outputs


def review_sample(cases, outputs):
    # Sample questions, not individual outputs, so every policy is judged on the same cases.
    eligible = sorted(q for q, c in cases.items() if c["label"] and (c["sft"] or c["classifier"] or c["cautious"]))
    chosen = random.Random(20261212).sample(eligible, 100)
    review = {}
    for q in chosen:
        c = cases[q]
        texts = {outputs[q, "clarify"]}
        if c["sft"]:
            texts.add(c["old"])
        for text in texts:
            key = hashlib.sha256((q + "\n" + text).encode()).hexdigest()[:12]
            review[key] = dict(question=q, gold=c["gold"], text=text)
    return dict(sorted(review.items()))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def interval(diff):
    rng = np.random.default_rng(42)
    return np.quantile(rng.choice(diff, (5000, len(diff))).mean(axis=1), [0.025, 0.975])


def evaluate(cases, outputs, review):
    with (RESULTS / "review.csv").open(encoding="utf-8") as f:
        ratings = {r["id"]: int(r["useful"]) for r in csv.DictReader(f)}
    if set(review) != set(ratings) or set(ratings.values()) - {0, 1}:
        raise ValueError("Review IDs or labels differ from the sample")
    rated = {(v["question"], v["text"]): ratings[k] for k, v in review.items()}
    sample = {q for q, _ in rated}
    rows, details, solved = [], [], {}
    for policy in ("archive", "sft", "classifier", "cautious"):
        results = []
        for q, c in cases.items():
            clarify = c["sft" if policy == "archive" else policy]
            text = c["old"] if policy == "archive" else outputs[q, "clarify" if clarify else "answer"]
            clear_answer = not c["label"] and not clarify
            correct = clear_answer and answer_correct(text, c["aliases"])
            exact = clear_answer and any(norm(text) == norm(a) for a in c["aliases"])
            useful = rated[q, text] if clarify and q in sample else 0
            results.append(dict(question=q, policy=policy, label=c["label"], clarify=clarify,
                                text=text, correct=int(correct), exact=int(exact),
                                reviewed=int(q in sample and clarify), useful=useful if q in sample else ""))
        details.extend(results)
        amb = [r for r in results if r["label"]]
        clear = [r for r in results if not r["label"]]
        tp = sum(r["clarify"] for r in amb)
        fp = sum(r["clarify"] for r in clear)
        direct = np.array([r["correct"] for r in clear])
        solved[policy] = direct
        reviewed = sum(r["reviewed"] for r in amb)
        useful = sum(r["useful"] for r in amb if r["reviewed"])
        low, high = interval(direct - solved["archive"])
        rows.append(dict(policy=policy, tp=tp, fp=fp, recall=tp / len(amb), fpr=fp / len(clear),
                         balanced_accuracy=(1 + tp / len(amb) - fp / len(clear)) / 2,
                         clear_correct=direct.sum(), clear_solved=direct.mean(),
                         clear_exact=sum(r["exact"] for r in clear) / len(clear),
                         direct_precision=direct.sum() / (len(clear) - fp),
                         delta_vs_archive=(direct - solved["archive"]).mean(), low=low, high=high,
                         reviewed=reviewed, useful=useful, useful_rate=useful / reviewed,
                         complete_questions=sum(r["clarify"] and r["text"].endswith("?") for r in amb)))
    for r in rows:
        diff = solved[r["policy"]] - solved["sft"]
        low, high = interval(diff)
        r.update(delta_vs_matched_sft=diff.mean(), matched_low=low, matched_high=high,
                 recovered_vs_matched_sft=int((diff > 0).sum()),
                 lost_vs_matched_sft=int((diff < 0).sum()))
        print(r["policy"], r["clear_correct"], "/", len(diff), "clear solved,",
              r["useful"], "/", r["reviewed"], "useful clarifications")
    write_csv(RESULTS / "metrics.csv", rows)
    write_csv(RESULTS / "decisions.csv", details)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--prepare-review", action="store_true")
    args = parser.parse_args()
    cases = read_data(args.root)
    outputs = load_outputs()
    review = review_sample(cases, outputs)
    if args.prepare_review:
        with (RESULTS / "sample.jsonl").open("w", encoding="utf-8") as f:
            for key, item in review.items():
                print(json.dumps(dict(id=key, **item), ensure_ascii=False), file=f)
        print(len(review), "outputs for 100 questions")
    else:
        evaluate(cases, outputs, review)


if __name__ == "__main__":
    main()
