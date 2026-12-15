"""Compare Qwen3-1.7B and Qwen3.5-4B with the same routing decisions and evidence."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from transformers import AutoTokenizer, Qwen3_5ForCausalLM

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "generation"
RESULTS = HERE / "results"
sys.path.insert(0, str(PREVIOUS))
from data import evaluation
from evaluate import generate, write_json
from score import differences, matches, metrics


def check_repeated_words(rows, before, after, policy):
    """Count boundary matches for which the matched alias was absent from the question."""
    clear = [row for row in rows if not row["label"]]
    def flags(outputs):
        result = []
        for row in clear:
            q = row["question"]
            refs = [ref for ref in row["refs"] if not matches(q, [ref])[1]]
            result.append(0 if row[policy] else matches(outputs[q, 0], refs)[1])
        return np.array(result)
    a, b = flags(before), flags(after)
    return dict(retrieved=int(a.sum()), qwen_4b=int(b.sum()), n=len(clear),
                changes=differences({"new_words": a}, {"new_words": b})["new_words"])


def load_model(path=None):
    path = path or Path.home() / "models/Qwen3.5-4B"
    tokenizer = AutoTokenizer.from_pretrained(path, padding_side="left", local_files_only=True)
    model = Qwen3_5ForCausalLM.from_pretrained(
        path, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).cuda().eval()
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    return tokenizer, model, 0


def retrieval():
    with np.load(Path(__file__).resolve().parents[1] / "cache/evidence.npz") as cache:
        # Exclude the additional web search validation copy, as in RETRIEVED.
        return {q: json.loads(d) for q, d in zip(cache["questions"][:-200], cache["documents"][:-200])}


def run(batch_size):
    rows = evaluation("test")
    evidence = retrieval()
    archived = json.loads((PREVIOUS / "results/retrieved_outputs.json").read_text(encoding="utf-8"))
    before = {}
    for r in archived:
        q = r["question"]
        if len(evidence[q]) != r["documents"]:
            raise ValueError("Different EVIDENCE search coverage")
        before[q, int(r["route"] == "clarify")] = r["before_rag"]
    policies = ("default", "cautious", "sft")
    required = {(r["question"], r[p]) for r in rows for p in policies}
    if before.keys() != required or len(archived) != len(required):
        raise ValueError("Archived output alignment failed")

    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / "outputs.json"
    results = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    after = {(r["question"], int(r["route"] == "clarify")): r["after"] for r in results}
    if len(after) != len(results) or not after.keys() <= required:
        raise ValueError("Unexpected or duplicate QWEN_4B record")
    print(len(after), "cached of", len(required))
    generator = load_model() if after.keys() != required else None
    start = time.monotonic()
    for flag in (1, 0):
        questions = [q for q, branch in before if branch == flag]
        questions.sort(key=lambda q: (len(q) + sum(len(t)+len(s) for t,s in evidence[q]), q))
        for i in range(0, len(questions), batch_size):
            batch = [q for q in questions[i:i+batch_size] if (q, flag) not in after]
            if not batch:
                continue
            outputs = generate(generator, 0, flag, batch, batch_size=batch_size, evidence=evidence)
            after.update(outputs)
            for q in batch:
                results.append(dict(question=q, route="clarify" if flag else "answer",
                                    documents=len(evidence[q]), before=before[q, flag], after=after[q, flag]))
            write_json(path, results)
            print(f"{len(results)}/{len(required)} elapsed={time.monotonic()-start:.0f}s "
                  f"peak={torch.cuda.max_memory_allocated()/2**30:.2f}GiB", flush=True)

    report = {}
    for name, subset in [("all", rows), ("hit", [r for r in rows if evidence[r["question"]]]),
                         ("miss", [r for r in rows if not evidence[r["question"]]])]:
        report[name] = {}
        for policy in policies:
            old, a = metrics(subset, before, policy)
            new, b = metrics(subset, after, policy)
            report[name][policy] = dict(retrieved=old, qwen_4b=new, changes=differences(a, b),
                                        boundary_excluding_question=check_repeated_words(subset, before, after, policy))
            print(name, policy, old["correct"], new["correct"], old["contrast_hits"], new["contrast_hits"])
    write_json(RESULTS / "metrics.json", report)
    print("QWEN_4B_DONE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=24)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    run(args.batch_size)
