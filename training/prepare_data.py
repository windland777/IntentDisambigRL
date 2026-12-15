"""Prepare AmbigQA prompts, SFT conversations and disjoint evaluation splits.

The validation split has 100 questions per class. test_full retains 1,038
questions and marks the 588-question evaluation subset in extra_info.
All splits must use the same system instruction.
"""
import argparse
import json
import os
import random
import shutil

import pandas as pd


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def typ(s):
    t = s["annotations"]["type"]
    return t[0] if isinstance(t, list) else t


def row(s, system, split, **extra):
    return {
        "data_source": "intent_disambig",
        "prompt": [{"role": "system", "content": system}, {"role": "user", "content": s["question"]}],
        "reward_model": {"style": "model", "ground_truth": json.dumps(s["annotations"], ensure_ascii=False)},
        "extra_info": {"id": str(s["id"]), "question": s["question"], "type": typ(s), "split": split,
                       "nq_answer": json.dumps(s.get("nq_answer", []), ensure_ascii=False), **extra},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.join(os.path.dirname(__file__), "..", "raw"))
    ap.add_argument("--out_dir", default=os.path.join(os.path.dirname(__file__), "..", "data"))
    ap.add_argument("--val_multi", type=int, default=100)
    ap.add_argument("--val_single", type=int, default=100)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    D = f"{args.src}/data"

    # Validate the shared instruction without executing any dataset code.
    system = pd.read_parquet(f"{D}/rl_rebalanced_train.parquet").iloc[0]["prompt"][0]["content"]
    sft_sys = pd.read_parquet(f"{D}/sft_train.parquet")["messages"].iloc[0][0]["content"]
    if system != sft_sys:
        raise ValueError("SFT and RL system instructions differ")

    rlb, rl, test = load(f"{D}/rl_rebalanced.jsonl"), load(f"{D}/rl.jsonl"), load(f"{D}/test.jsonl")
    subset_test = {s["id"] for s in load(f"{args.src}/eval/dataset/test_data.jsonl")}
    traces = {s["id"] for s in load(f"{D}/sft_traces_filtered.jsonl")}

    rng = random.Random(0)
    multi = [s for s in rlb if typ(s) == "multipleQAs"]
    val_m = rng.sample(multi, args.val_multi)
    val_m_ids = {s["id"] for s in val_m}
    used = {s["id"] for s in rlb} | {s["id"] for s in test} | traces
    free_single = [s for s in rl if s["id"] not in used and typ(s) == "singleAnswer"]
    val_s = rng.sample(free_single, args.val_single)

    train = [row(s, system, "train") for s in rlb if s["id"] not in val_m_ids]
    val = [row(s, system, "val") for s in val_m + val_s]
    rng.shuffle(val)
    tst = [row(s, system, "test", subset_test=s["id"] in subset_test) for s in test]

    ids = lambda rows: {r["extra_info"]["id"] for r in rows}
    assert not (ids(train) & ids(val)) and not (ids(train) & ids(tst)) and not (ids(val) & ids(tst))
    assert not ((ids(train) | ids(val) | ids(tst)) & {str(t) for t in traces})
    assert sum(r["extra_info"]["subset_test"] for r in tst) == len(subset_test)

    for name, rows in [("train", train), ("val200", val), ("test_full", tst)]:
        pd.DataFrame(rows).to_parquet(f"{args.out_dir}/{name}.parquet")
        c = pd.Series([r["extra_info"]["type"] for r in rows]).value_counts().to_dict()
        print(f"{name}: {len(rows)} {c}")
    for f in ["sft_train.parquet", "sft_val.parquet"]:
        shutil.copy(f"{D}/{f}", f"{args.out_dir}/{f}")
    print("SFT training / validation rows:", len(pd.read_parquet(f"{D}/sft_train.parquet")), len(pd.read_parquet(f"{D}/sft_val.parquet")))


if __name__ == "__main__":
    main()
