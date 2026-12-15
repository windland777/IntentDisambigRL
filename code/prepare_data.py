"""Build verl datasets for IntentDisambigRL from the author's files (batch reward manager format).

Outputs (in --out_dir):
  train.parquet      RL prompts: the author's rl_rebalanced (4700) minus the 100 ambiguous questions held out for val
  val200.parquet     100 ambiguous (held out of rl_rebalanced) + 100 unambiguous (unused rl.jsonl questions) = balanced,
                     so in-training validation sees over-clarification as clearly as missed ambiguity
  test_full.parquet  data/test.jsonl (1038: 500 ambiguous / 538 unambiguous, balanced); extra_info.author_test marks the
                     588 questions of the author's eval set (eval/dataset/test_data.jsonl, 85% ambiguous)
  sft_train.parquet / sft_val.parquet   original dataset splits with preserved message fields (multi-turn messages + reasoning_content)

Every row: prompt = [system, user] (author's prompt, asserted identical across the author's RL/SFT/eval scripts),
reward_model.ground_truth = AmbigQA annotations (JSON string), extra_info = {id, question, type, nq_answer, ...}.
No question appears in more than one of SFT / train / val / test (asserted).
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
    ap.add_argument("--src", default=os.path.expanduser("~/projects/IntentDisambigRL"))
    ap.add_argument("--out_dir", default="data")
    ap.add_argument("--val_multi", type=int, default=100)
    ap.add_argument("--val_single", type=int, default=100)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    D = f"{args.src}/data"

    # the author's system prompt must be the same in RL data, SFT data and the eval script
    system = pd.read_parquet(f"{D}/rl_rebalanced_train.parquet").iloc[0]["prompt"][0]["content"]
    sft_sys = pd.read_parquet(f"{D}/sft_train.parquet")["messages"].iloc[0][0]["content"]
    ns = {}
    exec(open(f"{args.src}/eval/prompts.py", encoding="utf-8").read(), ns)
    assert system == sft_sys == ns["system_prompt"], "system prompts differ between RL / SFT / eval"

    rlb, rl, test = load(f"{D}/rl_rebalanced.jsonl"), load(f"{D}/rl.jsonl"), load(f"{D}/test.jsonl")
    author_test = {s["id"] for s in load(f"{args.src}/eval/dataset/test_data.jsonl")}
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
    tst = [row(s, system, "test", author_test=s["id"] in author_test) for s in test]

    ids = lambda rows: {r["extra_info"]["id"] for r in rows}
    assert not (ids(train) & ids(val)) and not (ids(train) & ids(tst)) and not (ids(val) & ids(tst))
    assert not ((ids(train) | ids(val) | ids(tst)) & {str(t) for t in traces})
    assert sum(r["extra_info"]["author_test"] for r in tst) == len(author_test)

    for name, rows in [("train", train), ("val200", val), ("test_full", tst)]:
        pd.DataFrame(rows).to_parquet(f"{args.out_dir}/{name}.parquet")
        c = pd.Series([r["extra_info"]["type"] for r in rows]).value_counts().to_dict()
        print(f"{name}: {len(rows)} {c}")
    for f in ["sft_train.parquet", "sft_val.parquet"]:
        shutil.copy(f"{D}/{f}", f"{args.out_dir}/{f}")
    print("SFT training / validation rows:", len(pd.read_parquet(f"{D}/sft_train.parquet")), len(pd.read_parquet(f"{D}/sft_val.parquet")))


if __name__ == "__main__":
    main()
