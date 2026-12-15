"""Class-balanced RL training set (50% ambiguous / 50% unambiguous) for the over-clarification experiment.

Why: train.parquet is 85% ambiguous (the author's rl_rebalanced). Under GRPO the per-question reward scale cancels
(advantages are std-normalised per group), so class imbalance cannot be fixed by re-weighting the reward -- only the
sampling mix sets how often the policy is pushed toward "ambiguous" vs "clear".
Singles: the 705 of train.parquet + unused singles of rl.jsonl (not val/test) + sft.jsonl singles never used as SFT traces.
Multis: an equal-size random subset of train.parquet's ambiguous questions.
Output: data/train_bal.parquet (same row format as train.parquet)
"""
import json, os, random
import pandas as pd

os.chdir(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.expanduser("~/projects/IntentDisambigRL/data")
load = lambda p: [json.loads(l) for l in open(p, encoding="utf-8")]
typ = lambda s: (s["annotations"]["type"][0] if isinstance(s["annotations"]["type"], list) else s["annotations"]["type"])

train = pd.read_parquet("data/train.parquet")
val = pd.read_parquet("data/val200.parquet"); test = pd.read_parquet("data/test_full.parquet")
system = train.iloc[0]["prompt"][0]["content"]
used = {e["id"] for df in (train, val, test) for e in df["extra_info"]}
traces = {str(s["id"]) for s in load(f"{SRC}/sft_traces_filtered.jsonl")}
qs_used = {e["question"].strip().lower() for df in (train, val, test) for e in df["extra_info"]}


def row(s):
    return {"data_source": "intent_disambig",
            "prompt": [{"role": "system", "content": system}, {"role": "user", "content": s["question"]}],
            "reward_model": {"style": "model", "ground_truth": json.dumps(s["annotations"], ensure_ascii=False)},
            "extra_info": {"id": str(s["id"]), "question": s["question"], "type": typ(s), "split": "train_bal",
                           "nq_answer": json.dumps(s.get("nq_answer", []), ensure_ascii=False)}}


extra = []
for name in ["rl.jsonl", "sft.jsonl"]:
    for s in load(f"{SRC}/{name}"):
        if typ(s) != "singleAnswer" or str(s["id"]) in used or str(s["id"]) in traces:
            continue
        if s["question"].strip().lower() in qs_used:      # also guard against the same question under another id
            continue
        qs_used.add(s["question"].strip().lower()); extra.append(row(s))
singles = [r for _, r in train.iterrows() if r["extra_info"]["type"] == "singleAnswer"]
singles = [dict(r) for r in singles] + extra
multis = [dict(r) for _, r in train.iterrows() if r["extra_info"]["type"] == "multipleQAs"]
rng = random.Random(0)
multis = rng.sample(multis, len(singles))
rows = singles + multis
rng.shuffle(rows)
ids = [r["extra_info"]["id"] for r in rows]
assert len(set(ids)) == len(ids)
assert not (set(ids) & ({e["id"] for e in val["extra_info"]} | {e["id"] for e in test["extra_info"]} | traces))
out = pd.DataFrame(rows)
out.to_parquet("data/train_bal.parquet")
print("train_bal:", len(out), out["extra_info"].map(lambda e: e["type"]).value_counts().to_dict(),
      "| singles from train", len(singles) - len(extra), "+ extra", len(extra))
first = out["extra_info"].iloc[:1600].map(lambda e: e["type"]).value_counts().to_dict()
print("first 1600 rows (before verl's own shuffle):", first)
