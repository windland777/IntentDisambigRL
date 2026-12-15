"""Label cleaning for the detection experiment (E4): keep only training questions whose AmbigQA label is confirmed by
DeepSeek's own reading of the question text (vote_ida.py: K=4 samples, same system prompt, temperature 0.7).

Rule (fixed before looking at the training-set votes):
  ambiguous (multipleQAs) kept  if >= 3/4 votes are Path A
  clear     (singleAnswer) kept if <= 1/4 votes are Path A
then balanced 50/50 (all kept clear questions + an equal random sample of kept ambiguous ones), because an imbalanced mix
drives GRPO to a constant policy (findings 2 of the README).

Pool = train.parquet (RL pool) + train_bal.parquet (adds 1747 unused clear questions), deduplicated by id.
Also writes data/vote_subsets.json: for val200 and test_full, which questions are
  agree    (>= 3/4 votes match the label)   -- where the label is recoverable from the text
  conflict (>= 3/4 votes contradict it)     -- where a text-based detector is expected to "fail" against the label
  unsure   (2/4)
Usage: python prepare_clean.py [--votes votes/deepseek-flash_t0.7.jsonl]
"""
import argparse, collections, json, os, random
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--votes", default="votes/deepseek-flash_t0.7.jsonl"); ap.add_argument("--k", type=int, default=4)
args = ap.parse_args()
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

votes = collections.defaultdict(dict)
for l in open(args.votes):
    r = json.loads(l)
    votes[r["id"]][r["k"]] = r["path"]


def n_a(i):
    v = votes.get(i, {})
    return sum(v.get(k) == "A" for k in range(args.k)) if all(k in v for k in range(args.k)) else None


def subset(df):
    out = {"agree": [], "conflict": [], "unsure": [], "missing": []}
    for e in df["extra_info"]:
        a = n_a(e["id"])
        if a is None:
            out["missing"].append(e["id"]); continue
        match = a if e["type"] == "multipleQAs" else args.k - a        # votes that agree with the label
        out["agree" if match >= 3 else "conflict" if match <= 1 else "unsure"].append(e["id"])
    return out


train = pd.read_parquet("data/train.parquet"); bal = pd.read_parquet("data/train_bal.parquet")
val = pd.read_parquet("data/val200.parquet"); test = pd.read_parquet("data/test_full.parquet")
pool = {}
for df in (train, bal):
    for _, r in df.iterrows():
        pool.setdefault(r["extra_info"]["id"], dict(r))
# Questions without all K votes are skipped. Only ambiguous ones were left unvoted (the vote order is the pool order,
# unrelated to the labels), because enough confirmed ambiguous questions were found well before the pool was exhausted.
missing = collections.Counter(pool[i]["extra_info"]["type"] for i in pool if n_a(i) is None)
assert not missing.get("singleAnswer"), "every clear question must be voted (the clear class limits the balanced size)"

kept = {"multipleQAs": [], "singleAnswer": []}
counts = collections.Counter()
for i, r in pool.items():
    t = r["extra_info"]["type"]; a = n_a(i)
    if a is None:
        continue
    counts[(t, a)] += 1
    if (t == "multipleQAs" and a >= 3) or (t == "singleAnswer" and a <= 1):
        kept[t].append(r)
rng = random.Random(0)
n = min(len(kept["multipleQAs"]), len(kept["singleAnswer"]))
rows = rng.sample(kept["multipleQAs"], n) + rng.sample(kept["singleAnswer"], n)
rng.shuffle(rows)
for r in rows:
    r["extra_info"] = {**r["extra_info"], "split": "train_clean"}
ids = [r["extra_info"]["id"] for r in rows]
assert len(set(ids)) == len(ids)
assert not set(ids) & ({e["id"] for e in val["extra_info"]} | {e["id"] for e in test["extra_info"]})
pd.DataFrame(rows).to_parquet("data/train_clean.parquet")

subsets = {"val200": subset(val), "test_full": subset(test)}
json.dump(subsets, open("data/vote_subsets.json", "w"), indent=1)

print("pool:", {t: sum(1 for r in pool.values() if r["extra_info"]["type"] == t) for t in kept},
      "| not voted (skipped):", dict(missing))
for t in kept:
    dist = {a: counts[(t, a)] for a in range(args.k + 1)}
    print(f"  {t}: votes-for-A distribution {dist} -> kept {len(kept[t])}")
print(f"train_clean.parquet: {len(rows)} = {n} ambiguous + {n} clear")
for name, s in subsets.items():
    print(name, {k: len(v) for k, v in s.items()})
