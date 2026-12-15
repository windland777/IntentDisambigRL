"""DeepSeek detection votes for label cleaning: K samples per question with the policy's own system prompt,
but only the first MAX_TOKENS tokens are generated -- the path decision is the first thing written
(`<detect>` + "NO_AMBIGUITY" = Path B, an ambiguity anchor = Path A), so a truncated sample has exactly the same
decision distribution as the prefix of a full sample. Checked on the full-length val200 probe
(ceiling/val200_deepseek-flash_nothink_t0.7.jsonl): the prefix rule agrees with the full parse on 789/789 parseable outputs.

Cache: votes/<model>_t<temp>.jsonl, one line per (id, k); re-runs only fill missing samples. Ids are global across splits.
Cost: ~CNY 0.6 per 1000 calls (the ~950-token prompt dominates, even with 24 output tokens). DeepSeek's balance updates
with a delay, so the script estimates cost from token usage and stops at --budget.
Usage: python vote_ida.py data/train_bal.parquet --type singleAnswer --max-questions 600 --budget 2.0 [--k 4] [--threads 16]
"""
import argparse, collections, json, os, re, threading, concurrent.futures as cf
import pandas as pd
import disambig_reward as D

ap = argparse.ArgumentParser()
ap.add_argument("splits", nargs="+"); ap.add_argument("--k", type=int, default=4)
ap.add_argument("--temp", type=float, default=0.7); ap.add_argument("--max-tokens", type=int, default=24)
ap.add_argument("--threads", type=int, default=16)
ap.add_argument("--type", choices=["multipleQAs", "singleAnswer"], help="only vote questions of this label")
ap.add_argument("--max-questions", type=int, help="vote at most this many incomplete questions (partial ones first)")
ap.add_argument("--budget", type=float, required=True,
                help="hard cost cap in CNY, estimated from token usage (no new calls once reached)")
args = ap.parse_args()
# DeepSeek prices (CNY per 1M tokens), fitted to the 2026-11-16 bill: 13.0M cache-hit + 3.1M miss + 0.41M output = 10.0
PRICE_HIT, PRICE_MISS, PRICE_OUT = 0.2, 2.0, 3.0
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
model = os.getenv("JUDGE_MODEL", "deepseek-flash")
os.makedirs("votes", exist_ok=True)
path = f"votes/{model}_t{args.temp}.jsonl"
done = {}
if os.path.exists(path):
    for l in open(path):
        r = json.loads(l); done[(r["id"], r["k"])] = r
D._init(); lock = threading.Lock()
usage = collections.Counter()


def prefix_path(text):
    t = text.split("</think>")[-1].lstrip()
    m = re.search(r"<detect>\s*(.*)", t, re.S)
    if not m:
        return "?"
    body = m.group(1).lstrip()
    return "B" if body.startswith("NO_AMBIGUITY") else "A" if len(body) >= 12 else "?"


def cost():
    return ((usage["cache_hit"]) * PRICE_HIT + (usage["prompt"] - usage["cache_hit"]) * PRICE_MISS
            + usage["completion"] * PRICE_OUT) / 1e6


def run(row, k):
    with lock:
        if cost() >= args.budget:
            usage["skipped_budget"] += 1
            return None
    err = None
    for _ in range(4):
        try:
            r = D._client.chat.completions.create(
                model=model, messages=[dict(m) for m in row["prompt"]], temperature=args.temp,
                max_tokens=args.max_tokens, extra_body={"thinking": {"type": "disabled"}})
            text = r.choices[0].message.content or ""
            u = r.usage
            with lock:
                usage["calls"] += 1; usage["prompt"] += u.prompt_tokens; usage["completion"] += u.completion_tokens
                usage["cache_hit"] += getattr(u, "prompt_cache_hit_tokens", 0) or 0
            ei = row["extra_info"]
            out = {"id": ei["id"], "k": k, "type": ei["type"], "path": prefix_path(text), "prefix": text}
            with lock, open(path, "a") as f:
                f.write(json.dumps(out, ensure_ascii=False) + "\n")
            return out
        except Exception as e:
            err = e
            if "402" in str(e) or "Insufficient Balance" in str(e):
                break
    with lock:
        usage["fails"] += 1
    print("fail:", type(err).__name__, str(err)[:160])


rows = {}
for s in args.splits:
    for _, row in pd.read_parquet(s).iterrows():
        if args.type is None or row["extra_info"]["type"] == args.type:
            rows.setdefault(row["extra_info"]["id"], row)
have = {i: sum((i, k) in done for k in range(args.k)) for i in rows}
todo = sorted([i for i in rows if have[i] < args.k], key=lambda i: -have[i])   # partially voted questions first
if args.max_questions is not None:
    todo = todo[:args.max_questions]
jobs = [(rows[i], k) for i in todo for k in range(args.k) if (i, k) not in done]
print(f"{len(rows)} questions x {args.k} from {args.splits} (type={args.type}); {len(todo)} incomplete selected, "
      f"{len(jobs)} samples to run, est. cost CNY {len(jobs) * 0.6 / 1000:.2f} (cap {args.budget})")
with cf.ThreadPoolExecutor(args.threads) as ex:
    for o in ex.map(lambda j: run(*j), jobs):
        if o:
            done[(o["id"], o["k"])] = o
print("usage:", dict(usage), f"| estimated cost CNY {cost():.3f}")

for s in args.splits:
    ids = {row["extra_info"]["id"]: row["extra_info"]["type"] for _, row in pd.read_parquet(s).iterrows()}
    pa = {}
    for i, t in ids.items():
        p = [done[(i, k)]["path"] for k in range(args.k) if (i, k) in done]
        pa[i] = (t, sum(x == "A" for x in p) / max(len(p), 1), sum(x == "?" for x in p))
    pos = [v[1] for v in pa.values() if v[0] == "multipleQAs"]; neg = [v[1] for v in pa.values() if v[0] == "singleAnswer"]
    auc = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / max(len(pos) * len(neg), 1)
    rec, fpr = sum(pos) / max(len(pos), 1), sum(neg) / max(len(neg), 1)
    keep_a = sum(p >= 0.75 for p in pos); keep_b = sum(q <= 0.25 for q in neg)
    print(f"{s}: n_multi={len(pos)} n_single={len(neg)} AUC={auc:.3f} recall={rec:.3f} fpr={fpr:.3f} "
          f"bal_acc={(rec + 1 - fpr) / 2:.3f} unparsed={sum(v[2] for v in pa.values())} | "
          f"agree (>=3/4 with the label): multi {keep_a} ({keep_a / max(len(pos), 1):.0%}), "
          f"single {keep_b} ({keep_b / max(len(neg), 1):.0%})")
