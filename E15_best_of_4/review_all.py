"""Review every candidate in the fixed 50-question panel before revealing rankings."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT/"E15_best_of_4/results"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def main():
    with (ROOT/"E14_dpo/results/review_sample.jsonl").open(encoding="utf8") as f:
        gold = {x["question"]:x["gold"] for x in map(json.loads,f)}
    assert len(gold)==50
    cache = read(RESULTS/"test_candidates.json")
    known = {}
    marks = RESULTS/"panel.csv"
    for path in [*(ROOT/name/"results/review.csv" for name in
                  ("E12_backbone","E13_clarify","E14_dpo")),marks]:
        if path.exists():
            with path.open(encoding="utf8") as f:
                for r in csv.DictReader(f):
                    if r["useful"] in ("1","0"):
                        if r["id"] in known and known[r["id"]]!=r["useful"]:
                            raise ValueError("Conflicting marks")
                        known[r["id"]] = r["useful"]
    items, ids = {}, {}
    for q,refs in gold.items():
        if not all(cache[q]):
            continue
        ids[q] = []
        for text in cache[q]:
            uid = hashlib.sha256((q+"\n"+text).encode()).hexdigest()[:12]
            items[uid] = dict(id=uid,question=q,gold=refs,text=text)
            ids[q].append(uid)
    with (RESULTS/"panel.jsonl").open("w",encoding="utf8") as f:
        for uid in sorted(items):
            print(json.dumps(items[uid],ensure_ascii=False),file=f)
    with marks.open("w",encoding="utf8",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id","useful"])
        writer.writerows((uid,known.get(uid,"")) for uid in sorted(items))
    pending = items.keys()-known.keys()
    print(len(ids),"questions",len(items),"unique pairs",len(pending),"awaiting review")
    if pending or len(ids)<50 or not (RESULTS/"test_picks.json").is_file():
        return
    choices = read(RESULTS/"test_picks.json")
    scores = {q:[int(known[uid]) for uid in keys] for q,keys in ids.items()}
    result = {f"p{i}":sum(s[i] for s in scores.values()) for i in range(4)}
    result["any"] = sum(max(s) for s in scores.values())
    result["all"] = sum(min(s) for s in scores.values())
    rules = read(RESULTS/"test_rules.json")["scores"]
    selected = read(RESULTS/"selection.json")["candidate"]
    cases = []
    for q, values in scores.items():
        kept = []
        for i,v in enumerate(rules[q]):
            if v > -10000:
                kept.append(i)
        idx = choices[q]["choice"][selected]
        if values[idx]:
            reason = "已选中有效反问"
        elif not any(values):
            reason = "四条均无效"
        elif not any(values[i] for i in kept):
            reason = "有效反问被过滤"
        else:
            reason = "评分未选中有效反问"
        cases.append(dict(question=q, outcome=reason, chosen=f"p{idx}",
                          useful=",".join(f"p{i}" for i,ok in enumerate(values) if ok),
                          passed_filter=",".join(f"p{i}" for i in kept),
                          **{f"p{i}":text for i,text in enumerate(cache[q])}))
    from collections import Counter
    result["failure_analysis"] = dict(Counter(r["outcome"] for r in cases))
    with (RESULTS/"cases.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(cases[0]))
        writer.writeheader()
        writer.writerows(sorted(cases,key=lambda r:(r["outcome"],r["question"])))
    for name in ("rules","judge","dpo","ensemble"):
        pairs = [(s[0],s[choices[q]["choice"][name]]) for q,s in scores.items()]
        result[name] = dict(n=sum(b for a,b in pairs),gained=sum(a<b for a,b in pairs),
                            lost=sum(a>b for a,b in pairs))
    print(result)
    (RESULTS/"panel_summary.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf8")


if __name__=="__main__":
    main()
