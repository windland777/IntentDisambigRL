"""Hash-blinded review of unique texts with incremental scoring support."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
P = ROOT/"intent_slots/results"
PREV = ROOT/"reranking/results"
KEYS = ("qwen_4b","reranked","control","structured","gated")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def csv_rows(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    questions = read(P/"panels.json")
    known = {}
    for path in (PREV/"panel.csv",P/"review.csv"):
        if path.exists():
            for r in csv_rows(path):
                if r["useful"] in ("0","1"):
                    if r["id"] in known and known[r["id"]]!=r["useful"]:
                        raise ValueError("Conflicting ratings")
                    known[r["id"]] = r["useful"]
    old = {r["question"]:r for r in read(PREV/"outputs.json")}
    generated = read(P/"test.json")["rows"]
    prior = {r["question"]:bool(r["useful"]) for r in csv_rows(PREV/"cases.csv")}
    items, ids, texts = {}, {}, {}
    for q,info in questions.items():
        if q not in generated:
            continue
        x = generated[q]
        texts[q] = dict(qwen_4b=old[q]["before"], reranked=old[q]["after"],control=x["control"],
                        structured=x["structured"],gated=x["structured" if x["agree"] else "control"])
        ids[q] = {}
        for k,t in texts[q].items():
            uid = hashlib.sha256((q+"\n"+t).encode()).hexdigest()[:12]
            items[uid] = dict(id=uid,question=q,gold=info["gold"],text=t)
            ids[q][k] = uid
    with (P/"review.jsonl").open("w",encoding="utf8") as f:
        for uid in sorted(items):
            print(json.dumps(items[uid],ensure_ascii=False),file=f)
    with (P/"review.csv").open("w",encoding="utf8",newline="") as f:
        w=csv.writer(f)
        w.writerow(["id","useful"])
        w.writerows((uid,known.get(uid,"")) for uid in sorted(items))
    pending = items.keys()-known.keys()
    print(len(ids),"questions",len(items),"unique",len(pending),"pending")
    if pending or len(ids)!=100:
        return
    scores = {q:{k:int(known[uid]) for k,uid in by_method.items()} for q,by_method in ids.items()}
    summary = {}
    for panel in ("fixed","extra","miss27","both"):
        qs = [q for q,r in questions.items() if panel=="both" or r["panel"]==panel
              or (panel=="miss27" and q in prior and not prior[q])]
        summary[panel] = dict(n=len(qs),**{k:sum(scores[q][k] for q in qs) for k in KEYS})
        for k in ("control","qwen_4b","reranked"):
            pairs = [(scores[q][k],scores[q]["structured"]) for q in qs]
            summary[panel]["vs_"+k] = dict(gained=sum(a<b for a,b in pairs),lost=sum(a>b for a,b in pairs))
    assert summary["miss27"]["n"]==27 and summary["fixed"]["reranked"]==17 and summary["fixed"]["qwen_4b"]==11
    cases = []
    for q,info in questions.items():
        r = generated[q]
        cases.append(dict(panel=info["panel"],question=q,miss27=int(q in prior and not prior[q]),axis=r["axis"],
                          agree=r["agree"],**{k+"_useful":scores[q][k] for k in KEYS},
                          **texts[q],references=" | ".join(info["gold"])))
    with (P/"cases.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(cases[0]))
        w.writeheader()
        w.writerows(cases)
    (P/"review_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf8")
    print(summary)


if __name__=="__main__":
    main()
