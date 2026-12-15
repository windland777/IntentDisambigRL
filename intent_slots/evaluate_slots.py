"""Validate the structural prompt against the same prompt without an axis."""
from collections import Counter
import argparse
from dimensions import RESULTS, ROOT, read, requests, retrieval, write_json
from common import evaluation
from evaluate_clarification import evaluate_texts
from diagnostics import duplicate
from score import differences, metrics


def systems_for(split):
    raw = read(RESULTS/f"{split}.json")["rows"]
    base = requests(split)
    assert set(raw) == set(base)
    reranked = read(ROOT/f"reranking/results/{split}_candidates.json")
    choices = read(ROOT/f"reranking/results/{split}_picks.json")
    reranked_method = read(ROOT/"reranking/results/selection.json")["candidate"]
    assert all(reranked[q][0] == base[q] for q in base)
    systems = dict(qwen_4b=base,
                   reranked={q:reranked[q][choices[q]["choice"][reranked_method]] for q in base},
                   control={q:x["control"] for q,x in raw.items()},
                   structured={q:x["structured"] for q,x in raw.items()},
                   gated={q:x["structured" if x["agree"] else "control"] for q,x in raw.items()})
    for out in systems.values():
        assert set(out)==set(base) and all(out.values())
    return raw,systems


def evaluate(rows, raw, systems):
    result,flags = {},{}
    for method,out in systems.items():
        result[method],flags[method] = evaluate_texts(rows,out)
        result[method]["identical_sides"] = sum(duplicate(out[r["question"]]) for r in rows)
    result["axes"] = dict(Counter(raw[r["question"]]["axis"] for r in rows))
    result["agree"] = sum(raw[r["question"]]["agree"] for r in rows)
    result["changed_by_axis"] = sum(raw[r["question"]]["control"]!=raw[r["question"]]["structured"] for r in rows)
    return result,flags


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--val-only",action="store_true")
    args = parser.parse_args()
    raw, systems = systems_for("val")
    valid = [r for r in evaluation("val200") if r["label"]]
    stats,_ = evaluate(valid,raw,systems)
    def key(name):
        r = stats[name]
        return (r["score"], -r["identical_sides"], -r["incomplete"])
    candidate = max(("structured","gated"), key=key)
    wins = (stats[candidate]["score"] > max(stats[k]["score"] for k in ("qwen_4b","reranked","control"))
            and stats[candidate]["identical_sides"] <= stats["qwen_4b"]["identical_sides"])
    cfg = dict(validation=stats,candidate=candidate,default=candidate if wins else "qwen_4b")
    print("validation",candidate,cfg["default"],{k:stats[k]["score"] for k in systems})
    write_json(RESULTS/"selection.json",cfg)
    if args.val_only:
        return
    raw, systems = systems_for("test")
    test = evaluation("test")
    assert set(raw)=={r["question"] for r in test if r["default"]}
    archive = read(ROOT / "qa/results/outputs.json")
    old = {(r["question"],int(r["route"]=="clarify")):r["after"] for r in archive}
    tp = [r for r in test if r["label"] and r["default"]]
    docs = retrieval()
    report = dict(candidate=candidate,default=cfg["default"],routing={},diagnostics={})
    for method,out in systems.items():
        full = {**old, **{(q,1):t for q,t in out.items()}}
        report["routing"][method] = metrics(test,full,"default")[0]
        report["diagnostics"][method] = dict(n=len(out),unique=len(set(out.values())),
            incomplete=sum(not t.endswith("?") for t in out.values()),identical_sides=sum(map(duplicate,out.values())))
    for field in ("correct","exact","boundary","tp","fp"):
        assert len({r[field] for r in report["routing"].values()})==1
    for name,rows in [("all",tp),("hit",[r for r in tp if docs[r["question"]]]),
                      ("miss",[r for r in tp if not docs[r["question"]]]),
                      ("consistent",[r for r in tp if raw[r["question"]]["agree"]]),
                      ("inconsistent",[r for r in tp if not raw[r["question"]]["agree"]])]:
        if not rows:
            continue
        stats,flags = evaluate(rows,raw,systems)
        for source in ("qwen_4b","reranked","control"):
            stats["vs_"+source] = differences(flags[source],flags[candidate])
        stats["raw_vs_control"] = differences(flags["control"],flags["structured"])
        report[name] = stats
    write_json(RESULTS/"metrics.json",report)
    write_json(RESULTS/"outputs.json",[dict(question=q,axis=x["axis"],agree=x["agree"],
               **{k:v[q] for k,v in systems.items()}) for q,x in raw.items()])
    print("INTENT_SLOTS_DONE", report["all"][candidate])


if __name__=="__main__":
    main()
