"""Select a reranker on val only. Keep oracle diagnostics separate from usable rankings."""
from collections import Counter
import hashlib
import json
import time
import torch
import numpy as np
from candidates import RESULTS, ROOT, read, requests, retrieval, write_json
from rankers import NAMES, picks, score_batch
from common import evaluation
from diagnostics import duplicate
from evaluate_clarification import evaluate_texts
from score import differences, metrics


def get_scores(cands, docs, split):
    scores = {q:{} for q in cands}
    digest = hashlib.sha256(json.dumps(cands).encode()).hexdigest()
    for key in NAMES[:-1]:
        path = RESULTS / f"{split}_{key}.json"
        if not path.is_file():
            start = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            data = score_batch(cands, docs, [key])
            write_json(path, dict(sha256=digest, seconds=time.monotonic()-start,
                                  peak_gib=torch.cuda.max_memory_allocated()/2**30,
                                  scores={q:item[key] for q,item in data.items()}))
        result = read(path)
        if result["sha256"] != digest or result["scores"].keys()!=cands.keys():
            raise ValueError("Stale scores")
        print(split,key,round(result["seconds"],1),flush=True)
        for q,values in result["scores"].items():
            assert len(values)==4 and np.isfinite(values).all()
            scores[q][key] = values
    return scores


def rank(split, docs):
    cands = read(RESULTS / f"{split}_candidates.json")
    base = requests(split)
    assert set(base)==set(cands) and all(len(ts)==4 and all(ts) and ts[0]==base[q] for q,ts in cands.items())
    scores = get_scores(cands,docs,split)
    systems = {f"p{i}":{q:ts[i] for q,ts in cands.items()} for i in range(4)}
    systems.update({key:{} for key in NAMES})
    indices = {}
    for q,ts in cands.items():
        choice, n = picks(ts,scores[q])
        indices[q] = dict(valid_unique=n, choice=choice)
        for key,i in choice.items():
            systems[key][q]=ts[i]
    write_json(RESULTS / f"{split}_picks.json",indices)
    return systems, indices


def evaluate(rows,systems):
    result, flags = {}, {}
    for key,out in systems.items():
        result[key], flags[key] = evaluate_texts(rows,out)
        result[key]["identical_sides"] = sum(duplicate(out[r["question"]]) for r in rows)
        result[key]["changed"] = sum(out[r["question"]]!=systems["p0"][r["question"]] for r in rows)
    # A different gold-informed pick per metric. Never use this as a policy.
    result["oracle"] = {k:int(np.maximum.reduce([flags[f"p{i}"][k] for i in range(4)]).sum())
                        for k in ("lexical","two_sided")}
    return result,flags


def main():
    docs = retrieval()
    val,_ = rank("val",docs)
    rows = [r for r in evaluation("val200") if r["label"]]
    stats,_ = evaluate(rows,val)
    # CLARIFICATION validation metric, then prefer fewer identical options and incomplete questions.
    def key(name):
        r = stats[name]
        return (r["score"],-r["identical_sides"],-r["incomplete"])
    best = max(NAMES,key=key)
    single = max(("p0","p1","p2","p3"),key=key)
    beats = stats[best]["score"] > stats["p0"]["score"] and stats[best]["identical_sides"] <= stats["p0"]["identical_sides"]
    selection = dict(validation=stats, candidate=best, best_single=single, beats_base=beats)
    write_json(RESULTS / "selection.json",selection)
    print("val",best,single,beats,{k:r["two_sided"] for k,r in stats.items()},flush=True)

    systems,indices = rank("test",docs)
    out = systems[best]
    write_json(RESULTS/"outputs.json",[dict(question=q,before=systems["p0"][q],after=t,
                                            selected=indices[q]["choice"][best],valid_unique=indices[q]["valid_unique"])
                                       for q,t in out.items()])
    test = evaluation("test")
    tp = [r for r in test if r["label"] and r["default"]]
    archive = read(ROOT / "qa/results/outputs.json")
    old = {(r["question"], int(r["route"]=="clarify")):r["after"] for r in archive}
    combined = {**old,**{(q,1):t for q,t in out.items()}}
    routing = metrics(test, combined, "default")[0]
    assert {q for q in out}=={r["question"] for r in test if r["default"]}
    assert all(routing[k]==metrics(test,old,"default")[0][k] for k in ("tp","fp","correct","exact","boundary"))
    report = dict(routing=routing,selected=best,valid_unique=dict(Counter(r["valid_unique"] for r in indices.values())),
                  chosen_prompt=dict(Counter(r["choice"][best] for r in indices.values())), diagnostics={})
    for name,t in systems.items():
        report["diagnostics"][name] = dict(total=len(t),unique=len(set(t.values())),
                     incomplete=sum(not x.endswith("?") for x in t.values()),identical_sides=sum(map(duplicate,t.values())))
    for name,sub in [("all",tp),("hit",[r for r in tp if docs[r["question"]]]),
                     ("miss",[r for r in tp if not docs[r["question"]]])]:
        data, flags = evaluate(sub,systems)
        data["vs_qwen_4b"] = differences(flags["p0"],flags[best])
        data["vs_best_single"] = differences(flags[single],flags[best])
        report[name] = data
    write_json(RESULTS/"metrics.json",report)
    print("test", report["all"][best])
    print("RERANKED_DONE")


if __name__ == "__main__":
    main()
