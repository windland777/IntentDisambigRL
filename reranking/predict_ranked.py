"""CLASSIFIER routing, unchanged QWEN_4B direct answers and optional four-way clarification selection."""
import argparse
import json
import sys
import torch

from candidates import ROOT, RESULTS, load_model, read, sample
from rankers import NAMES, score_batch, picks
from common import generate
sys.path.insert(0, str(ROOT))
from qa.predict import route_questions


def respond(questions, method="default", cautious=False, no_evidence=False, show=False):
    rows, docs = route_questions(questions, cautious, {} if no_evidence else None)
    if method in ("default", "best-of-4"):
        selection = read(RESULTS/"selection.json")
        method = selection["candidate"] if method=="best-of-4" or selection["beats_base"] else "p0"
    generator = load_model()
    answers = list(dict.fromkeys(x["question"] for x in rows if x["route"]=="answer"))
    clarifications = list(dict.fromkeys(x["question"] for x in rows if x["route"]=="clarify"))
    direct = generate(generator,0,0,answers,batch_size=24,evidence=docs) if answers else {}
    candidates = {}
    if clarifications:
        if method.startswith("p"):
            single = int(method[1])
            jobs = [(q,single) for q in clarifications]
        else:
            jobs = [(q,k) for q in clarifications for k in range(4)]
        for i in range(0,len(jobs),24):
            batch = jobs[i:i+24]
            for (q,k),text in zip(batch,sample(generator,batch,docs),strict=True):
                candidates.setdefault(q,[]).append(text)
    del generator
    torch.cuda.empty_cache()
    rerank = not method.startswith("p")
    scores = {}
    if rerank and candidates:
        keys = NAMES[:-1] if method=="ensemble" else (method,)
        scores = score_batch(candidates, docs, keys)
    for r in rows:
        q = r["question"]
        if r["route"]=="answer":
            r.update(response=direct[q,0],method="qwen_4b_answer")
            continue
        texts = candidates[q]
        if rerank:
            choice,valid_count = picks(texts,scores[q])
            index = choice[method]
            r.update(valid_unique=valid_count, fallback=not valid_count, selected=index)
        else:
            index = 0
        r.update(method=method,response=texts[index])
        if show:
            r.update(candidates=texts,scores=scores.get(q,{}))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("questions", nargs="+")
    parser.add_argument("--method",choices=("default","best-of-4","p0","p1","p2","p3",*NAMES),default="default")
    parser.add_argument("--cautious",action="store_true")
    parser.add_argument("--no-evidence",action="store_true")
    parser.add_argument("--show",action="store_true")
    args = parser.parse_args()
    questions = [q.strip() for q in args.questions]
    if not all(questions):
        parser.error("Empty question")
    torch.set_num_threads(4)
    for row in respond(questions,args.method,args.cautious,args.no_evidence,args.show):
        print(json.dumps(row,ensure_ascii=False))
