"""Run the CLASSIFIER router once. Direct answers remain on QWEN_4B."""
import argparse
import json
import sys

import torch
from dimensions import ROOT, RESULTS, read, identify, followup, load_model
from common import generate
sys.path.insert(0,str(ROOT))
from qa.predict import route_questions


def respond(questions, method="default", cautious=False, no_evidence=False):
    if method=="default":
        method = read(RESULTS/"selection.json")["default"]
    rows,docs = route_questions(questions,cautious,{} if no_evidence else None)
    generator = load_model()
    groups = {key:list(dict.fromkeys(row["question"] for row in rows if row["route"]==key))
              for key in ("answer","clarify")}
    replies = {}
    for key,qs in groups.items():
        for i in range(0,len(qs),24):
            batch = qs[i:i+24]
            if key=="answer" or method=="qwen_4b":
                flag = int(key=="clarify")
                out = generate(generator,0,flag,batch,batch_size=24,evidence=docs)
                for q in batch:
                    replies[q] = dict(method="qwen_4b" if flag else "qwen_4b_answer",response=out[q,flag])
                continue
            axes = {}
            if method in ("structured","gated"):
                axes = dict(zip(batch,identify(generator,batch,docs),strict=True))
            guided = [q for q in batch if method=="structured" or (method=="gated" and axes[q]["agree"])]
            for subset,conditioning in [(guided,axes),([q for q in batch if q not in guided],None)]:
                if not subset:
                    continue
                outputs = followup(generator,subset,docs,conditioning)
                for q,t in zip(subset,outputs,strict=True):
                    replies[q]=dict(method=method,used_axis=conditioning is not None,
                                    response=t,**axes.get(q,{}))
    return [{**row,**replies[row["question"]]} for row in rows]


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("questions",nargs="+")
    parser.add_argument("--method",choices=("default","qwen_4b","structured","gated","control"),default="default")
    parser.add_argument("--cautious",action="store_true")
    parser.add_argument("--no-evidence",action="store_true")
    args = parser.parse_args()
    questions = [q.strip() for q in args.questions]
    if not all(questions):
        parser.error("Empty question")
    torch.set_num_threads(4)
    for r in respond(questions,args.method,args.cautious,args.no_evidence):
        print(json.dumps(r,ensure_ascii=False))
