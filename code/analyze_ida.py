"""Yardstick for IntentDisambigRL dumps (val_gen/<run>/<step>.jsonl or rollouts), independent of the training reward
where possible.

  detection   ambiguous questions: recall = says ambiguous (Path A);  unambiguous: FPR = says ambiguous (over-clarifies)
              balanced accuracy = (recall + (1 - FPR)) / 2   (class imbalance can inflate the F1 of an always-ambiguous policy)
  Path A      on ambiguous questions answered with Path A: judge coverage of gold interpretations, clarify judge,
              #interpretations vs #gold, clarify length, assess probability sum
  Path B      on unambiguous questions answered with Path B: answer correct? (normalized containment of any gold /
              NQ answer) -- the reward never checks this
  other       reward (score), format, thinking closed, response chars, think chars
Usage: python analyze_ida.py <dump.jsonl> [...]   (env SPLIT=subset588|balanced with data/test_full.parquet)
"""
import json
import os
import re
import statistics as st
import sys
import unicodedata

import pandas as pd

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def norm(s):
    s = unicodedata.normalize("NFKC", str(s)).lower()
    s = re.sub(r"\b(the|a|an)\b", " ", s)
    s = re.sub(r"[^\w]+", " ", s)
    return " ".join(s.split())


def question_of(inp):
    # dumped input = rendered chat "...user\n<question>\nassistant\n"; the user question is the last user turn.
    # (do NOT split on the first "assistant": questions can contain the word, e.g. "Personal assistant ...")
    seg = inp.split("user\n")[-1]
    return re.sub(r"\s*assistant\s*$", "", seg).strip()


def gold_answers(ann, nq):
    out = list(nq or [])
    for a in ann.get("answer", []) or []:
        out += a if isinstance(a, list) else [a]
    for qp in ann.get("qaPairs", []) or []:
        for a in qp.get("answer", []) or []:
            out += a if isinstance(a, list) else [a]
    return [g for g in out if norm(g)]


def answer_correct(text, golds):
    p = norm(text)
    return bool(p) and any(norm(g) in p for g in golds)


def mean(xs):
    xs = [x for x in xs if x is not None]
    return st.mean(xs) if xs else float("nan")


def analyze(rows, nq_by_q=None):
    amb = [r for r in rows if float(r["is_ambiguous"]) == 1]
    una = [r for r in rows if float(r["is_ambiguous"]) == 0]
    rec = mean([float(r["says_ambiguous"]) for r in amb])
    fpr = mean([float(r["says_ambiguous"]) for r in una])
    A = [r for r in amb if float(r["says_ambiguous"]) == 1]
    B = [r for r in una if float(r["says_ambiguous"]) == 0 and float(r["r_detect"]) == 1]
    corr = []
    for r in B:
        ann = json.loads(r["gts"]) if isinstance(r["gts"], str) else r["gts"]
        m = re.search(r"<answer>(.*?)</answer>", r["output"].split("</think>")[-1], re.DOTALL)
        nq = (nq_by_q or {}).get(question_of(r["input"]), [])
        corr.append(answer_correct(m.group(1) if m else "", gold_answers(ann, nq)))
    think = [len(r["output"].split("</think>")[0]) if "</think>" in r["output"] else len(r["output"]) for r in rows]
    return {
        "n": len(rows), "n_amb": len(amb), "n_una": len(una), "score": mean([float(r["score"]) for r in rows]),
        "score_amb": mean([float(r["score"]) for r in amb]), "score_una": mean([float(r["score"]) for r in una]),
        "recall_amb": rec, "fpr_una": fpr, "bal_acc": (rec + 1 - fpr) / 2 if una and amb else float("nan"),
        "format": mean([float(r["r_format"]) for r in rows]), "think_closed": mean([float(r["think_closed"]) for r in rows]),
        "A_coverage": mean([float(r["coverage"]) for r in A if float(r["coverage"]) >= 0]),
        "A_clarify_judge": mean([float(r["clarify_judge"]) for r in A if float(r["clarify_judge"]) >= 0]),
        "A_n_interp": mean([float(r["n_interp"]) for r in A]), "A_n_gold": mean([float(r["n_gold"]) for r in A]),
        "A_clarify_words": mean([float(r["clarify_words"]) for r in A]),
        "A_prob_sum_ok": mean([abs(float(r["prob_sum"]) - 1) < 0.05 for r in A]),
        "B_answer_correct": mean(corr), "B_n": len(B),
        "chars": mean([len(r["output"]) for r in rows]), "think_chars": mean(think),
        "judge_fail": mean([float(r.get("judge_fail", 0)) for r in rows]),
    }


def main():
    nq_by_q, subset = {}, set()
    if os.path.exists("data/test_full.parquet"):
        for p in ["data/test_full.parquet", "data/val200.parquet", "data/train.parquet"]:
            for e in pd.read_parquet(p)["extra_info"]:
                nq_by_q[e["question"].strip()] = json.loads(e["nq_answer"])
                if e.get("subset_test"):
                    subset.add(e["question"].strip())
    for path in sys.argv[1:]:
        rows = [json.loads(l) for l in open(path, encoding="utf-8")]
        splits = {"all": rows}
        if any(question_of(r["input"]) in subset for r in rows):
            splits["subset588"] = [r for r in rows if question_of(r["input"]) in subset]
        for name, R in splits.items():
            a = analyze(R, nq_by_q)
            print(f"{path} [{name}] " + " ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in a.items()))


if __name__ == "__main__":
    main()
