"""Optional controls for the batch reward.

IDA_THINK=require rejects incomplete reasoning blocks.
IDA_B_ANSWER=judge checks answer correctness on unambiguous questions.
"""
import concurrent.futures
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import disambig_reward as D  # noqa: E402

JUDGE_ANSWER_PROMPT = """You are grading a short answer to a factual question.

Question: {question}
Gold answer(s) (any one is acceptable): {golds}
Response: "{answer}"

Is the response correct, i.e. does it give an answer that matches one of the gold answers in meaning (aliases, abbreviations and extra correct detail are fine)? A response that hedges between several different answers, refuses, or does not answer is NOT correct.

Respond with ONLY: Yes or No"""


def gold_answers(ann, nq):
    out = []
    for a in ann.get("answer", []) or []:
        out += a if isinstance(a, list) else [a]
    out += list(nq or [])
    seen, res = set(), []
    for g in out:
        g = str(g).strip()
        if g and g.lower() not in seen:
            seen.add(g.lower()); res.append(g)
    return res


def judge_answer(question, answer, golds):
    if not answer.strip() or not golds:
        return 0.0
    resp = D.request_judge(JUDGE_ANSWER_PROMPT.format(question=question, golds=" | ".join(golds), answer=answer.strip()))
    return 1.0 if resp.strip().lower().startswith("yes") else 0.0


def score_one_v2(solution_str, ann, question, nq):
    r = D.score_one(solution_str, ann, question)
    r["b_answer_judge"] = -1.0
    if os.getenv("IDA_THINK") == "require" and "</think>" not in solution_str:
        r.update(score=0.0, r_format=0.0)
        return r
    if os.getenv("IDA_B_ANSWER") == "judge" and D.gt_type(ann) == "singleAnswer" and r["r_detect"] == 1.0:
        clean = D.clean_response(solution_str)
        m = re.search(r"<answer>(.*?)</answer>", clean, re.DOTALL)
        ok = judge_answer(question, m.group(1) if m else "", gold_answers(ann, nq))
        r["b_answer_judge"] = ok
        r["r_utility"] = ok
        r["score"] = D.combine(r["r_format"], r["r_detect"], r["r_interpret"], ok)
    return r


def compute_score_batch(data_sources, solution_strs, ground_truths, extra_infos, **kwargs):
    t0, u0 = time.time(), dict(D.USAGE)

    def one(i):
        ann = ground_truths[i]
        ann = json.loads(ann) if isinstance(ann, str) else dict(ann)
        e = extra_infos[i] or {}
        nq = e.get("nq_answer", "[]")
        nq = json.loads(nq) if isinstance(nq, str) else list(nq or [])
        try:
            return score_one_v2(solution_strs[i], ann, e.get("question", ""), nq)
        except Exception as ex:
            print(f"[disambig-v2] scoring error: {type(ex).__name__}: {ex}", flush=True)
            return {"score": 0.0, "judge_fail": 1.0}

    with concurrent.futures.ThreadPoolExecutor(max_workers=int(kwargs.get("judge_workers", 64))) as ex:
        out = list(ex.map(one, range(len(solution_strs))))
    keys = sorted({k for d in out for k in d})
    out = [{k: d.get(k, 0.0) for k in keys} for d in out]
    d = {k: D.USAGE[k] - u0[k] for k in D.USAGE}
    print(f"[reward-v2 B_ANSWER={os.getenv('IDA_B_ANSWER', 'off')} THINK={os.getenv('IDA_THINK', 'off')}] scored "
          f"{len(out)} in {time.time() - t0:.1f}s | judge calls {d['calls']} cache {d['cache_hits']} fails {d['fails']} "
          f"| prompt tok {d['prompt']} | total so far {D.USAGE}", flush=True)
    return out
