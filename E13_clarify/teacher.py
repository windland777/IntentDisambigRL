"""Create candidate targets from TRAIN annotations only, then filter with a two-sided reward."""
from common import RESULTS, load_model, task_rows, normalize, terms, reward, write_json, combinations
import json
import random
import re
import torch


def candidates():
    blocked = {normalize(q) for split in ("val200", "test_full") for q, _, _ in task_rows(split)}
    seen = set()
    rows = []
    for q, label, refs in task_rows("train"):
        key = normalize(q)
        if not label or key in seen or key in blocked:
            continue
        seen.add(key)
        pairs = []
        for l, r in combinations(refs[:10], 2):
            a, b = terms(l) - terms(q), terms(r) - terms(q)
            if not (a-b and b-a) or len(a | b) > 12:
                continue
            if set(re.findall(r"\d+", l+r)) - set(re.findall(r"\d+", q)):
                continue
            pairs.append((len(a ^ b), l, r))
        if pairs:
            _, l, r = max(pairs)
            rows.append(dict(question=q, refs=[l, r]))
    random.Random(42).shuffle(rows)
    print("eligible", len(rows))
    return rows[:768]


def request(tok, row):
    system = ("Write one short clarification question. Extract the two contrasting attributes of A and B. "
              "Offer these as two parallel options separated by 'or'. Use the distinctive words from each "
              "interpretation. Omit common details. Do not answer or invent facts. "
              "Example: Do you mean the film or the original novel?")
    content = "Question: {}\nA: {}\nB: {}".format(row["question"], *row["refs"])
    return tok.apply_chat_template([dict(role="system", content=system), dict(role="user", content=content)],
                                  tokenize=False, add_generation_prompt=True, enable_thinking=False) + "Do you mean"


@torch.inference_mode()
def main():
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / "teacher.json"
    rows = candidates()
    rows.sort(key=lambda row: len(str(row)))
    done = json.loads(path.read_text()) if path.exists() else []
    if [dict(question=x["question"], refs=x["refs"]) for x in done] != rows[:len(done)]:
        raise ValueError("Stale teacher output")
    if len(rows) == len(done):
        return
    tok, model, _ = load_model()
    for i in range(len(done), len(rows), 24):
        batch = rows[i:i+24]
        x = tok([request(tok, row) for row in batch], padding=True, add_special_tokens=False,
                return_tensors="pt").to("cuda")
        tokens = model.generate(**x, max_new_tokens=32, do_sample=False, temperature=None,
                                top_k=None, top_p=None, stop_strings=["?"], tokenizer=tok)
        for row, output in zip(batch, tok.batch_decode(tokens[:, x.input_ids.shape[1]:], skip_special_tokens=True)):
            t = ("Do you mean" + output).strip()
            matched = reward(row["question"], t, row["refs"])
            clean = not re.search(r"[0-9*<>]|\b(option|interpretation|something else|either)\b", t, re.I)
            done.append(dict(**row, text=t, accept=bool(matched and clean)))
        write_json(path, done)
        print(len(done), "accepted", sum(x["accept"] for x in done))


if __name__ == "__main__":
    main()
