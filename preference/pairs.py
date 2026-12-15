"""Build same-question preferences from CLARIFICATION targets and QWEN_4B rollouts."""
from collections import Counter
import random
from preference_data import RESULTS, PREV, inputs, read, write_json
from common import reward, terms, options, normalize
from diagnostics import duplicate


def main():
    rows, docs = inputs()
    outputs = read(RESULTS / "base_train.json")
    gold = {x["question"]: x["refs"] for x in read(PREV / "results/teacher.json")}
    assert set(outputs) == set(docs)
    rng = random.Random(42)
    rng.shuffle(rows)
    candidates, synthetic = [], []
    for row in rows:
        q, pos = row["question"], row["text"]
        neg = outputs[q]
        assert reward(q, pos, gold[q]) and not duplicate(pos)
        # Absence of clues is only a screen. Review every real negative before accepting it.
        if (not (terms(neg) & (terms(pos) - terms(q))) and not reward(q, neg, gold[q])
                and neg.endswith("?") and len(neg.split()) <= len(pos.split()) + 9):
            candidates.append(dict(question=q, chosen=pos, rejected=neg, kind="rollout", refs=gold[q]))
        sides = [s.strip(", ") for s in options(pos)]
        if abs(len(sides[0].split()) - len(sides[1].split())) <= 3:
            side = rng.choice(sides)
            bad = f"Do you mean {side} or {side}?"
            if duplicate(bad) and not reward(q, bad, gold[q]):
                synthetic.append(dict(question=q, chosen=pos, rejected=bad, kind="repeat"))
    print("rollout candidates", len(candidates), "repeat candidates", len(synthetic))
    write_json(RESULTS / "candidates.json", candidates)
    review = RESULTS / "pair_review.json"
    if not review.exists():
        return
    decisions = read(review)
    accepted = []
    for r in candidates:
        if r["question"] in decisions:
            entry = decisions[r["question"]]
            if entry["chosen"] != r["chosen"] or entry["rejected"] != r["rejected"]:
                raise ValueError("Review no longer matches candidate")
            if entry["keep"]:
                accepted.append({k: v for k, v in r.items() if k != "refs"})
    if len(accepted) < 32 or not decisions.keys() <= {x["question"] for x in candidates}:
        raise ValueError("Missing or stale pair review")
    used = {normalize(q) for q in decisions}
    repeats = [x for x in synthetic if normalize(x["question"]) not in used][:len(accepted)]
    pairs = accepted + repeats
    assert len(pairs) == len({normalize(r["question"]) for r in pairs}) == 2 * len(accepted)
    write_json(RESULTS / "pairs.json", pairs)
    print(Counter(x["kind"] for x in pairs))


if __name__ == "__main__":
    main()
