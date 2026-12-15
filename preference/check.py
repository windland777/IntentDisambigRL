"""CPU-only data checks and held-pair diagnostics. No model inference."""
from collections import Counter
from pathlib import Path
import json
import math

RESULTS = Path(__file__).resolve().parent / "results"


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def check():
    pairs = load(RESULTS / "pairs.json")
    split = load(RESULTS / "split.json")
    kinds = {r["question"]: r["kind"] for r in pairs}
    assert len(pairs) == len(kinds)
    assert set(split["train"]).isdisjoint(split["held"])
    assert set(split["train"] + split["held"]) == set(kinds)
    assert Counter(kinds[q] for q in split["held"]) == {"repeat":10, "rollout":10}
    for root in (RESULTS, RESULTS/"lr8e-5"):
        if not root.exists():
            continue
        assert load(root/"split.json") == split
        cfg = load(root/"config.json")
        assert cfg["sha256"] == load(RESULTS/"config.json")["sha256"]
        summary = {}
        for epoch in (1,2):
            rows = load(root/f"held_{epoch}.json")
            assert len(rows) == len(split["held"]) and {x["question"] for x in rows} == set(split["held"])
            for x in rows:
                a,b = x["policy"]
                c,d = x["reference"]
                assert math.isclose(cfg["beta"]*((a-c)-(b-d)), x["margin"], abs_tol=1e-5)
            def wins(r, key):
                return r[key][0] > r[key][1]
            summary[epoch] = {}
            for name in ("rollout","repeat","all"):
                part = [x for x in rows if name == "all" or kinds[x["question"]] == name]
                summary[epoch][name] = dict(n=len(part), relative_gains=sum(x["margin"] > 0 for x in part),
                    mean_margin=sum(x["margin"] for x in part)/len(part),
                    reference_prefers_chosen=sum(wins(x,"reference") for x in part),
                    policy_prefers_chosen=sum(wins(x,"policy") for x in part),
                    flips=sum(wins(x,"reference")!=wins(x,"policy") for x in part))
            print(cfg["lr"], epoch, summary[epoch]["all"])
        (root/"held_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
        if (root/"metrics.json").exists():
            metrics = load(root/"metrics.json")
            assert metrics["routing"]["qwen_4b"] == load(RESULTS.parent.parent/"qa/results/metrics.json")["all"]["default"]["qwen_4b"]
            assert metrics["routing"]["clarification"] == load(RESULTS.parent.parent/"clarification/results/metrics.json")["candidate"]
            outputs = load(root/"outputs.json")
            assert len(outputs) == len({x["question"] for x in outputs}) == 483
            print("Changed vs QWEN_4B", sum(x["before"] != x["after"] for x in outputs))


if __name__ == "__main__":
    check()
