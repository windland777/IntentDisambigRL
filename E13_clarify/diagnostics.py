"""Count cross-question repetition and identical options without references."""
import json
import re
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"


def duplicate(text):
    halves = text.removeprefix("Do you mean ").removesuffix("?").split(" or ")
    if len(halves) != 2:
        return False
    a, b = [re.sub("[^a-z0-9]", "", part.lower()) for part in halves]
    return bool(a) and a == b


if __name__ == "__main__":
    rows = json.loads((RESULTS / "outputs.json").read_text(encoding="utf8"))
    report = {}
    for key in ("before", "after"):
        texts = [r[key] for r in rows]
        report[key] = dict(n=len(rows), unique=len(set(texts)), identical_sides=sum(map(duplicate, texts)))
    report["examples"] = [r for r in rows if duplicate(r["after"])]
    (RESULTS / "diagnostics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf8")
    print(report["before"], report["after"])
