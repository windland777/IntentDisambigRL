from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
RUN = Path(__file__).resolve().parents[1] / "cache/e13_clarify"
sys.path.insert(0, str(HERE.parent / "E12_backbone"))
from compare import load_model, retrieval, generate, write_json, evaluation
from data import prompt, task_rows, normalize
from score import norm, STOP

import re
from itertools import combinations

SKIP = STOP | set("year years episode season number named called referring asking first second question version".split())


def terms(s):
    return {x for x in norm(s).split() if x not in SKIP and x.isalpha() and len(x) > 1}


def options(text):
    if not text.startswith("Do you mean ") or not text.endswith("?") or text.count("?") != 1:
        return None
    halves = re.split(r"\s+or\s+", text[12:-1], flags=re.I)
    if len(halves) != 2 or len(text.split()) > 32 or any(not terms(h) for h in halves):
        return None
    return halves


def reward(q, text, refs):
    """A conservative lexical proxy. Each side needs a distinct reference-specific clue."""
    halves = options(text)
    if not halves:
        return 0
    a, b = (terms(h) - terms(q) for h in halves)
    if not (a - b and b - a):
        return 0
    for l, r in combinations([terms(ref) for ref in refs], 2):
        left, right = l - r, r - l
        if ((a-b) & left and (b-a) & right) or ((a-b) & right and (b-a) & left):
            return 1
    return 0
