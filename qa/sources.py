"""Read local evidence without sending questions to a search provider."""
import json
from pathlib import Path
import sqlite3

ROOT = Path(__file__).resolve().parents[1]


def lookup(questions, source=None):
    if source is None:
        source = ROOT / "cache/evidence.npz"
        if not source.exists():
            source = ROOT / "cache/search.sqlite"
        if not source.exists():
            return {}
    source = Path(source).expanduser().resolve(strict=True)
    if source.suffix == ".sqlite":
        from retrieval.retrieve import web_results
        connection = sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)
        try:
            return {q: web_results(connection, q) for q in questions}
        finally:
            connection.close()
    if source.suffix == ".npz":
        import numpy as np
        requested = set(questions)
        found = {}
        with np.load(source, allow_pickle=False) as cache:
            for q, docs in zip(cache["questions"], cache["documents"], strict=True):
                # Keep the main split when a validation question occurs again.
                if q in requested and q not in found:
                    found[str(q)] = json.loads(str(docs))[:5]
        return found
    if source.suffix != ".json":
        raise ValueError("Expected a .json, .sqlite or .npz evidence source")
    data = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("The evidence file must map each question to title/snippet pairs")
    result = {}
    for q in questions:
        pairs = data.get(q, [])
        if not isinstance(pairs, list) or any(
            not isinstance(pair, list) or len(pair) != 2 or not all(isinstance(x, str) for x in pair)
            for pair in pairs
        ):
            raise ValueError(f"Invalid evidence for {q!r}")
        result[q] = pairs[:5]
    return result
