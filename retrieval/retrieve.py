"""Replay cached searches, strip markup and encode titles on the CPU."""
import argparse
import html
import json
from pathlib import Path
import re
import sqlite3
import sys

import numpy as np
import pyarrow.parquet as pq
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "classifier"))
from features import encode


def clean(text):
    return " ".join(html.unescape(re.sub("<[^>]+>", " ", text)).split())


def normalize(query):
    return " ".join(query.casefold().split()).rstrip("?").strip()


def wiki_results(source):
    results = {}
    for name in ("sft", "rl", "test", "rl_rebalanced"):
        with (source / f"{name}.jsonl").open(encoding="utf-8") as stream:
            for row in map(json.loads, stream):
                history = row["used_queries"]
                for query, hits in zip(history["query"], history["results"], strict=True):
                    if normalize(query) != normalize(row["question"]):
                        continue
                    docs = [(clean(t), clean(s)) for t, s in zip(hits["title"], hits["snippet"], strict=True)]
                    key = (str(row["id"]), normalize(row["question"]))
                    results.setdefault(key, docs[:5])
                    break
    return results


def web_results(connection, question):
    key = "5\x00" + " ".join(question.lower().split())
    row = connection.execute("SELECT result FROM search WHERE key=?", (key,)).fetchone()
    if not row:
        return []
    matches = re.findall(r"Title: (.*?)\nURL: .*?\nText: (.*?)\n</snippet>", row[0], re.S)
    return [(clean(t).removesuffix(" - Wikipedia"), clean(s)) for t, s in matches[:5]]


def main():
    parser = argparse.ArgumentParser()
    home = Path.home()
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1] / "raw/data")
    parser.add_argument("--splits", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    parser.add_argument("--web", type=Path, default=Path(__file__).resolve().parents[1] / "cache/search.sqlite")
    parser.add_argument("--model", type=Path, default=home / "models/Qwen3-0.6B")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "cache/evidence.npz")
    args = parser.parse_args()
    hits = wiki_results(args.source)
    records = []
    for split in ("train_bal", "val200", "test_full", "web200"):
        name = "val200" if split == "web200" else split
        table = pq.read_table(args.splits / f"{name}.parquet", columns=["extra_info"])
        rows = table.column(0).to_pylist()
        questions = [e["question"].strip() for e in rows]
        if split == "web200":
            db = sqlite3.connect(f"file:{args.web}?mode=ro", uri=True)
            try:
                docs = [web_results(db, q) for q in questions]
            finally:
                db.close()
        else:
            docs = [hits.get((e["id"], normalize(q)), []) for e, q in zip(rows, questions)]
        print(split, sum(bool(d) for d in docs), "/", len(rows), flush=True)
        records.extend(zip(questions, docs))

    questions, documents = zip(*records)
    title_strings = [" | ".join(t for t, _ in docs) for docs in documents]
    present = np.array([bool(d) for d in documents])
    torch.set_num_threads(6)
    vectors = encode(args.model, [t for t in title_strings if t])
    features = np.zeros((len(records), vectors.shape[1]), dtype=np.float32)
    features[present] = vectors
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix(".tmp.npz")
    np.savez_compressed(temp, questions=questions, features=features,
                        documents=[json.dumps(d, ensure_ascii=False) for d in documents])
    temp.replace(args.out)


if __name__ == "__main__":
    main()
