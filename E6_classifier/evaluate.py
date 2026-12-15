"""Question-only baselines and paired comparison with archived IntentDisambigRL runs."""
import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


LABELS = {"multipleQAs": 1, "singleAnswer": 0}


def load_splits(root):
    ids, texts = set(), set()
    splits = []
    for split in ("train_bal", "val200", "test_full"):
        path = root / "data" / f"{split}.parquet"
        rows = pq.read_table(path, columns=["extra_info"]).column(0).to_pylist()
        questions = [r["question"].strip() for r in rows]
        for row, question in zip(rows, questions):
            key = re.sub(r"[\W_]", "", question.casefold())
            if not key or key in texts or row["id"] in ids:
                raise ValueError(f"Empty or overlapping data in {split}: {row['id']}")
            texts.add(key)
            ids.add(row["id"])
        splits.append((questions, np.array([LABELS[r["type"]] for r in rows])))
    return splits


def archived_paths(root, run, questions, labels):
    # Match the final user turn, not the first occurrence of the word 'assistant'.
    by_question = {}
    path, = (root / "val_gen" / run).glob("*.jsonl")
    with path.open(encoding="utf-8") as dump:
        for line in dump:
            item = json.loads(line)
            turn = item["input"].rsplit("\nuser\n", 1)[-1]
            question = re.sub(r"\s*assistant\s*$", "", turn).strip()
            if question in by_question:
                raise ValueError(f"Duplicate question in {path}")
            by_question[question] = (float(item["is_ambiguous"]), float(item["says_ambiguous"]))
    if set(by_question) != set(questions):
        raise ValueError(f"Question mismatch in {path}")
    truth, paths = np.array([by_question[q] for q in questions]).T
    if not np.array_equal(truth, labels) or not np.isin(paths, [0, 1]).all():
        raise ValueError(f"Invalid reference labels or paths in {path}")
    return paths


def fit(features, penalties, inputs, labels):
    model = make_pipeline(features, LogisticRegression(max_iter=1000))
    search = GridSearchCV(
        model, {"logisticregression__C": penalties}, scoring="roc_auc",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42), error_score="raise",
    )
    search.fit(inputs, labels)
    print(f"Training CV AUC {search.best_score_:.4f}, {search.best_params_}")
    return search.best_estimator_


def paired_interval(labels, prediction, reference):
    """Stratified paired bootstrap of the balanced accuracy difference."""
    rng = np.random.default_rng(42)
    delta = np.zeros(5000)
    for label in (0, 1):
        mask = labels == label
        gain = (prediction[mask] - reference[mask]) * (2 * label - 1)
        delta += rng.choice(gain, (len(delta), len(gain))).mean(axis=1) / 2
    return np.quantile(delta, [0.025, 0.975])


def metrics(split, name, labels, paths, reference, scores=None, orig50=None):
    recall = paths[labels == 1].mean()
    fpr = paths[labels == 0].mean()
    balanced = (recall + 1 - fpr) / 2
    if reference is None:
        return dict(split=split, model=name, n=len(labels), auc=roc_auc_score(labels, scores),
                    recall=recall, fpr=fpr, balanced_accuracy=balanced)
    diff = (paths - reference) * (2 * labels - 1)
    gain = (diff[labels == 1].mean() + diff[labels == 0].mean()) / 2
    low, high = paired_interval(labels, paths, reference)
    row = dict(split=split, model=name, n=len(labels),
               auc=roc_auc_score(labels, scores) if scores is not None else "",
               recall=recall, fpr=fpr, balanced_accuracy=balanced,
               delta_vs_sft=gain, ci_low=low, ci_high=high,
               delta_vs_orig50="", orig50_ci_low="", orig50_ci_high="")
    if orig50 is not None:
        baseline = (orig50[labels == 1].mean() + 1 - orig50[labels == 0].mean()) / 2
        row["delta_vs_orig50"] = balanced - baseline
        row["orig50_ci_low"], row["orig50_ci_high"] = paired_interval(labels, paths, orig50)
    return row


def write_csv(path, records):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--cache", type=Path, default=Path(__file__).resolve().parents[1] / "cache/qwen_features.npz")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--standalone", action="store_true",
                        help="Fit and score the classifiers without archived generation logs")
    args = parser.parse_args()
    splits = load_splits(args.root)
    (train, y_train), (val, y_val), (test, y_test) = splits
    with np.load(args.cache) as cache:
        if cache["questions"].tolist() != train + val + test:
            raise ValueError("Question order changed. Regenerate features.py cache.")
        x_train, x_val, x_test = np.split(cache["features"], [len(train), len(train) + len(val)])

    text_features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3)),
    ])
    lexical = fit(text_features, [0.1, 1, 10], train, y_train)
    probe = fit(StandardScaler(), [0.0001, 0.001, 0.01, 0.1], x_train, y_train)

    # Fold standardization into the linear weights for standalone CPU inference.
    scaler = probe.named_steps["standardscaler"]
    classifier = probe.named_steps["logisticregression"]
    weights = classifier.coef_[0] / scaler.scale_
    bias = classifier.intercept_[0] - scaler.mean_ @ weights
    val_scores = probe.predict_proba(x_val)[:, 1]
    # At most 20% false clarifications on clear validation examples, including ties.
    clear = np.sort(val_scores[y_val == 0])[::-1]
    allowed = int(len(clear) * 0.20)
    cutoff = np.nextafter(clear[allowed], np.inf)
    if allowed and clear[allowed - 1] > clear[allowed]:
        cutoff = (clear[allowed - 1] + clear[allowed]) / 2
    print(f"Conservative validation threshold: {cutoff:.6f}")

    summary = []
    predictions = []
    for split, questions, labels, vectors in [
        ("val200", val, y_val, x_val), ("test", test, y_test, x_test)
    ]:
        if args.standalone:
            sft = None
            orig50 = None
        else:
            sft = archived_paths(args.root, f"eval-sft-{split}", questions, labels)
            summary.append(metrics(split, "SFT", labels, sft, sft))
            orig50 = None
            if split == "test":
                np.testing.assert_array_equal(sft, archived_paths(args.root, "eval-sft-test-retest", questions, labels))
                for run in ("orig50", "orig100"):
                    first = archived_paths(args.root, f"eval-{run}-test", questions, labels)
                    second = archived_paths(args.root, f"eval-{run}-test-retest", questions, labels)
                    paths = (first + second) / 2
                    summary.append(metrics(split, run, labels, paths, sft))
                    if run == "orig50":
                        orig50 = paths

        text_scores = lexical.predict_proba(questions)[:, 1]
        scores = probe.predict_proba(vectors)[:, 1]
        exported = 1 / (1 + np.exp(-(vectors @ weights + bias)))
        np.testing.assert_allclose(exported, scores, atol=1e-6)
        for name, values, threshold in [
            ("tfidf", text_scores, 0.5), ("qwen", scores, 0.5), ("qwen_cautious", scores, cutoff)
        ]:
            paths = (values >= threshold).astype(float)
            summary.append(metrics(split, name, labels, paths, sft, values, orig50))
        if sft is None:
            continue
        for q, y, ref, text_score, score in zip(questions, labels, sft, text_scores, scores):
            predictions.append(dict(split=split, question=q, label=y, sft=int(ref),
                                    tfidf_score=text_score, qwen_score=score,
                                    qwen=int(score >= 0.5), qwen_cautious=int(score >= cutoff)))

    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / "probe.npz", weights=weights, bias=bias, cutoff=cutoff)
    write_csv(args.out / "metrics.csv", summary)
    if predictions:
        write_csv(args.out / "predictions.csv", predictions)
    print("split model AUC recall FPR balanced_accuracy")
    for row in summary:
        auc = row["auc"]
        print(row["split"], row["model"], f"{auc:.4f}" if auc != "" else "-",
              f"{row['recall']:.4f} {row['fpr']:.4f} {row['balanced_accuracy']:.4f}")


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
