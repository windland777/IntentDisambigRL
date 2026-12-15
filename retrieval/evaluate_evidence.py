"""Train on out-of-fold scores and assess paired changes relative to CLASSIFIER."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from evidence import evidence_features, fused_scores

HERE = Path(__file__).resolve().parent
CLASSIFIER = HERE.parent / "classifier"
sys.path.insert(0, str(CLASSIFIER))
from evaluate import load_splits, paired_interval, write_csv


def linear_model(c):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=1000))


def coefficients(model):
    scaler = model.named_steps["standardscaler"]
    classifier = model.named_steps["logisticregression"]
    weights = classifier.coef_[0] / scaler.scale_
    return weights, classifier.intercept_[0] - scaler.mean_ @ weights


def train(x, labels, titles, overlap, available):
    # CLASSIFIER and title scores used for fitting fusion must never come from in-sample predictions.
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    q_scores = cross_val_predict(linear_model(0.0001), x, labels, cv=folds, method="decision_function")
    title_model = linear_model(0.0001)
    y = labels[available]
    vectors = titles[available]
    t_scores = cross_val_predict(title_model, vectors, y, cv=folds, method="decision_function")
    stacked = np.column_stack([q_scores[available], t_scores, overlap[available]])
    fusion = linear_model(0.01).fit(stacked, y)
    weights, bias = coefficients(fusion)
    title_weights, title_bias = coefficients(title_model.fit(vectors, y))
    return dict(title_weights=title_weights, title_bias=title_bias, fusion_weights=weights,
                fusion_bias=bias)


def paired_auc_interval(y, before, after):
    """Paired stratified bootstrap using average ranks for ties."""
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    rng = np.random.default_rng(42)
    differences = []
    for _ in range(50):
        sample = np.column_stack([rng.choice(part, (100, len(part))) for part in (pos, neg)])
        change = rankdata(after[sample], axis=1) - rankdata(before[sample], axis=1)
        differences.extend(change[:, :len(pos)].mean(axis=1) / len(neg))
    return np.quantile(differences, [0.025, 0.975])


def cutoff(y, scores):
    clear = np.sort(scores[y == 0])[::-1]
    n = int(len(clear) * 0.2)
    if n and clear[n - 1] > clear[n]:
        return (clear[n - 1] + clear[n]) / 2
    return np.nextafter(clear[n], np.inf)


def calibration_sensitivity(val_y, val_scores, test_y, test_scores):
    """Resample validation negatives and test classes jointly, keeping the two models paired."""
    rng = np.random.default_rng(42)
    clear = val_scores[val_y == 0]
    n = int(len(clear) * 0.2)
    sampled = clear[rng.integers(len(clear), size=(5000, len(clear)))]
    ranked = np.sort(sampled, axis=1)[:, ::-1]
    limits = (ranked[:, n - 1] + ranked[:, n]) / 2
    tied = ranked[:, n - 1] == ranked[:, n]
    limits[tied] = np.nextafter(limits[tied], np.inf)
    rates = []
    for label in (1, 0):
        group = test_scores[test_y == label]
        indices = rng.integers(len(group), size=(len(limits), len(group)))
        rates.append((group[indices] >= limits[:, None, :]).mean(axis=1))
    recall, fpr = rates
    for name, values in [("recall", recall), ("fpr", fpr), ("balanced_accuracy", (1 + recall - fpr) / 2)]:
        low, high = np.quantile(values[:, 1] - values[:, 0], [0.025, 0.975])
        yield dict(metric=name, delta_low=low, delta_high=high)


def compare(split, y, baseline, scores, thresholds):
    auc = roc_auc_score(y, scores)
    auc_delta = auc - roc_auc_score(y, baseline)
    low, high = paired_auc_interval(y, baseline, scores)
    for mode, limits in [("default", (0.5, 0.5)), ("cautious", thresholds)]:
        old = (baseline >= limits[0]).astype(float)
        new = (scores >= limits[1]).astype(float)
        lower, upper = paired_interval(y, new, old)
        change = (new - old) * (2 * y - 1)
        gain = (change[y == 1].mean() + change[y == 0].mean()) / 2
        for name, paths, boundary, area in [
            ("CLASSIFIER", old, limits[0], auc - auc_delta), ("EVIDENCE", new, limits[1], auc)
        ]:
            recall = paths[y == 1].mean()
            fpr = paths[y == 0].mean()
            row = dict(split=split, n=len(y), mode=mode, model=name, threshold=boundary,
                       auc=area, recall=recall, fpr=fpr, balanced_accuracy=(1 + recall - fpr) / 2,
                       tp=int(paths[y == 1].sum()), fp=int(paths[y == 0].sum()),
                       delta_auc="", auc_low="", auc_high="", delta_ba="", ba_low="", ba_high="")
            if name == "EVIDENCE":
                row.update(delta_auc=auc_delta, auc_low=low, auc_high=high,
                           delta_ba=gain, ba_low=lower, ba_high=upper)
            yield row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--cache", type=Path, default=Path(__file__).resolve().parents[1] / "cache")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    (train_q, train_y), (val, val_y), (test, test_y) = load_splits(args.root)
    questions = train_q + val + test
    with np.load(args.cache / "qwen_features.npz") as cache:
        if cache["questions"].tolist() != questions:
            raise ValueError("CLASSIFIER cache does not match questions")
        x = cache["features"]
    with np.load(args.cache / "evidence.npz") as cache:
        if cache["questions"].tolist() != questions + val:
            raise ValueError("Retrieval cache does not match questions")
        titles = cache["features"]
        documents = [json.loads(s) for s in cache["documents"]]
    available = np.array([bool(d) for d in documents])
    overlap = np.array([evidence_features(q, docs)
                        for q, docs in zip(questions + val, documents) if docs])
    dense = np.zeros((len(documents), overlap.shape[1]))
    dense[available] = overlap
    n, m = len(train_q), len(val)
    head = train(x[:n], train_y, titles[:n], dense[:n], available[:n])
    with np.load(CLASSIFIER / "results/probe.npz") as probe:
        question_logits = x @ probe["weights"] + probe["bias"]
        head.update(question_weights=probe["weights"], question_bias=probe["bias"])
        old_cutoff = float(probe["cutoff"])
    logits = np.concatenate([question_logits, question_logits[n:n+m]])
    baseline = 1 / (1 + np.exp(-logits))
    scores = baseline.copy()
    scores[available] = fused_scores(logits[available], titles[available], dense[available], head)
    validation = slice(n, n+m)
    new_cutoff = cutoff(val_y, scores[validation])
    np.testing.assert_allclose(cutoff(val_y, baseline[validation]), old_cutoff, atol=1e-6)
    thresholds = (old_cutoff, new_cutoff)
    print("Validation thresholds", thresholds)
    summary, predictions = [], []
    for split, qs, y, section in [
        ("val200", val, val_y, validation),
        ("test_full", test, test_y, slice(n+m, len(questions))),
        ("web200", val, val_y, slice(len(questions), None)),
    ]:
        old, new, found = baseline[section], scores[section], available[section]
        summary.extend(compare(split, y, old, new, thresholds))
        if split == "test_full":
            summary.extend(compare("test_hits", y[found], old[found], new[found], thresholds))
        for q, target, docs, a, b in zip(qs, y, documents[section], old, new):
            predictions.append(dict(split=split, question=q, label=target, n_hits=len(docs),
                                    classifier=a, evidence=b, classifier_cautious=int(a >= old_cutoff),
                                    evidence_cautious=int(b >= new_cutoff)))
    args.out.mkdir(exist_ok=True, parents=True)
    np.savez(args.out / "fusion.npz", **head, cutoff=new_cutoff)
    write_csv(args.out / "metrics.csv", summary)
    write_csv(args.out / "predictions.csv", predictions)
    paired = np.column_stack([baseline, scores])
    sensitivity = calibration_sensitivity(val_y, paired[validation], test_y, paired[n+m:len(questions)])
    write_csv(args.out / "threshold_sensitivity.csv", list(sensitivity))
    for row in summary:
        print(row["split"], row["mode"], row["model"], *[f"{row[key]:.4f}" for key in
              ("auc", "recall", "fpr", "balanced_accuracy")])


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
