"""Shared question encoder and calibrated logistic decision rule."""
from contextlib import redirect_stdout
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def score_questions(questions, cautious=False, probe=None, encoder=None):
    import numpy as np
    from .features import encode

    if probe is None:
        probe = ROOT / "outputs/probe/probe.npz"
        if not probe.exists():
            probe = ROOT / "classifier/results/probe.npz"
    if not Path(probe).is_file():
        raise FileNotFoundError("Train the classifier first or supply --probe PATH.")
    encoder = encoder or Path.home() / "models/Qwen3-0.6B"
    with np.load(probe, allow_pickle=False) as head:
        threshold = float(head["cutoff"]) if cautious else 0.5
        with redirect_stdout(sys.stderr):
            vectors = encode(encoder, questions)
        scores = 1 / (1 + np.exp(-(vectors @ head["weights"] + head["bias"])))
    return scores, threshold
