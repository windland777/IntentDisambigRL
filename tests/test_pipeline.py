"""Offline checks for the end-to-end routing contract."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from qa.predict import respond, route_questions
from qa.sources import lookup

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/evidence.json"


class PipelineTest(unittest.TestCase):
    def test_missing_query(self):
        self.assertEqual(lookup(["missing"], EXAMPLE), {"missing": []})

    def test_reject_bad_document(self):
        with TemporaryDirectory() as root:
            name = Path(root) / "bad.json"
            name.write_text(json.dumps({"q": ["no title"]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                lookup(["q"], name)

    @patch("qa.predict.score_questions", return_value=([0.5, 0.49], 0.5))
    def test_threshold_and_document_limit(self, score):
        rows, docs = route_questions(["a", "b"], evidence={"a": [["title", "snippet"]] * 6})
        self.assertEqual([r["route"] for r in rows], ["clarify", "answer"])
        self.assertEqual([len(docs[k]) for k in ["a", "b"]], [5, 0])

    @patch("qa.predict.score_questions", return_value=([0.7, 0.3, 0.7], 0.5))
    def test_route_batches_preserve_order(self, score):
        a, b = list(json.loads(EXAMPLE.read_text(encoding="utf-8")))
        calls = []

        def generate(model, epoch, branch, questions, batch_size, evidence):
            calls.append(branch)
            return {(q, branch): (q, len(evidence[q])) for q in questions}

        backend = SimpleNamespace(load_model=lambda path: object(), generate=generate)
        with patch.dict(sys.modules, {"qa.compare": backend}):
            rows = respond([a, b, a], evidence=EXAMPLE)
        self.assertEqual(calls, [0, 1])
        self.assertEqual([r["response"] for r in rows], [(a, 2), (b, 1), (a, 2)])

    @patch("qa.predict.score_questions", return_value=([0.54], 0.56))
    def test_cautious_cpu_route(self, score):
        rows = respond(["q"], cautious=True, route_only=True, evidence={})
        score.assert_called_once_with(["q"], True, None, None)
        self.assertEqual(rows[0]["route"], "answer")
        self.assertNotIn("response", rows[0])


if __name__ == "__main__":
    unittest.main()
