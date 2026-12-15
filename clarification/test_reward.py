import unittest
from common import reward


class TestContrast(unittest.TestCase):
    def test_options(self):
        q = "When was it released?"
        refs = ["When was the film released?", "When was the novel released?"]
        for text in ["Do you mean the film or the novel?", "Do you mean the novel or the film?"]:
            self.assertEqual(reward(q, text, refs), 1)
        for text in ["Do you mean the film or the film?", "Do you mean the film and the novel or something else?",
                     "Do you mean the film or the novel", "Do you mean 2017 or 2016?", ""]:
            self.assertEqual(reward(q, text, refs), 0)

    def test_question_terms(self):
        self.assertEqual(reward("When did the film and novel come out?", "Do you mean the film or novel?",
                                ["When did the film come out?", "When did the novel come out?"]), 0)


if __name__ == "__main__":
    unittest.main()
