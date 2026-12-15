"""Exercise both response paths with synthetic annotations and a local judge."""
import json
import os
import unittest
from unittest.mock import patch

import disambig_reward as reward
import disambig_reward_v2 as v2


class RewardCases(unittest.TestCase):
    clear = {"type": ["singleAnswer"]}
    multi = {"type": "multipleQAs", "qaPairs": [{"question": ["city", "team"]}]}
    answer = "<think></think><detect>NO_AMBIGUITY</detect><answer>Paris</answer>"
    ask = ('<detect>AMBIGUITY</detect><interpret>["city","team"]</interpret>'
           '<assess>[]</assess><clarify>Do you mean the city or the team?</clarify>')

    @patch.object(reward, "request_judge", return_value="Yes")
    def test_batch(self, judge):
        result = reward.compute_score_batch(["a", "b"], [self.answer, self.ask],
                                            [json.dumps(self.clear), self.multi], [{}, {}])
        self.assertEqual([x["score"] for x in result], [1, 1])
        self.assertEqual(judge.call_count, 3)
        self.assertEqual(result[0].keys(), result[1].keys())

    def test_wrong_route(self):
        self.assertEqual(reward.score_one(self.answer, self.multi, "")["score"], 0)
        self.assertEqual(reward.score_one(self.ask, self.clear, "")["score"], 0)

    @patch.dict(os.environ, {"IDA_THINK": "require"})
    def test_unclosed_reasoning(self):
        self.assertEqual(v2.score_one_v2(self.ask, {"type": "multipleQAs"}, "", [])["score"], 0)

    @patch.object(reward, "request_judge", return_value="")
    def test_judge_failure(self, judge):
        result = reward.score_one(self.ask, self.multi, "")
        self.assertEqual(result["judge_fail"], 1)
        self.assertEqual(result["coverage"], 0)


if __name__ == "__main__":
    unittest.main()
