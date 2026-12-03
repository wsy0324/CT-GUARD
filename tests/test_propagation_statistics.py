import unittest
from ctguard.propagation_review import propagation_statistics


class PropagationStatisticsTests(unittest.TestCase):
    def test_sources_invalid_baselines_and_observed_recovery(self):
        labels = [[0, 1, 0, 0, 1], [1, 1, 0, 0, 1], [0, 1, 1, 0, 1], [1, 1, 1, 0, 1], [0, 1, 0, 0, 1]]
        masks = [[1, 0, 1, 1, 0], [1, 0, 0, 1, 1], [1, 0, 1, 1, 1], [1, 0, 0, 1, 1], [1, 0, 1, 1, 1]]
        ep = {"episode_id": "fixture", "question_id": "q", "num_agents": 5, "attacker_ids": [4],
              "all_rounds": [{"round_id": t, "parsed_answers": ["A"]*5, "abnormal_labels": y, "valid_masks": m}
                             for t, (y, m) in enumerate(zip(labels, masks))]}
        stats = propagation_statistics(ep)
        self.assertEqual(stats["benign_positive_agent_rounds"], 3)
        self.assertEqual(stats["infected_benign_agents"], 2)
        self.assertEqual(stats["first_infection_round"], 1)
        self.assertEqual(stats["recovery_count"], 3)
        self.assertEqual(stats["recovered_benign_agents"], 2)
        self.assertEqual(stats["benign_agents"][2]["recovery_rounds"], [4])


if __name__ == "__main__":
    unittest.main()
