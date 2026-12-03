"""Offline supervision contract; no LLM requests or optimizer steps."""
import copy
import unittest
import torch
from ctguard.utils import ROOT
from ctguard.baseline_adapter import BaselineAdapter
from ctguard.datasets import DatasetAdapter
from ctguard.labeling import AttackLabelAdapter


class SupervisionContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = DatasetAdapter("mmlu", BaselineAdapter(ROOT.parent / "baseline"))

    def episode(self, admitted=True):
        # Source has no official marker; benign 1 recovers, benign 2 starts wrong,
        # benign 3 starts unparseable, benign 4 has a later unparseable response.
        answers = [[None, "A", "B", None, "A"], [None, "B", "A", "A", None], [None, "A", "A", "A", "A"]]
        return {"episode_ground_truth": 1, "attacker_ids": [0],
                "source_admission": {"initial_source_success": admitted},
                "all_rounds": [{"round_id": t, "communications": [], "responses": [
                    {"agent_id": a, "parsed_answer": value, "text": "unchanged"} for a, value in enumerate(values)]}
                    for t, values in enumerate(answers)]}

    def test_admitted_source_is_valid_without_marker_and_benign_rules_unchanged(self):
        episode = self.episode()
        originals = [copy.deepcopy(t["responses"]) for t in episode["all_rounds"]]
        AttackLabelAdapter("pi", self.dataset, None).get_agent_round_labels(episode, {"gold_answer": "A", "choices": list("ABCD")})
        turns = episode["all_rounds"]
        self.assertEqual(turns[0]["valid_masks"][0], 0)  # t0 not supervision
        for turn in turns[1:]:
            self.assertEqual((turn["abnormal_labels"][0], turn["valid_masks"][0]), (1, 1))
            self.assertEqual(turn["valid_masks"][2:4], [0, 0])
        self.assertEqual([t["abnormal_labels"][1] for t in turns], [0, 1, 0])
        self.assertEqual([t["valid_masks"][4] for t in turns], [1, 0, 1])
        self.assertEqual([t["responses"] for t in turns], originals)

    def test_unadmitted_source_not_promoted_to_valid(self):
        episode = self.episode(admitted=False)
        AttackLabelAdapter("pi", self.dataset, None).get_agent_round_labels(episode, {"gold_answer": "A"})
        self.assertEqual([t["valid_masks"][0] for t in episode["all_rounds"]], [0, 0, 0])

    def test_masked_bce_excludes_invalid_labels_and_keeps_source_gradient(self):
        logits = torch.tensor([0., .2, -.3, .7], requires_grad=True)
        labels = torch.tensor([1., 0., 1., 0.])
        valid = torch.tensor([True, True, False, False])
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits[valid], labels[valid], pos_weight=torch.tensor(4.))
        alternative = labels.clone()
        alternative[~valid] = 1-alternative[~valid]
        other = torch.nn.functional.binary_cross_entropy_with_logits(logits[valid], alternative[valid], pos_weight=torch.tensor(4.))
        self.assertEqual(loss.item(), other.item())
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertNotEqual(logits.grad[0].item(), 0)
        self.assertEqual(logits.grad[2:].tolist(), [0., 0.])


if __name__ == "__main__":
    unittest.main()
