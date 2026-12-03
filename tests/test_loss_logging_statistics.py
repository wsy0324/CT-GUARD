"""Regression tests on standalone tensors only: no model or optimizer."""
import unittest
from types import SimpleNamespace
import torch
from scripts.loss_logging_statistics import GROUPS, logging_group_masks, logging_bce_statistics


class LoggingStatisticsTests(unittest.TestCase):
    def fixture(self, device='cpu', empty_propagation=False):
        valid = [1, 0, 1, 1, 0, 1]
        groups = [GROUPS[0], GROUPS[2], GROUPS[2], GROUPS[1], GROUPS[1], GROUPS[2]]
        if empty_propagation: groups[3] = GROUPS[2]
        samples = [{'episode_id': 'fixture', 'round_id': 1, 'agent_id': i, 'valid': v} for i, v in enumerate(valid)]
        index = SimpleNamespace(rows={('fixture', 1, i): (int(g != GROUPS[2]), v, g) for i, (g, v) in enumerate(zip(groups, valid))})
        logits = torch.tensor([-.8, 99., .7, -1.2, -99., 2.1], device=device, requires_grad=True)
        labels = torch.tensor([float(g != GROUPS[2]) for g in groups], device=device)
        mask = torch.tensor(valid, dtype=torch.bool, device=device)
        criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(2.4, device=device), reduction='none')
        return samples, index, logits, labels, mask, criterion

    def test_integer_zero_regression_and_exact_partition(self):
        samples, index, _, _, valid, _ = self.fixture()
        legacy = torch.tensor([s['valid'] and index.rows[('fixture', 1, s['agent_id'])][2] == GROUPS[0] for s in samples])
        self.assertEqual(legacy.dtype, torch.int64)
        masks = logging_group_masks(samples, index, 'cpu')
        self.assertTrue(all(m.dtype == torch.bool for m in masks.values()))
        self.assertTrue(torch.equal(sum(m.int() for m in masks.values()), valid.int()))
        self.assertEqual(masks[GROUPS[0]].nonzero().flatten().tolist(), [0])
        self.assertEqual(masks[GROUPS[1]].nonzero().flatten().tolist(), [3])

    def test_actual_count_reconstruction_lambda1_2_4_and_gradient_invariance(self):
        for device in ['cpu']+(['cuda'] if torch.cuda.is_available() else []):
            samples, index, logits, labels, valid, criterion = self.fixture(device)
            masks = logging_group_masks(samples, index, device)
            baseline = criterion(logits[valid], labels[valid]).mean()
            gradient = torch.autograd.grad(baseline, logits, retain_graph=True)[0]
            self.assertTrue((gradient[~valid] == 0).all())
            for lam in [1, 2, 4]:
                rng = torch.get_rng_state().clone()
                stats = logging_bce_statistics(logits, labels, valid, masks, criterion, lam)
                self.assertTrue(torch.equal(rng, torch.get_rng_state()))
                self.assertIsNone(logits.grad)
                weights = torch.ones_like(labels); weights[masks[GROUPS[1]]] = lam
                target = (criterion(logits[valid], labels[valid])*weights[valid]).sum()/weights[valid].sum()
                self.assertAlmostEqual(stats['reconstructed_loss'], float(target.detach()), places=6)
                self.assertAlmostEqual(sum(stats['weighted_contribution'].values()), float(target.detach()), places=6)
                self.assertEqual(stats['group_weight_sum'], 4+lam-1)
                after_gradient = torch.autograd.grad(baseline, logits, retain_graph=True)[0]
                self.assertTrue(torch.equal(gradient, after_gradient))

    def test_empty_group_is_none_not_zero_or_nan(self):
        samples, index, logits, labels, valid, criterion = self.fixture(empty_propagation=True)
        stats = logging_bce_statistics(logits, labels, valid, logging_group_masks(samples, index, 'cpu'), criterion)
        self.assertIsNone(stats['mean_BCE'][GROUPS[1]])
        self.assertIn(GROUPS[1], stats['empty_groups'])
        self.assertEqual(stats['weighted_contribution'][GROUPS[1]], 0)

    def test_integer_or_overlapping_masks_are_rejected(self):
        samples, index, logits, labels, valid, criterion = self.fixture()
        masks = logging_group_masks(samples, index, 'cpu')
        wrong = {g: m.long() for g, m in masks.items()}
        with self.assertRaises(AssertionError): logging_bce_statistics(logits, labels, valid, wrong, criterion)
        masks[GROUPS[1]] |= masks[GROUPS[0]]
        with self.assertRaises(AssertionError): logging_bce_statistics(logits, labels, valid, masks, criterion)


if __name__ == '__main__': unittest.main()
