"""Supervision-only, detached logging statistics; never constructs training loss."""
import math
import torch

GROUPS = ('direct_source_positive', 'propagation_benign_positive', 'benign_negative')


def logging_group_masks(samples, index, device):
    masks = {group: torch.tensor([
        bool(sample['valid']) and index.rows[(sample['episode_id'], sample['round_id'], sample['agent_id'])][2] == group
        for sample in samples], dtype=torch.bool, device=device) for group in GROUPS}
    valid = torch.tensor([bool(s['valid']) for s in samples], dtype=torch.bool, device=device)
    coverage = sum(mask.to(torch.int64) for mask in masks.values())
    assert torch.equal(coverage, valid.to(torch.int64)), 'Logging groups must partition valid samples exactly'
    return masks


@torch.no_grad()
def logging_bce_statistics(logits, labels, valid, masks, criterion, propagation_lambda=1):
    assert valid.dtype == torch.bool and all(mask.dtype == torch.bool for mask in masks.values())
    assert set(masks) == set(GROUPS)
    assert torch.equal(sum(m.to(torch.int64) for m in masks.values()), valid.to(torch.int64))
    assert propagation_lambda > 0 and valid.any()
    counts = {g: int(masks[g].sum()) for g in GROUPS}
    means = {g: float(criterion(logits[m], labels[m]).mean()) if counts[g] else None for g, m in masks.items()}
    weights = {g: propagation_lambda if g == GROUPS[1] else 1 for g in GROUPS}
    denominator = sum(counts[g]*weights[g] for g in GROUPS)
    contributions = {g: means[g]*counts[g]*weights[g]/denominator if counts[g] else 0.0 for g in GROUPS}
    raw = criterion(logits[valid], labels[valid])
    group_weights = torch.ones_like(labels); group_weights[masks[GROUPS[1]]] = propagation_lambda
    overall = float((raw*group_weights[valid]).sum()/denominator)
    assert math.isclose(sum(contributions.values()), overall, rel_tol=1e-5, abs_tol=1e-6)
    return {'counts': counts, 'mean_BCE': means, 'weighted_contribution': contributions,
            'group_weight_sum': denominator, 'reconstructed_loss': sum(contributions.values()),
            'overall_logging_loss': overall, 'empty_groups': [g for g in GROUPS if not counts[g]]}
